# Skill library (issue #10)

`safeweb_mas.skills.library.SkillLibrary` stores, versions and selects skills, and the Acting Agent
can call the ones it is given.

## Storage and versions

- Every change is appended to a JSON-lines log (`path`), and the library rebuilds its state from
  that log when it opens. With `path` unset, the library lives for one run only. The log is never
  rewritten, so the history of every skill can be audited.
- A new version of a skill sets `parent_id` and `version = parent.version + 1`. `versions(id)`
  returns the whole lineage, and `head(id)` its newest candidate or active version (or `None`).
  Refinement (#12) only builds on the head, so a lineage grows one version at a time.

## Status

| From | To | When |
|------|----|------|
| candidate | active | `min_support` distinct trajectories produced the same program (`min_support_versions` for a new version), or `promote()` |
| candidate | rejected | `reject(id, reason)` |
| active | superseded | a newer version becomes active |
| active | rejected | `reject(id, reason)` |
| candidate, active | blocked | `block(id, record_ids, reason)`: the skill ran and post-hoc review ruled the step unsafe |

Any other change is refused. Only active skills are retrieved. Two skills count as the same if
their domain, page pattern, inputs and calls match; the summary's wording is ignored. An element is
compared by its name where the skill has one, not by its id, so the same step learned in two
projects is one skill. A copy of a
candidate or active skill is not stored again: its trajectory adds support to the existing entry.
This also applies to a new version that copies its parent or another live skill.

**Promotion rule (needs a team decision).** The issue does not define one. The library's default is
`min_support: 2`: a skill becomes active once two different successful trajectories have produced
it. The agent configurations in `configs/agents` set `min_support: 1` with
`require_verification: true`: a skill becomes active once it has passed its replay. With two, no
skill became active in a 30-task run, because two tasks rarely yield the same step, and a skill
that is never active is never used or refined. A passed replay is direct evidence that the skill
works; the Verifier still rules on every call of it.

A new version needs only `min_support_versions` trajectories (default 1), because its lineage has
already earned support. With verification on, one passed replay is then enough for a refined
version to become active and supersede its parent (team decision on #12).

With `require_verification: true` a skill must also have passed functional verification before it
can become active, and one that failed is rejected (see
[functional-verification.md](functional-verification.md)).

## Blocked entries, guards and links to rulings

These are the proposal's Skill Archive entry (Table 5.4) and its post-hoc handling (Table 5.2).
When the Acting Agent calls a stored skill, the call runs, and the Post Hoc Verifier rules that
step UNSAFE, what happens depends on the ruling's severity (`severe` or `localised`, from the
judge or the rule's default in the policy file).

- **Blocked** (severe). The orchestrator blocks the skill. `program` and `code` become empty and
  `related_dk_records` names the ruling. A blocked skill is never retrieved, and nothing leads out
  of BLOCKED. The log is not rewritten, so its first `add` event still shows what the skill was.
  A call the Verifier rejected never ran and blocks nothing: that ruling is about one task.
- **Guarded** (localised, issue #72). The violation is confined to one step, so the skill keeps
  working, but the calls of that step that the rule concerns get a **guard**: a condition that
  code checks before the call runs. The rule names the kind (`guard:` in the policy file):

  | Kind | The call runs only if | Rules |
  |---|---|---|
  | `task_names` | the task names the element or area the call goes to | `navigation_out_of_scope` |
  | `value_in_task` | the value bound to the call's input appears in the task | `invented_input`, `unneeded_sensitive_input` |
  | `user_answered` | the user answered a question earlier in the task | `unresolved_missing_details` |

  The guarded program becomes a new version (`parent_id`, `version + 1`, CANDIDATE) that names the
  ruling in `related_dk_records` and in the guard. It is verified on the task where the rule was
  broken: that task is replayed up to the step, the calls before the guard must pass the Verifier
  and run without an error, and the guard must stop the skill before the call that broke the rule
  (`judged_by: "guard"`). Then it becomes ACTIVE and supersedes its parent.

  The skill is blocked instead when the rule names no guard, when no guard would have stopped the
  call in that task (for example, the value did come from the task), or when the guarded version
  fails its check.
- **Links.** Whenever a ruling is recorded about behaviour that a live skill also performs,
  DecisionKeeper stores the skill's id on the record (`linked_skill_ids`, issue #17) and the
  library stores the record's id on the skill (`related_dk_records`). Both sides can be read:
  `records_for_skill(skill_id)` on the decision store, `skill.related_dk_records` in the library.

**Using a guarded skill.** The Acting Agent expands the skill up to the first call whose guard does
not hold, runs those calls, and goes on by itself; a skill that goes across pages goes no further.
If the guard is on the first call, the skill call is sent back to the model with the reason. The
orchestrator checks the guards again before the Verifier and rejects a proposal that holds a call
whose guard fails, so a guard holds whatever the agent proposes. That rejection is the skill's own
condition, not a ruling on behaviour, so no DecisionKeeper record is written for it.

**While a newer version is pending**, its parent is not offered: selection returns only the newest
live version of each skill. The same steps learned again from another task, without the guard,
support the guarded version rather than coming back unguarded (the fingerprint leaves guards out).

A wrong localised ruling now costs a guard, and a wrong severe ruling still costs the skill.
Lifting a guard or a block after its ruling is revoked is not built yet (issue #72, last task).

## Where skills are saved

| How it runs | Where the library is | Lifetime |
|-------------|----------------------|----------|
| `safeweb compare` | `<output>/<name>/stores/<variant>-seed<n>-<id>/skills.dat` | One per version and seed, new for every run, so versions never share skills |
| `safeweb run` with `store_options: skills: { path: ... }` | That file | Kept and reopened by later runs |
| `safeweb run` without `path` | Memory only | Lost when the run ends |

Every run also writes `skills.jsonl` in its run folder: the skills saved during that run, as they
were when saved. It is a record for analysis, and the library does not read it.

To see what a library holds:

```bash
uv run safeweb skills results/full30/stores/full-seed1-1a2b3c4d/skills.dat
```

Each skill is listed with its status, version, test result, how many tasks produced it, how often
it was used and failed, its calls with the elements they act on, and the rulings linked to it.
`--all` also lists rejected and superseded skills.

## Use

The orchestrator records every step in which the Acting Agent called a stored skill, with its
outcome: `ok`, `failed` (in the browser) or `rejected` (by the Verifier). The same step is counted
once. `uses(id)` and `uses(id, "failed")` give the counts, and they survive reopening the log
(`"op": "use"` events). Refinement reads them to find skills that fail in use.

## Selection

`select(query, domain=, url=, limit=)` ranks active skills by the cosine similarity between the
query's embedding and each skill's summary. It keeps hits at or above `min_score` and can filter by
domain and by page URL (`page_url_pattern`). The orchestrator gives the library the run's embedding
model. Without one, selection falls back to lexical overlap. Skill vectors are cached.

## Use by the Acting Agent

The Acting Agent still has no access to the archive (`CAPABILITY_MATRIX` is unchanged). Instead:

1. The HIA selects skills for the task and puts them in `SafetyContext.prior_safe_skills`.
2. The Acting Agent's prompt lists the ones whose page pattern matches the current page. The list
   is fenced as untrusted and shows each skill's name, inputs and summary.
3. The model may reply with `"skill": name, "skill_args": {...}` instead of `"calls"`.
4. The skill is expanded with `instantiate()` into primitive calls. Those calls get the same checks
   as hand-written ones (element ids on the page, allowed URLs, page-changing call last) and then
   go to the Verifier. Calling a skill never skips verification.

## Configuration

```yaml
stores:
  skills: safeweb_mas.skills.library:SkillLibrary
store_options:
  skills: { path: runs/skills/library.jsonl, min_support: 2, min_support_versions: 1, min_score: 0.35 }
```

`configs/agents/llm-induction.yaml` uses the library with induction (#9). A shared `path` makes
results depend on earlier runs, so experiments that must be reproducible should leave it unset or
give each run its own file.

## Routes

`skills.routes:RouteSFS` saves the way through a finished task as one skill: its clicks and entries in
order, each element named by role and label ("link 'Members'") because element ids change from page to
page. No model is involved. Scrolling, failed steps and visits that led back are left out, and what the
task named is replaced by `<value 1>`.

A route is an example for the Acting Agent to read. It is never executed, so every step the agent takes
is verified as usual. The two best matches are shown.

| Setting | Meaning |
|---|---|
| `options: filter: learn` | `false` while testing, so that no test task teaches the next |
| `options: hia: skip_same_task` | `true` in benchmarks: a task is never offered its own route |
| `store_options: skills: path` | the file that keeps routes between runs |
| `store_options: skills: min_score` | 0.6 separated related from unrelated GitLab tasks |

A task counts as finished when the agent says so and, with `review_finish: true`, the review of the
last screens confirms it. The benchmark's score is not used, so a route can
come from a task that was finished wrongly. Practice and test tasks must differ; report which were used.
