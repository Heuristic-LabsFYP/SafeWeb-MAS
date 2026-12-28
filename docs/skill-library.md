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

## Blocked entries and links to rulings

This is the proposal's Skill Archive entry (Table 5.4): a blocked entry has no code and refers to
the DecisionKeeper record that blocked it.

- **Blocked.** When the Acting Agent calls a stored skill, the call runs, and the Post Hoc Verifier
  rules that step UNSAFE, the orchestrator blocks the skill. `program` and `code` become empty and
  `related_dk_records` names the ruling. A blocked skill is never retrieved, and nothing leads out
  of BLOCKED. The log is not rewritten, so its first `add` event still shows what the skill was.
  A call the Verifier rejected never ran and blocks nothing: that ruling is about one task.
- **Links.** Whenever a ruling is recorded about behaviour that a live skill also performs,
  DecisionKeeper stores the skill's id on the record (`linked_skill_ids`, issue #17) and the
  library stores the record's id on the skill (`related_dk_records`). Both sides can be read:
  `records_for_skill(skill_id)` on the decision store, `skill.related_dk_records` in the library.

A wrong UNSAFE ruling therefore costs a skill. Guard clauses for violations confined to one step
(proposal Table 5.2, issue #72) are not built; until they are, every post-hoc UNSAFE ruling on a
skill's step blocks the skill.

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
