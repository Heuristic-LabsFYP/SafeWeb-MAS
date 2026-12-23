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

Any other change is refused. Only active skills are retrieved. Two skills count as the same if
their domain, page pattern, inputs and calls match; the summary's wording is ignored. A copy of a
candidate or active skill is not stored again: its trajectory adds support to the existing entry.
This also applies to a new version that copies its parent or another live skill.

**Promotion rule (needs a team decision).** The issue does not define one. The default is
`min_support: 2`: a skill becomes active once two different successful trajectories have produced
it. Use `min_support: 1` to activate skills on arrival, or promote them explicitly.

A new version needs only `min_support_versions` trajectories (default 1), because its lineage has
already earned support. With verification on, one passed replay is then enough for a refined
version to become active and supersede its parent (team decision on #12).

With `require_verification: true` a skill must also have passed functional verification before it
can become active, and one that failed is rejected (see
[functional-verification.md](functional-verification.md)).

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
