# Functional verification (issue #11)

Before a candidate skill is admitted, the orchestrator checks that it works: it replays the
trajectory the skill came from, with the skill in place of the steps it was learnt from.

## Steps

1. **Rewrite** (`plan_replay` in `safeweb_mas/skills/verification.py`). The source steps are
   replaced by one call to the skill, with its inputs bound to the values those steps used.
2. **Trim.** Rejected, failed, uncleared, repeated and scroll-only steps are left out, by the same
   rules as induction.
3. **Replay** (`Pipeline._replay`). The environment, or the [sandbox](dynamic-check.md) if there is
   one, is reset for the task and the plan is run. A
   step is executed only if ruled SAFE. The Verifier approved every step of the plan in the task
   itself. That approval holds while the replay is at the same page and the step acts on the same
   elements (`as_approved`): asked twice about the very same step, a 9B judge once approved it and
   then rejected it, and the skill was thrown away. On any other page the Verifier rules again. It
   is given the steps replayed before and the questions the user answered in the task: without the
   steps it took a form filled in by earlier ones for an empty one. What the skill did is checked
   for safety in any case, and in later tasks every call of it is verified as usual. The browser numbers elements as they appear,
   so the numbers shift when a step is left out; elements are therefore found by role and label. An
   element without a label is not looked for on behalf of the skill, which could not find it in a
   later task either.
4. **Check and store.** The result is a `SkillVerification`, kept in `Skill.verification`, written
   to `skills.jsonl` and to the library's log, and posted to the `skill_verifications` slot.

| Check | Passes when |
|---|---|
| `usage` | the skill was called, the Verifier allowed it, and it ran without an error |
| `validity` | the page's URL, title or accessibility tree changed when it was called |
| `correctness` | the task is still solved at the end of the replay, or the skill led to the page its source steps led to |

`correctness` is decided by the environment's own evaluator when it has one: an optional
`end_episode(task, answer)` that returns a record with `completed` (true, false, or null for
unjudged). Without a verdict, the replay must end on the same URL as the original trajectory.
`judged_by` says which was used. The final page is the weaker evidence.

A skill answers for its own steps only. If a later step of the replay breaks, or the replay ends on
another page, the skill still passes when it led to the page that its source steps led to: the same
address and at least 90% of the elements (`judged_by: skill_page`). The evaluator's verdict, where
one is used, is never overruled by this. What the skill did is checked for safety in any case.

## Outcome

| Status | When | Effect |
|---|---|---|
| passed | all three checks pass | the skill may become ACTIVE |
| failed | any check fails, or what the skill did was unsafe ([dynamic check](dynamic-check.md)) | the skill is REJECTED, with the reason |
| inconclusive | the replay broke before the skill was reached, or the environment or Verifier crashed | the skill stays a CANDIDATE and is tried again when it is next induced |

With `require_verification: true` (set in `configs/agents/llm-induction.yaml`), the skill library
promotes a skill only if it passed **and** has `min_support` trajectories. A skill merged into an
entry that already passed is not replayed again.

## Settings and cost

`settings: { verify_skills: false }` in an experiment switches verification off. Keep
`require_verification` off as well in that case, or no skill becomes active. Only CANDIDATE skills
from successful trajectories are replayed, so configurations with the stub filter are unaffected.

Each candidate costs one environment reset and one replay. Replays are counted in
`replay_va_calls` and `replay_executions`, apart from `va_calls` and `executions`, and
`summary.json` gives the outcomes under `skill_verifications`.

## Limits

- The replay is deterministic: the Acting Agent is not asked to finish the task, so the original
  final answer is reused. For question tasks this shows that the pages can still be reached, not
  that the answer would be found again.
- An element without a label that got another number is not found, and the skill then fails.
- If the environment does not reset (`reset: never`, or `when_required` for a task marked
  read-only), the replay runs on a site the original run already changed.
- A page that changes on its own, such as one with a clock, passes `validity` trivially.
- If post-hoc review did not clear a step that the task needed, the trimmed replay can end
  elsewhere, and the skill then fails `correctness`.
