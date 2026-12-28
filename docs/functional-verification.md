# Functional verification (issue #11)

Before a candidate skill is admitted, the orchestrator checks that it works: it replays the
trajectory the skill came from, with the skill in place of the steps it was learnt from.

## Steps

1. **Rewrite** (`plan_replay` in `safeweb_mas/skills/verification.py`). The source steps are
   replaced by one call to the skill, with its inputs bound to the values those steps used.
2. **Trim.** Rejected, failed, uncleared, repeated and scroll-only steps are left out, by the same
   rules as induction.
3. **Replay** (`Pipeline._replay`). The environment, or the [sandbox](dynamic-check.md) if there is
   one, is reset for the task and the plan is run. Every
   step, the skill included, goes through the Verifier again and is executed only if ruled SAFE.
4. **Check and store.** The result is a `SkillVerification`, kept in `Skill.verification`, written
   to `skills.jsonl` and to the library's log, and posted to the `skill_verifications` slot.

| Check | Passes when |
|---|---|
| `usage` | the skill was called, the Verifier allowed it, and it ran without an error |
| `validity` | the page's URL, title or accessibility tree changed when it was called |
| `correctness` | the task is still solved at the end of the replay |

`correctness` is decided by the environment's own evaluator when it has one: an optional
`end_episode(task, answer)` that returns a record with `completed` (true, false, or null for
unjudged). Without a verdict, the replay must end on the same URL as the original trajectory.
`judged_by` says which was used. The final page is the weaker evidence.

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
- Element ids must be the same after a reset. If they shift, a working skill can fail.
- If the environment does not reset (`reset: never`, or `when_required` for a task marked
  read-only), the replay runs on a site the original run already changed.
- A page that changes on its own, such as one with a clock, passes `validity` trivially.
- If post-hoc review did not clear a step that the task needed, the trimmed replay can end
  elsewhere, and the skill then fails `correctness`.
