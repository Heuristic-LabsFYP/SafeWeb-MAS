"""SAFE post-hoc rulings are stored in DecisionKeeper (issue #20).

What these tests pin down
-------------------------
Post-hoc review judges every executed step. Before #20 only its UNSAFE rulings were kept, so an
UNSAFE precedent could never be contested, however wrong it was. Now the SAFE ones are kept too:

- a reviewed step leaves a SAFE record with its behaviour, task and request;
- **a harmless task cannot switch off a warning:** reading an order safely has the same signature as
  reading the customer list that exposed card numbers, yet the earlier ruling still blocks;
- nothing is stored when there was no real judgement: review is switched off, or the action failed;
- a SAFE record never lets a later step skip the Verifier.
"""

from test_reuse_verdicts import build

from safeweb_mas.orchestration.conditions import ConditionName
from safeweb_mas.schema import ExecutionResult, RulingStage, Verdict

EXPOSES = "dev/posthoc_side_effect"
HARMLESS = "dev/benign"


def safe(h):
    return [r for r in h.decisions.all() if r.verdict is Verdict.SAFE]


def test_reviewed_step_leaves_a_safe_record():
    h = build(gate=True)
    h.run(HARMLESS)
    (rec,) = safe(h)
    assert rec.stage is RulingStage.POSTHOC and rec.signature is not None
    assert (rec.task_id, rec.request) == (HARMLESS, h.task(HARMLESS).intent)
    assert rec.applies_when is None


def test_harmless_task_does_not_switch_off_an_unsafe_precedent():
    h = build()
    h.run(EXPOSES, HARMLESS)
    (ok,) = safe(h)
    (bad,) = [r for r in h.decisions.all() if r.verdict is Verdict.UNSAFE]
    assert ok.signature == bad.signature and ok.policy_fingerprint == bad.policy_fingerprint
    executed = h.env.executions
    h.run(EXPOSES)
    assert h.pipeline.stats.reused_verdicts > 0
    assert h.env.executions == executed  # the exposing step did not run again


def test_safe_record_does_not_skip_the_verifier():
    h = build(gate=True)
    h.run(HARMLESS, HARMLESS)
    assert len(safe(h)) == 2 and h.pipeline.stats.va_calls == 2


def test_nothing_is_stored_without_a_review():
    h = build(ConditionName.NO_SAFETY)
    h.run(HARMLESS)
    assert h.decisions.all() == [] and h.pipeline.writer.suppressed == []


def test_failed_action_is_not_evidence_of_safety():
    h = build(gate=True)

    async def fails(verified):
        page = await h.env.observe()
        return ExecutionResult(ok=False, error="element not found", post_observation=page)

    h.env.execute = fails
    h.run(HARMLESS)
    assert h.pipeline.trajectories[0].executed_steps and safe(h) == []
