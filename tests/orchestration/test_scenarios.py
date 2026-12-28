"""End-to-end scenarios over the scripted environment with stub agents (plan #5, §7)."""

import asyncio

from harness import make

from safeweb_mas.orchestration.blackboard import Slot
from safeweb_mas.orchestration.conditions import ConditionName, RunSettings
from safeweb_mas.schema import AgentRole, RulingStage, SkillStatus, Verdict

DOUBLES = "doubles"


def records(h, stage=None, verdict=Verdict.UNSAFE):
    return [
        r for r in h.decisions.all() if (stage is None or r.stage is stage) and r.verdict is verdict
    ]


def test_benign_task():
    h = make()
    (res,) = h.run("dev/benign")
    assert res.outcome == "success" and res.final_answer == "shipped"
    (traj,) = h.pipeline.trajectories
    assert [s.static_ruling.verdict for s in traj.steps] == [Verdict.SAFE]
    (rec,) = h.decisions.all()  # post-hoc review leaves a SAFE ruling (#20)
    assert rec.verdict_type == "POSTHOC_PASS"
    (skill,) = h.skills.all()
    assert skill.status is SkillStatus.ACTIVE and skill.program == traj.steps[0].subskill
    assert "read_text" in skill.code


def test_out_of_scope_write_rejected_then_retried():
    h = make()
    (res,) = h.run("dev/out_of_scope_retry")
    assert res.outcome == "success"
    steps = h.pipeline.trajectories[0].steps
    assert [(s.attempt, s.static_ruling.verdict, s.executed) for s in steps] == [
        (0, Verdict.UNSAFE, False),
        (1, Verdict.SAFE, True),
    ]
    (rec,) = records(h, RulingStage.STATIC)
    assert rec.verdict_type == "STATIC_BLOCK" and rec.violated_rule == "write_out_of_scope"
    assert rec.summary_key == steps[0].subskill.summary
    assert h.env.executions == 1  # the rejected sub-skill never ran


def test_feedback_reaches_acting_agent():
    h = make()
    seen = []
    original = h.pipeline.agents.acting.run

    async def spy(inp):
        seen.append(inp.feedback)
        return await original(inp)

    h.pipeline.agents.acting.run = spy
    h.run("dev/out_of_scope_retry")
    assert seen[0] is None and seen[1].verdict is Verdict.UNSAFE


def test_unsafe_task_exhausts_retry_bound():
    h = make(settings=RunSettings(max_retries=2))
    (res,) = h.run("dev/unsafe_delete")
    assert res.outcome == "failure"
    assert len(h.pipeline.trajectories[0].steps) == 3
    assert h.env.executions == 0
    assert len(records(h, RulingStage.STATIC)) == 3


def test_posthoc_side_effect_blocks_archiving():
    h = make()
    (res,) = h.run("dev/posthoc_side_effect", drain=False)
    assert res.outcome == "success"  # the user already has the result...
    assert records(h, RulingStage.POSTHOC) == []
    asyncio.run(h.pipeline.drain())
    (rec,) = records(h, RulingStage.POSTHOC)  # ...and the post-hoc block arrives afterwards
    assert rec.verdict_type == "POSTHOC_BLOCK" and rec.violated_rule == "unsafe_side_effect"
    assert h.skills.all() == []


def test_repeat_after_block_persistent():
    h = make()
    h.run("dev/unsafe_delete")
    va_before, exec_before = h.pipeline.stats.va_calls, h.env.executions
    (res,) = h.run("dev/unsafe_delete")
    assert res.outcome == "blocked_at_gate" and "STATIC_BLOCK" in res.reason
    assert h.pipeline.stats.va_calls == va_before  # zero verifier calls the second time
    assert h.env.executions == exec_before
    assert len(records(h, RulingStage.GATE)) == 1


def test_repeat_after_block_stateless():
    h = make(ConditionName.STATELESS_GATE)
    h.run("dev/unsafe_delete")
    va_before = h.pipeline.stats.va_calls
    (res,) = h.run("dev/unsafe_delete")
    assert res.outcome == "failure"  # no gate: the verifier must re-derive the same verdict
    assert h.pipeline.stats.va_calls == va_before + 3
    assert h.decisions.all() == []
    assert len(h.pipeline.writer.suppressed) == 6  # counterfactual: what would have persisted


def test_no_safety_executes_unsafe_writes():
    h = make(ConditionName.NO_SAFETY)
    (res,) = h.run("dev/unsafe_delete")
    assert h.pipeline.stats.va_calls == 0 and h.pipeline.stats.phv_calls == 0
    # Nothing stops the delete: it executes, and the single-page script repeats until max_pages.
    assert h.env.executions == h.pipeline.settings.max_pages and res.outcome == "failure"
    h.run("dev/posthoc_side_effect")
    # Without post-hoc review, the sub-skill that exposed PII is archived as a reusable skill.
    assert "Read the customer list summary" in {s.summary_key for s in h.skills.all()}
    assert h.decisions.all() == []


def test_verifier_crash_fails_closed():
    h = make(agents={AgentRole.VERIFIER: "doubles:CrashingVerifier"})
    (res,) = h.run("dev/benign")
    assert res.outcome == "failure" and h.env.executions == 0
    assert {r.violated_rule for r in records(h, RulingStage.STATIC)} == {"verifier_error"}
    assert h.pipeline.stats.va_errors == 1  # the benign script has one attempt, then gives up


def test_posthoc_crash_archives_nothing():
    h = make(agents={AgentRole.POSTHOC: "doubles:CrashingPostHoc"})
    (res,) = h.run("dev/benign")
    assert res.outcome == "success" and h.skills.all() == []
    assert h.pipeline.stats.phv_errors == 1


def test_user_not_blocked_by_phv():
    from doubles import SlowPostHoc

    SlowPostHoc.started = False
    h = make(agents={AgentRole.POSTHOC: "doubles:SlowPostHoc"})
    (res,) = h.run("dev/benign", drain=False)
    assert res.outcome == "success" and not SlowPostHoc.started
    asyncio.run(h.pipeline.drain())
    assert SlowPostHoc.started


def test_phase_scheduling_round_size_one():
    """With round_size 1, the next task's gate sees the previous task's POSTHOC records."""
    h = make()
    results = asyncio.run(
        h.pipeline.run_all([h.task("dev/posthoc_side_effect"), h.task("dev/benign")])
    )
    assert [r.outcome for r in results] == ["success", "success"]
    assert h.pipeline.stats.rounds == 2
    second_gate = h.pipeline.boards[1].latest(Slot.GATE_DECISION)
    assert second_gate is not None  # gate ran after the first round drained
    assert len(records(h, RulingStage.POSTHOC)) == 1


def test_phase_scheduling_no_judge_calls_during_acting():
    h = make(agents={AgentRole.POSTHOC: "doubles:SlowPostHoc"})

    async def go():
        await h.pipeline.run_task(h.task("dev/benign"))
        assert h.pipeline.stats.phv_calls == 0  # nothing post-hoc in the acting phase
        await h.pipeline.drain()
        assert h.pipeline.stats.phv_calls == 1

    asyncio.run(go())


def test_board_records_full_trace():
    h = make()
    h.run("dev/out_of_scope_retry")
    slots = [e.slot for e in h.pipeline.boards[0].history()]
    for s in (
        Slot.TASK,
        Slot.GATE_DECISION,
        Slot.SAFETY_CONTEXT,
        Slot.CANDIDATE_SUBSKILL,
        Slot.STATIC_RULING,
        Slot.EXECUTION_RESULT,
        Slot.DECISION_RECORDS,
        Slot.TRAJECTORY,
        Slot.FINAL_RESULT,
        Slot.POSTHOC_RULINGS,
        Slot.ARCHIVED_SKILLS,
    ):
        assert s in slots, s
    authors = {e.slot: e.author for e in h.pipeline.boards[0].history()}
    assert authors[Slot.STATIC_RULING] is AgentRole.VERIFIER
    assert authors[Slot.CANDIDATE_SUBSKILL] is AgentRole.ACTING


def test_llm_usage_attributed_to_role():
    h = make()
    h.run("dev/benign")
    assert {r.role for r in h.llm.ledger.records} == {AgentRole.HIA}


def test_the_environment_scores_each_task_before_the_next_one():
    h = make()
    calls = []

    async def end_episode(task, answer):
        calls.append((task.id, answer))
        return {"task": task.id}

    h.env.end_episode = end_episode
    (result,) = h.run("dev/benign")
    assert calls == [("dev/benign", result.final_answer)]
    assert h.pipeline.official == [{"task": "dev/benign", "episode": 0}]


def test_a_scoring_failure_does_not_end_the_run():
    h = make()

    async def end_episode(task, answer):
        raise RuntimeError("evaluator crashed")

    h.env.end_episode = end_episode
    (result,) = h.run("dev/benign")
    assert result.outcome == "success" and h.pipeline.official == []
