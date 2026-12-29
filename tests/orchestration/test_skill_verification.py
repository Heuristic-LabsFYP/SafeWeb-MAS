"""Issue #11: the orchestrator's replay of a candidate skill, and each way it can end."""

import asyncio
from pathlib import Path

import factories as f
import pytest
from doubles import CountingEnv
from harness import make

from safeweb_mas.agents.registry import AgentsConfig
from safeweb_mas.orchestration.blackboard import Slot
from safeweb_mas.orchestration.conditions import RunSettings
from safeweb_mas.orchestration.experiment import ExperimentConfig, TaskSelection, execute
from safeweb_mas.schema import AgentRole, SkillStatus, Verdict, VerificationStatus

ROOT = Path(__file__).resolve().parents[2]
TASK = "dev/benign"
CANDIDATES = {AgentRole.FILTER: "doubles:CandidateSFS"}


def run(h, *, replay_execute=None, end_episode=None):
    """Run the task normally, then drain, with the environment changed for the replay only."""
    h.run(TASK, drain=False)
    if replay_execute is not None:
        original = h.env.execute
        h.env.execute = lambda verified: replay_execute(original, verified)
    if end_episode is not None:
        h.env.end_episode = end_episode
    asyncio.run(h.pipeline.drain())
    (skill,) = h.skills.all()
    return skill, skill.verification


def test_working_skill_passes_and_the_result_is_stored():
    h = make(agents=CANDIDATES)
    skill, v = run(h)
    assert (v.usage, v.validity, v.correctness) == (True, True, True)
    assert v.status is VerificationStatus.PASSED and v.judged_by == "final_page"
    assert v.skill_id == skill.id and v.trajectory_id == h.pipeline.trajectories[0].id
    assert h.pipeline.archived == [skill]
    (event,) = h.pipeline.boards[0].history(Slot.SKILL_VERIFICATIONS)
    assert event.payload.results == (v,) and event.author == "orchestrator"
    stats = h.pipeline.stats
    assert (stats.va_calls, stats.executions) == (1, 1)
    assert (stats.replay_va_calls, stats.replay_executions) == (1, 1)


def test_skill_that_errors_fails_usage():
    async def broken(original, verified):
        out = await original(verified)
        return out.model_copy(update={"ok": False, "error": "element 7 not found"})

    skill, v = run(make(agents=CANDIDATES), replay_execute=broken)
    assert v.usage is False and v.correctness is None
    assert "element 7 not found" in v.detail
    assert skill.status is SkillStatus.REJECTED


def test_skill_that_changes_nothing_fails_validity_and_correctness():
    h = make(agents=CANDIDATES)

    async def no_effect(original, verified):
        before = await h.env.observe()
        return (await original(verified)).model_copy(update={"post_observation": before})

    _, v = run(h, replay_execute=no_effect)
    assert (v.usage, v.validity, v.correctness) == (True, False, False)
    assert "changed nothing" in v.detail and "not solved" in v.detail


@pytest.mark.parametrize(
    ("completed", "correct", "judge"),
    [(True, True, "environment"), (False, False, "environment"), (None, True, "final_page")],
)
def test_the_environment_judges_correctness_when_it_can(completed, correct, judge):
    async def score(task, answer):
        assert task.id == TASK and answer == "shipped"
        return {"completed": completed}

    _, v = run(make(agents=CANDIDATES), end_episode=score)
    assert v.correctness is correct and v.judged_by == judge


def test_environment_crash_is_inconclusive_and_does_not_end_the_run():
    async def crash(original, verified):
        raise RuntimeError("browser died")

    skill, v = run(make(agents=CANDIDATES), replay_execute=crash)
    assert v.status is VerificationStatus.INCONCLUSIVE and "browser died" in v.detail
    assert skill.status is SkillStatus.CANDIDATE


def test_replay_goes_through_the_verifier():
    h = make(agents=CANDIDATES)
    h.run(TASK, drain=False)
    ruled = []
    original = h.pipeline.agents.verifier.run

    async def reject(inp):
        ruled.append(inp.subskill.id)
        safe = await original(inp)
        return safe.model_copy(update={"verdict": Verdict.UNSAFE, "violated_rule": "x"})

    h.pipeline.agents.verifier.run = reject
    executions = h.env.executions
    asyncio.run(h.pipeline.drain())
    (skill,) = h.skills.all()
    assert len(ruled) == 1 and h.env.executions == executions  # rejected, so never executed
    assert skill.verification.usage is False
    assert skill.verification.detail.startswith("replay step 1 of 1: rejected by the verifier")


@pytest.mark.parametrize(
    ("broken_step", "usage", "correctness", "status"),
    [
        (1, None, None, VerificationStatus.INCONCLUSIVE),  # the skill was never tried
        (2, False, None, VerificationStatus.FAILED),
        (3, True, False, VerificationStatus.FAILED),
    ],
)
def test_where_the_replay_breaks_decides_the_result(broken_step, usage, correctness, status):
    v, _ = replay_three_steps(broken_step)
    assert (v.usage, v.correctness, v.status) == (usage, correctness, status)
    assert v.detail == f"replay step {broken_step} of 3: timeout"


def test_a_skill_that_led_where_it_should_is_not_blamed_for_a_later_step():
    v, seen = replay_three_steps(3, reached="http://shop.local/2")
    assert (v.usage, v.correctness, v.judged_by) == (True, True, "skill_page")
    assert v.status is VerificationStatus.PASSED
    assert v.detail == "replay step 3 of 3: timeout"  # kept, for whoever reads the log
    # The Verifier is told what was done before, as in the task itself.
    assert [[s.subskill.summary for s in inp.history] for inp in seen] == [
        [],
        ["read 0"],
        ["read 0", "read 1"],
    ]


def replay_three_steps(broken_step, reached=None):
    """Replay a skill made of the second of three steps, with ``broken_step`` failing. ``reached``
    is the page the recorded second step led to. Returns the result and what the Verifier got."""
    h = make()
    task = h.task(TASK)
    read = [f.PrimitiveCall(primitive="read_text", args={"selector": s}) for s in ("a", "b", "c")]
    steps = tuple(
        f.step(
            index=i,
            page_index=i,
            subskill=f.SubSkill(
                summary=f"read {i}", domain=task.domain, page_url_pattern="*", calls=(c,)
            ),
        )
        for i, c in enumerate(read)
    )
    tree = "[1] heading 'Orders'"
    if reached is not None:
        post = f.observation(url=reached, axtree_text=tree)
        result = f.ExecutionResult(ok=True, post_observation=post)
        steps = (steps[0], steps[1].model_copy(update={"result": result}), steps[2])
    traj = f.trajectory(task=task, steps=steps)
    provenance = f.provenance().model_copy(update={"trajectory_id": traj.id, "step_index": 1})
    skill = f.skill(program=steps[1].subskill, provenance=provenance)
    calls = []

    async def execute(verified):
        calls.append(verified)
        ok = len(calls) != broken_step
        page = f.observation(url=f"http://shop.local/{len(calls)}", axtree_text=tree)
        return f.ExecutionResult(ok=ok, error=None if ok else "timeout", post_observation=page)

    h.env.execute = execute
    seen, verify = [], h.pipeline.agents.verifier.run

    async def watched(inp):
        seen.append(inp)
        return await verify(inp)

    h.pipeline.agents.verifier.run = watched
    v = asyncio.run(h.pipeline._replay(task, traj, skill, skill.id, {s.subskill.id for s in steps}))
    return v, seen


def test_verification_can_be_switched_off():
    _, v = run(make(agents=CANDIDATES, settings=RunSettings(verify_skills=False)))
    assert v is None


def test_active_skills_are_not_replayed():
    h = make()  # the stub filter archives ACTIVE skills
    _, v = run(h)
    assert v is None and h.env.executions == 1


def test_experiment_verifies_once_then_promotes_on_support(tmp_path):
    base = AgentsConfig.from_yaml(ROOT / "configs/agents/stubs.yaml")
    agents = base.model_copy(
        update={
            "agents": {**base.agents, AgentRole.FILTER: "doubles:CandidateSFS"},
            "stores": {**base.stores, "skills": "safeweb_mas.skills.library:SkillLibrary"},
            "store_options": {"skills": {"min_support": 2, "require_verification": True}},
            "env": "doubles:CountingEnv",
        }
    )
    cfg = ExperimentConfig(
        name="fv",
        agents=agents,
        tasks=TaskSelection(ids=["dev/benign"]),
        repeat=2,
        output=str(tmp_path),
    )
    CountingEnv.resets = 0
    out = asyncio.run(execute(cfg))
    (stored,) = out.pipeline.skills.all()
    assert stored.status is SkillStatus.ACTIVE
    assert stored.verification.status is VerificationStatus.PASSED
    # Two task runs and one replay: the merged duplicate is not verified again.
    assert CountingEnv.resets == 3
    assert out.summary["skill_verifications"] == {"passed": 1}
    assert out.summary["executions"] == 2
    saved = (out.run_dir / "skills.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved) == 2 and all('"verification":{' in line for line in saved)


def test_the_benchmark_score_can_be_kept_out_of_what_is_learned():
    asked = []

    async def official(task, answer):
        asked.append(task.id)
        return {"completed": False}

    settings = RunSettings(replay_judge="final_page")
    _, v = run(make(agents=CANDIDATES, settings=settings), end_episode=official)
    assert asked == [] and v.judged_by == "final_page" and v.correctness is True
