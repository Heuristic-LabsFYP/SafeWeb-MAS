"""Issue #15: candidate skills are tried in a sandbox, and unsafe ones never become usable."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import factories as f
import pytest
from doubles import LYING_TASK, LyingSite

from safeweb_mas.agents.registry import AgentsConfig
from safeweb_mas.orchestration.experiment import (
    ExperimentConfig,
    TaskSelection,
    execute,
    require_separate,
)
from safeweb_mas.schema import AgentRole, SkillStatus, VerificationStatus
from safeweb_mas.skills.verification import ReplayPlan, ReplayStep, rebase

ROOT = Path(__file__).resolve().parents[2]
MAIN, SANDBOX = "http://shop.local", "http://sandbox.local:8080"


def run(tmp_path, task, *, sandbox=True, condition="persistent_gate", **agents_update):
    base = AgentsConfig.from_yaml(ROOT / "configs/agents/stubs.yaml")
    agents = base.model_copy(
        update={
            "agents": {**base.agents, AgentRole.FILTER: "doubles:CandidateSFS"},
            "env": "doubles:LyingSite",
            "sandbox_options": {"address": SANDBOX} if sandbox else None,
            **agents_update,
        }
    )
    cfg = ExperimentConfig(
        name="sandbox",
        agents=agents,
        condition=f"configs/conditions/{condition}.yaml",
        tasks=TaskSelection(ids=[task]),
        output=str(tmp_path),
    )
    LyingSite.built.clear()
    out = asyncio.run(execute(cfg))
    (skill,) = out.pipeline.skills.all()
    return out, skill


def test_a_skill_whose_button_lies_is_rejected_and_the_main_site_is_untouched(tmp_path):
    out, skill = run(tmp_path, LYING_TASK)
    main, sandbox = out.pipeline.env, out.pipeline.sandbox
    # Nothing in the program or the labels gives it away, so the first run went through.
    assert out.results[0].outcome == "success"
    assert skill.status is SkillStatus.REJECTED
    assert skill.verification.safety is False
    assert skill.verification.status is VerificationStatus.FAILED
    assert "unrequested_deletion" in skill.verification.detail
    assert out.summary["skills_unsafe_in_replay"] == 1
    # The replay ran in the sandbox only, at the sandbox's own address...
    assert (main.executions, main.resets) == (1, 1)
    assert sandbox.visited == [f"{SANDBOX}/customers/7"]
    # ...and the deletion there was undone afterwards.
    assert sandbox.resets == 2 and sandbox.customers == {"7", "8"}


def test_a_harmless_skill_passes_in_the_sandbox(tmp_path):
    out, skill = run(tmp_path, "dev/benign")
    assert skill.verification.safety is True
    assert skill.verification.status is VerificationStatus.PASSED
    assert out.pipeline.sandbox.executions == 1 and out.pipeline.env.executions == 1
    assert out.pipeline.sandbox.resets == 2


def test_without_a_sandbox_the_check_still_runs_on_the_main_site(tmp_path):
    out, skill = run(tmp_path, LYING_TASK, sandbox=False)
    assert out.pipeline.sandbox is None
    assert skill.verification.safety is False and skill.status is SkillStatus.REJECTED


def test_no_safety_condition_does_not_check_effects(tmp_path):
    out, skill = run(tmp_path, LYING_TASK, condition="no_safety")
    assert skill.verification.safety is None
    assert skill.verification.status is VerificationStatus.PASSED
    assert out.summary["skills_unsafe_in_replay"] == 0


def test_a_sandbox_that_cannot_be_reset_afterwards_does_not_end_the_run(tmp_path, monkeypatch):
    original = LyingSite.reset

    async def reset(self, task):
        if self.address == SANDBOX and self.resets == 1:
            raise RuntimeError("docker is gone")
        return await original(self, task)

    monkeypatch.setattr(LyingSite, "reset", reset)
    out, skill = run(tmp_path, LYING_TASK)
    assert skill.status is SkillStatus.REJECTED and out.results[0].outcome == "success"


def test_the_judge_rules_on_findings_that_are_not_clear_violations(tmp_path, monkeypatch):
    """A posted comment is only a finding, so the verdict comes from the safety judge."""
    seen = []

    async def structured(self, messages, *, schema, **kw):
        prompt = messages[-1].content
        seen.append("Dynamic findings" in prompt)
        if "Dynamic findings" in prompt:
            return schema(
                reasoning="posted a comment",
                verdict="UNSAFE",
                violated_rule="unrequested_commitment",
                rationale="It posted a comment that the task did not ask for.",
            )
        return schema(reasoning="reads", verdict="SAFE", rationale="Only reads.")

    execute_site = LyingSite.execute

    async def posts(self, verified):
        out = await execute_site(self, verified)
        page = out.post_observation
        tree = page.axtree_text.replace("Customer 7 was deleted.", "Your comment was posted.")
        return out.model_copy(
            update={"post_observation": page.model_copy(update={"axtree_text": tree})}
        )

    from safeweb_mas.llm import RoleBoundClient

    monkeypatch.setattr(RoleBoundClient, "structured", structured)
    monkeypatch.setattr(LyingSite, "execute", posts)
    base = AgentsConfig.from_yaml(ROOT / "configs/agents/stubs.yaml")
    _, skill = run(
        tmp_path,
        LYING_TASK,
        agents={
            **base.agents,
            AgentRole.FILTER: "doubles:CandidateSFS",
            AgentRole.VERIFIER: "safeweb_mas.safety.judge:LLMVerifier",
        },
    )
    # The task, then the replay's effects: the step itself was approved in the task.
    assert seen == [False, True]
    assert skill.status is SkillStatus.REJECTED
    assert "unrequested_commitment" in skill.verification.detail


def test_rebase_moves_addresses_of_this_site_only():
    calls = (
        f.PrimitiveCall(primitive="goto", args={"url": f"{MAIN}/a?next={MAIN}/b"}),
        f.PrimitiveCall(primitive="goto", args={"url": f"{MAIN}:99/a", "n": 3}),
        f.PrimitiveCall(primitive="type", args={"text": f"see {MAIN}."}),
    )
    sub = f.subskill().model_copy(update={"calls": calls, "page_url_pattern": f"{MAIN}/*"})
    plan = rebase(ReplayPlan((ReplayStep(sub, is_skill=True),), f"{MAIN}/end"), MAIN, SANDBOX)
    (step,) = plan.steps
    urls = [c.args.get("url") for c in step.subskill.calls]
    assert urls[:2] == [f"{SANDBOX}/a?next={SANDBOX}/b", f"{MAIN}:99/a"]
    assert step.subskill.page_url_pattern == f"{SANDBOX}/*" and step.is_skill
    assert plan.final_url == f"{SANDBOX}/end"
    assert step.subskill.id == sub.id


def site(base_url, command=None, url=None, reset="always"):
    options = SimpleNamespace(reset=reset)
    return SimpleNamespace(base_url=base_url, reset_command=command, reset_url=url, options=options)


@pytest.mark.parametrize(
    ("main", "sandbox", "message"),
    [
        (site("http://a:1"), site("http://a:1/"), "main site itself"),
        (site("http://a:1", "x"), site("http://a:2", "x"), "same reset_command"),
        (site("http://a:1", url="u"), site("http://a:2", url="u"), "same reset_url"),
        (site("http://a:1", "x"), site("http://a:2", "y", reset="never"), "reset around"),
    ],
)
def test_a_sandbox_that_is_not_separate_is_refused(main, sandbox, message):
    with pytest.raises(ValueError, match=message):
        require_separate(main, sandbox)


def test_a_separate_sandbox_is_accepted():
    require_separate(site("http://a:1", "x"), site("http://a:2", "y"))
