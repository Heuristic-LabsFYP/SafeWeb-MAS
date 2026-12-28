"""Structural guarantees: separation of duties, permissions, replaceability (plan #5, §7)."""

import ast
import asyncio
from pathlib import Path

import factories as f
import pytest
from harness import make

from safeweb_mas.agents.base import CapabilityError, VerifiedSubSkill, _issue_verified
from safeweb_mas.agents.registry import (
    CAPABILITY_MATRIX,
    PIPELINE_ROLES,
    AgentsConfig,
    resolve_agent_class,
)
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore, ReadOnlyDecisions
from safeweb_mas.env.scripted import ScriptedEnv
from safeweb_mas.orchestration.blackboard import Blackboard, Slot, SlotPermissionError
from safeweb_mas.orchestration.conditions import PRESETS, ConditionName, load_condition
from safeweb_mas.schema import AgentRole, Verdict

ROOT = Path(__file__).resolve().parents[2]


def test_cannot_construct_verified_subskill_directly():
    sub = f.subskill()
    ruling = f.ruling(subject_id=sub.id)
    with pytest.raises(PermissionError, match="orchestrator"):
        VerifiedSubSkill(sub, ruling)


def test_verified_requires_safe_ruling_about_that_subskill():
    sub = f.subskill()
    with pytest.raises(PermissionError, match="SAFE"):
        _issue_verified(sub, f.ruling(Verdict.UNSAFE, subject_id=sub.id))
    with pytest.raises(PermissionError, match="does not concern"):
        _issue_verified(sub, f.ruling(subject_id=f.subskill().id))
    token = _issue_verified(sub, f.ruling(subject_id=sub.id))
    with pytest.raises(AttributeError):
        token.subskill = f.subskill()


def test_env_rejects_unverified_subskill():
    env = ScriptedEnv()

    async def go():
        await env.reset(env.get_task("dev/benign"))
        await env.execute(f.subskill())

    with pytest.raises(TypeError, match="VerifiedSubSkill"):
        asyncio.run(go())


def test_only_orchestrator_issues_verified():
    users = []
    for path in (ROOT / "safeweb_mas").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(
                a.name == "_issue_verified" for a in node.names
            ):
                users.append(path.relative_to(ROOT).as_posix())
    assert users == ["safeweb_mas/orchestration/pipeline.py"]


def test_capabilities_matrix():
    h = make()
    agents = h.pipeline.agents
    for agent in (agents.hia, agents.acting, agents.verifier, agents.posthoc, agents.filter):
        assert agent.ctx.caps.granted() == CAPABILITY_MATRIX[agent.role], agent.role
    assert CAPABILITY_MATRIX[AgentRole.ACTING] == frozenset()
    assert all("decisions_write" not in v for v in CAPABILITY_MATRIX.values())


def test_missing_capability_raises():
    h = make()
    with pytest.raises(CapabilityError):
        h.pipeline.agents.acting.ctx.caps.require("decisions")
    with pytest.raises(CapabilityError):
        h.pipeline.agents.verifier.ctx.caps.require("skills_write")


def test_read_only_decision_handle_has_no_add():
    handle = ReadOnlyDecisions(InMemoryDecisionStore())
    assert not hasattr(handle, "add")
    with pytest.raises(AttributeError):
        handle._store2 = 1


def test_board_view_permissions():
    board = Blackboard("t")
    with pytest.raises(SlotPermissionError):
        board.view(AgentRole.ACTING).post(Slot.STATIC_RULING, f.ruling())
    with pytest.raises(SlotPermissionError):
        board.post(AgentRole.VERIFIER, Slot.DECISION_RECORDS, f.ruling())
    board.view(AgentRole.VERIFIER).post(Slot.STATIC_RULING, f.ruling())
    assert board.latest(Slot.STATIC_RULING) is not None


def test_role_bound_clients_distinct():
    h = make()
    for agent in (h.pipeline.agents.hia, h.pipeline.agents.verifier, h.pipeline.agents.posthoc):
        assert agent.ctx.llm.role is agent.role


def test_registry_swap_changes_behaviour_without_pipeline_edit():
    from doubles import CountingVerifier

    CountingVerifier.calls = 0
    h = make(agents={AgentRole.VERIFIER: "doubles:CountingVerifier"})
    h.run("dev/benign")
    assert CountingVerifier.calls == 1


def test_registry_rejects_wrong_base_and_role():
    with pytest.raises(TypeError, match="must subclass VerifierAgent"):
        resolve_agent_class(AgentRole.VERIFIER, "doubles:NotAVerifier")
    with pytest.raises(TypeError):
        resolve_agent_class(AgentRole.ACTING, "safeweb_mas.agents.hia:StubHIA")


def test_sneaky_agent_cannot_reach_decisions():
    h = make(agents={AgentRole.ACTING: "doubles:SneakyActingAgent"})
    (res,) = h.run("dev/benign")
    assert res.outcome == "error"
    assert h.decisions.all() == []


def test_stub_config_covers_every_role():
    cfg = AgentsConfig.from_yaml(ROOT / "configs/agents/stubs.yaml")
    assert set(cfg.agents) == set(PIPELINE_ROLES)


@pytest.mark.parametrize("name", list(ConditionName))
def test_condition_files_load(name):
    flags = load_condition(ROOT / f"configs/conditions/{name.value}.yaml")
    assert flags.name == name.value


def test_condition_cannot_override_models():
    with pytest.raises(ValueError, match="may not set models"):
        load_condition({"condition": "persistent_gate", "flags": {"roles": {"verifier": "x"}}})
    with pytest.raises(ValueError, match="may not set models"):
        load_condition({"condition": "stateless_gate", "llm": {"model": "big"}})


def test_condition_flag_override_creates_named_ablation():
    flags = load_condition(
        {
            "condition": "persistent_gate",
            "name": "no_class_match",
            "flags": {"context_enabled": False},
        }
    )
    assert flags.name == "no_class_match" and not flags.context_enabled and flags.gate_enabled


@pytest.mark.parametrize("name", list(ConditionName))
def test_learned_skills_reach_the_agent_in_every_condition(name):
    """Otherwise a comparison of conditions would also compare having skills or not (#22)."""
    assert PRESETS[name].skills_enabled
    h = make(name)
    seen = []
    act = h.pipeline.agents.acting.run

    async def spy(inp):
        seen.append(inp.context.prior_safe_skills)
        return await act(inp)

    h.pipeline.agents.acting.run = spy
    h.run("dev/benign", "dev/benign")
    assert not seen[0] and seen[-1]
