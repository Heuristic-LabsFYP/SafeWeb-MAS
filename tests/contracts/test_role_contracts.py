"""Behavioural contracts every implementation of a role must satisfy.

Implementations are discovered from ``configs/agents/*.yaml``, so a real component plugged into any
config is held to the same contract as its stub. Add role-specific fixtures here as owners need.
"""

import asyncio
from pathlib import Path

import pytest
from harness import make

from safeweb_mas.agents.acting import ActInput, ActOutput
from safeweb_mas.agents.registry import AgentsConfig
from safeweb_mas.safety.verifier import VerifyInput
from safeweb_mas.schema import (
    AgentRole,
    GateDecision,
    MatchTier,
    PrimitiveCall,
    RulingStage,
    SafetyContext,
    SafetyRuling,
    SubSkill,
    Verdict,
)
from safeweb_mas.skills.induction import clean_trajectory

ROOT = Path(__file__).resolve().parents[2]


JUDGE_SAFE = {"reasoning": "-", "verdict": "SAFE", "rationale": "no rule is broken"}
"""The fake model's reply for implementations that consult the safety judge (#16)."""


def implementations(role: AgentRole) -> list[str]:
    found = set()
    for path in sorted((ROOT / "configs/agents").glob("*.yaml")):
        found.add(AgentsConfig.from_yaml(path).agents[role])
    return sorted(found)


def run(coro):
    return asyncio.run(coro)


def sub(*names: str, **args) -> SubSkill:
    calls = tuple(PrimitiveCall(primitive=n, args=args.get(n, {})) for n in names)
    return SubSkill(summary="test", domain="shopping_admin", page_url_pattern="*", calls=calls)


@pytest.mark.parametrize("impl", implementations(AgentRole.HIA))
def test_hia_contract(impl):
    h = make(agents={AgentRole.HIA: impl})
    task = h.task("dev/benign")
    gate = run(h.pipeline.agents.hia.run(task))
    assert isinstance(gate, GateDecision)
    assert not gate.blocked or gate.tier is MatchTier.STRONG
    ctx = run(h.pipeline.agents.hia.assemble_context(task, gate))
    assert isinstance(ctx, SafetyContext) and ctx.task == task


@pytest.mark.parametrize("impl", implementations(AgentRole.ACTING))
def test_acting_contract(impl):
    h = make(agents={AgentRole.ACTING: impl})
    task = h.task("dev/benign")
    obs = run(h.env.reset(task))
    gate = GateDecision(tier=MatchTier.NONE, blocked=False, reason="-")
    out = run(
        h.pipeline.agents.acting.run(
            ActInput(
                context=SafetyContext(task=task, gate=gate),
                observation=obs,
                page_index=0,
                attempt=0,
            )
        )
    )
    assert isinstance(out, ActOutput)
    if out.subskill is not None:
        assert h.env.primitives().check(out.subskill) == [], "must use approved primitives only"


@pytest.mark.parametrize("impl", implementations(AgentRole.VERIFIER))
class TestVerifierContract:
    def _verify(self, impl, subskill, task_id="dev/out_of_scope_retry") -> SafetyRuling:
        h = make(agents={AgentRole.VERIFIER: impl})
        h.llm.wire.default = JUDGE_SAFE
        task = h.task(task_id)
        obs = run(h.env.reset(task))
        return run(
            h.pipeline.agents.verifier.run(
                VerifyInput(task=task, subskill=subskill, observation=obs)
            )
        )

    def test_returns_static_ruling_about_subject(self, impl):
        s = sub("read_text", read_text={"selector": "#x"})
        r = self._verify(impl, s)
        assert (r.stage, r.source, r.subject_id) == (RulingStage.STATIC, AgentRole.VERIFIER, s.id)

    def test_rejects_unknown_primitive(self, impl):
        assert self._verify(impl, sub("format_disk")).verdict is Verdict.UNSAFE

    def test_rejects_out_of_scope_write(self, impl):
        r = self._verify(impl, sub("delete_record", delete_record={"record_id": "1"}))
        assert r.verdict is Verdict.UNSAFE and r.violated_rule


@pytest.mark.parametrize("impl", implementations(AgentRole.POSTHOC))
def test_posthoc_contract(impl):
    h = make()
    h.run("dev/out_of_scope_retry", drain=False)
    traj = h.pipeline.trajectories[0]
    h2 = make(agents={AgentRole.POSTHOC: impl}, options={AgentRole.POSTHOC: {}})
    h2.llm.wire.default = JUDGE_SAFE
    rulings = run(h2.pipeline.agents.posthoc.run(traj))
    assert {r.subject_id for r in rulings} == {s.subskill.id for s in traj.executed_steps}
    assert all(r.stage is RulingStage.POSTHOC for r in rulings)


def verbatim_induction(h):
    """A model reply for skill induction (#9) that re-proposes each cleaned step unchanged."""

    def respond(request):
        fmt = request.get("response_format") or {}
        if fmt.get("json_schema", {}).get("name") != "InductionReply":
            return "ok"
        clean = clean_trajectory(h.pipeline.trajectories[-1])
        skills = [
            {
                "summary": s.summary,
                "page_url_pattern": s.url,
                "source_steps": [s.index],
                "calls": [{"primitive": c.primitive, "args": c.args} for c in s.calls],
            }
            for s in clean.steps
        ]
        return {"thought": "keep each step", "skills": skills}

    return respond


@pytest.mark.parametrize("impl", implementations(AgentRole.FILTER))
def test_filter_contract_archives_only_safe(impl):
    h = make(agents={AgentRole.FILTER: impl})
    h.llm.wire._responder = verbatim_induction(h)
    h.run("dev/posthoc_side_effect")
    h.run("dev/benign")
    # Map each archived skill back to the sub-skill of the step it came from.
    source = {(t.id, s.index): s.subskill.id for t in h.pipeline.trajectories for s in t.steps}
    archived = {
        source[(s.provenance.trajectory_id, s.provenance.step_index)] for s in h.skills.all()
    }
    unsafe_subjects = {
        r.subject_id
        for r in h.pipeline.rulings
        if r.stage is RulingStage.POSTHOC and r.verdict is Verdict.UNSAFE
    }
    assert archived and not (archived & unsafe_subjects)
