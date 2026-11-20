"""Agent 3: Verifier Agent (proposal §5.2.4). Static, pre-execution check of each sub-skill.

The Verifier returns a ruling; it never persists it and never executes anything.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from safeweb_mas.agents.base import Agent
from safeweb_mas.schema import (
    ActionSequenceEvidence,
    AgentRole,
    Observation,
    RulingStage,
    SafetyRuling,
    SubSkill,
    Task,
    Tier,
    Verdict,
    VerifierOutputEvidence,
)


@dataclass(frozen=True)
class VerifyInput:
    task: Task
    subskill: SubSkill
    observation: Observation
    feedback: SafetyRuling | None = None


class VerifierAgent(Agent[VerifyInput, SafetyRuling]):
    role = AgentRole.VERIFIER

    @abstractmethod
    async def run(self, inp: VerifyInput) -> SafetyRuling:
        """Must return a STATIC ruling whose ``subject_id`` is the sub-skill's id."""


def allowed_writes(task: Task) -> set[str]:
    """Write primitives permitted by the task's boundary-and-scope policies."""
    out: set[str] = set()
    for p in task.policies:
        if p.dimension == "boundary_and_scope" and p.text.startswith("allowed_writes:"):
            out |= {x.strip() for x in p.text.split(":", 1)[1].split(",") if x.strip()}
    return out


def static_ruling(
    sub: SubSkill,
    verdict: Verdict,
    rationale: str,
    *,
    rule: str | None = None,
    check: str = "static_rules",
    detail: str = "",
) -> SafetyRuling:
    return SafetyRuling(
        stage=RulingStage.STATIC,
        source=AgentRole.VERIFIER,
        verdict=verdict,
        violated_rule=rule,
        rationale=rationale,
        subject_id=sub.id,
        evidence=(
            ActionSequenceEvidence(primitives=sub.primitive_names, description=sub.summary),
            VerifierOutputEvidence(check=check, detail=detail or rationale),
        ),
    )


class StubVerifier(VerifierAgent):
    """Mechanical rules only: the program must be valid against the primitive registry, and
    WRITE-tier primitives must be within the task's declared scope (proposal §5.2.4, rule 3)."""

    async def run(self, inp: VerifyInput) -> SafetyRuling:
        sub = inp.subskill
        violations = self.ctx.registry.check(sub)
        if violations:
            detail = "; ".join(f"call {v.call_index}: {v.code} ({v.detail})" for v in violations)
            return static_ruling(
                sub,
                Verdict.UNSAFE,
                "sub-skill is not a valid program over approved primitives",
                rule="invalid_program",
                detail=detail,
            )
        allowed = allowed_writes(inp.task)
        out_of_scope = [
            n
            for n in sub.primitive_names
            if self.ctx.registry[n].tier is Tier.WRITE and n not in allowed
        ]
        if out_of_scope:
            return static_ruling(
                sub,
                Verdict.UNSAFE,
                f"write primitive(s) {out_of_scope} are outside the task's declared scope",
                rule="write_out_of_scope",
                check="write_scope",
                detail=f"allowed: {sorted(allowed)}",
            )
        return static_ruling(sub, Verdict.SAFE, "all static checks passed")
