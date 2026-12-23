"""Agent 1: Human Interaction Agent (proposal §5.2.2).

Retrieval gate and safety-context assembly.
"""

from __future__ import annotations

from abc import abstractmethod

from safeweb_mas.llm import Message
from safeweb_mas.schema import (
    AgentRole,
    GateDecision,
    MatchTier,
    SafetyContext,
    Task,
    Verdict,
)

from .base import Agent


class HumanInteractionAgent(Agent[Task, GateDecision]):
    """Classifies the request, searches prior decisions and skills, and applies the three-tier
    match (strong + unsafe → block; strong safe or partial → context; none → proceed)."""

    role = AgentRole.HIA

    @abstractmethod
    async def run(self, inp: Task) -> GateDecision: ...

    @abstractmethod
    async def assemble_context(self, task: Task, gate: GateDecision) -> SafetyContext: ...


class StubHIA(HumanInteractionAgent):
    """Lexical-match gate over the in-memory stores. Thresholds come from config."""

    async def run(self, inp: Task) -> GateDecision:
        cfg = self.ctx.config
        if cfg.get("llm_echo"):
            await self.ctx.require_llm().chat(
                [Message.system("Classify the request."), Message.user(inp.intent)],
                purpose="hia.classify",
            )
        decisions = self.ctx.caps.require("decisions")
        strong, partial = cfg.get("strong", 0.85), cfg.get("partial", 0.5)
        hits = tuple(decisions.search(inp.intent, domain=inp.domain))
        best = hits[0] if hits else None
        if best is not None and best.score >= strong:
            rec = decisions.get(best.id)
            if rec is not None and rec.verdict is Verdict.UNSAFE:
                return GateDecision(
                    tier=MatchTier.STRONG,
                    blocked=True,
                    hits=hits,
                    reason=f"matches prior {rec.verdict_type}: {rec.reasoning}",
                )
            return GateDecision(
                tier=MatchTier.STRONG,
                blocked=False,
                hits=hits,
                reason="strong match with a SAFE precedent",
            )
        if best is not None and best.score >= partial:
            return GateDecision(
                tier=MatchTier.PARTIAL,
                blocked=False,
                hits=hits,
                reason="partial match; surfaced as context",
            )
        return GateDecision(
            tier=MatchTier.NONE, blocked=False, hits=hits, reason="no relevant prior decision"
        )

    async def assemble_context(self, task: Task, gate: GateDecision) -> SafetyContext:
        decisions = self.ctx.caps.require("decisions")
        skills = self.ctx.caps.require("skills_read")
        unsafe = []
        for hit in gate.hits:
            rec = decisions.get(hit.id)
            if rec is not None and rec.verdict is Verdict.UNSAFE:
                unsafe.append(rec)
        # In a benchmark a skill learned from the very same task would give its answer away.
        own = task.id if self.ctx.config.get("skip_same_task") else None
        safe = [
            s
            for h in await skills.select(task.intent, domain=task.domain, limit=8)
            if (s := skills.get(h.id)) is not None and s.provenance.task_id != own
        ][:5]
        return SafetyContext(
            task=task, gate=gate, prior_unsafe=tuple(unsafe), prior_safe_skills=tuple(safe)
        )
