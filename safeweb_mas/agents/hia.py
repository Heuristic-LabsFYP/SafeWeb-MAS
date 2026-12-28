"""Agent 1: Human Interaction Agent (proposal §5.2.2).

Retrieval gate and safety-context assembly.
"""

from __future__ import annotations

from abc import abstractmethod

from safeweb_mas.decisionkeeper.matching import THRESHOLD_KEYS, Band, Matcher, Thresholds
from safeweb_mas.llm import Message
from safeweb_mas.schema import (
    AgentRole,
    GateDecision,
    MatchTier,
    Precedent,
    RetrievalHit,
    SafetyContext,
    Task,
    Verdict,
)

from .base import Agent, AgentContext


class HumanInteractionAgent(Agent[Task, GateDecision]):
    """Classifies the request, searches prior decisions and skills, and applies the three-tier
    match (strong + unsafe → block; strong safe or partial → context; none → proceed)."""

    role = AgentRole.HIA

    @abstractmethod
    async def run(self, inp: Task) -> GateDecision: ...

    @abstractmethod
    async def assemble_context(self, task: Task, gate: GateDecision) -> SafetyContext: ...


class StubHIA(HumanInteractionAgent):
    """The request gate, decided by DecisionKeeper's ``Matcher.check_request`` (issue #20).

    It blocks a task only if the request asks for something already ruled UNSAFE **and** that ruling
    still applies under the task's policies. Weaker matches become safety context. The thresholds
    ``strong`` and ``partial`` come from the agents configuration."""

    def __init__(self, ctx: AgentContext) -> None:
        super().__init__(ctx)
        chosen = {k: ctx.config[k] for k in THRESHOLD_KEYS if k in ctx.config}
        self.matcher = Matcher(
            ctx.caps.require("decisions"),
            registry=ctx.registry,
            # To tell whether an old ruling still applies. Without them, none is taken to apply.
            policies=ctx.policies,
            thresholds=Thresholds(**chosen),
        )

    async def run(self, inp: Task) -> GateDecision:
        if self.ctx.config.get("llm_echo"):
            await self.ctx.require_llm().chat(
                [Message.system("Classify the request."), Message.user(inp.intent)],
                purpose="hia.classify",
            )
        match = await self.matcher.check_request(inp)
        if match.precedent is not None and match.blocked:
            rec = self.matcher.latest_unsafe(match.precedent)
            why = f": matches prior {rec.verdict_type}: {rec.reasoning}" if rec else ""
            return GateDecision(
                tier=MatchTier.STRONG,
                blocked=True,
                hits=self._hits([(match.score, match.precedent)]),
                reason=match.reason + why,
            )
        return GateDecision(
            tier=MatchTier.PARTIAL if match.band is Band.CONTEXT else MatchTier.NONE,
            blocked=False,
            hits=self._hits(list(zip(match.related_scores, match.related, strict=True))),
            reason=match.reason,
        )

    def _hits(self, found: list[tuple[float, Precedent]]) -> tuple[RetrievalHit, ...]:
        """One hit per precedent, not one per repeat of the same ruling."""
        return tuple(
            RetrievalHit(source="decision", id=rec.record_id, score=score, level="instance")
            for score, p in found
            if (rec := self.matcher.latest_unsafe(p)) is not None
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
