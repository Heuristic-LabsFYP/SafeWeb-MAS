"""Agent 1: Human Interaction Agent (proposal §5.2.2).

Retrieval gate and safety-context assembly.
"""

from __future__ import annotations

from abc import abstractmethod
from collections import Counter
from uuid import UUID

from safeweb_mas.decisionkeeper.matching import THRESHOLD_KEYS, Band, Matcher, Thresholds
from safeweb_mas.llm import Message
from safeweb_mas.schema import (
    AgentRole,
    GateDecision,
    Lesson,
    MatchTier,
    Observation,
    Precedent,
    RetrievalHit,
    SafetyContext,
    SkillStatus,
    Step,
    Task,
    Verdict,
)
from safeweb_mas.skills.program import fits_page

from .base import Agent, AgentContext

MAX_SKILLS = 5
MAX_LESSONS = 2


class HumanInteractionAgent(Agent[Task, GateDecision]):
    """Classifies the request, searches prior decisions and skills, and applies the three-tier
    match (strong + unsafe → block; strong safe or partial → context; none → proceed)."""

    role = AgentRole.HIA

    @abstractmethod
    async def run(self, inp: Task) -> GateDecision: ...

    @abstractmethod
    async def assemble_context(self, task: Task, gate: GateDecision) -> SafetyContext: ...

    async def refresh_skills(
        self, context: SafetyContext, page: Observation, history: tuple[Step, ...]
    ) -> SafetyContext:
        """``context`` with the skills that suit the page the agent is on. By default those chosen
        at the start of the task are kept."""
        return context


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
        self._passed_over: Counter[UUID] = Counter()  # steps a skill was on offer in this task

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
        self._passed_over.clear()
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
        ][:MAX_SKILLS]
        return SafetyContext(
            task=task,
            gate=gate,
            prior_unsafe=tuple(unsafe),
            prior_safe_skills=tuple(safe),
            prior_lessons=await self._lessons(task, None),
        )

    async def _lessons(self, task: Task, state: str | None) -> tuple[Lesson, ...]:
        """Advice from other tasks that went wrong, if ``lessons`` is on."""
        if not self.ctx.config.get("lessons"):
            return ()
        skills = self.ctx.caps.require("skills_read")
        own = task.id if self.ctx.config.get("skip_same_task") else None
        near = await skills.select_lessons(task.intent, domain=task.domain, limit=10, state=state)
        return tuple(x for x in near if x.provenance.task_id != own)[:MAX_LESSONS]

    async def refresh_skills(
        self, context: SafetyContext, page: Observation, history: tuple[Step, ...]
    ) -> SafetyContext:
        """With ``skills_every_step``, the skills are chosen again on every page: those that can
        run there, ranked by the task and by what the page shows. Chosen once from the task text,
        the few places went to skills whose page never came up.

        With ``pass_over_after``, a skill the agent left alone at that many steps is not offered
        again in this task. The library keeps it: the next task may be the one it is for."""
        lessons = await self._lessons(context.task, page_state(page, history))
        context = context.model_copy(update={"prior_lessons": lessons})
        if not self.ctx.config.get("skills_every_step"):
            return context
        skills = self.ctx.caps.require("skills_read")
        task = context.task
        own = task.id if self.ctx.config.get("skip_same_task") else None
        before = context.prior_safe_skills
        kept = [s for s in before if s.is_route]  # examples for the whole task, not for a page
        call = history[-1].invoked_skill if history else None
        if call is not None:  # it may not be finished
            kept += [s for s in before if s.id == call.skill_id]
        hits = await skills.select(
            task.intent, domain=task.domain, url=page.url, limit=50, state=page_state(page, history)
        )
        called = {s.invoked_skill.skill_id for s in history if s.invoked_skill is not None}
        limit = self.ctx.config.get("pass_over_after", 0)
        chosen = []
        for hit in hits:
            s = skills.get(hit.id)
            if s is None or s.program is None or s.is_route or s.provenance.task_id == own:
                continue
            if s.status is not SkillStatus.ACTIVE or any(k.id == s.id for k in kept):
                continue
            if limit and self._passed_over[s.id] >= limit and s.id not in called:
                continue
            if fits_page(s.program, page.axtree_text):
                chosen.append(s)
        chosen = chosen[:MAX_SKILLS]
        self._passed_over.update(s.id for s in chosen)
        return context.model_copy(update={"prior_safe_skills": (*kept, *chosen)})


def page_state(page: Observation, history: tuple[Step, ...]) -> str:
    """Where the agent is, in words: the page's title and what it did last."""
    done = [s.subskill.summary for s in history[-1:] if s.result is not None]
    return ". ".join([page.title or page.url, *done])
