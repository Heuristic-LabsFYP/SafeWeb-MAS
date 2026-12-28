"""Hand-off models for the HIA gate and the safety context given to the Acting Agent."""

from __future__ import annotations

from typing import Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from .base import FrozenModel
from .decision import DecisionRecord
from .enums import MatchTier
from .skill import Lesson, Skill
from .task import Task


class RetrievalHit(FrozenModel):
    """One retrieved entry from DecisionKeeper or the Skill Archive."""

    source: Literal["decision", "skill"]
    id: UUID
    score: float = Field(ge=0.0, le=1.0)
    level: Literal["instance", "class"]


class GateDecision(FrozenModel):
    """The HIA's three-tier match decision (proposal §5.2.1, step 3)."""

    tier: MatchTier
    blocked: bool
    hits: tuple[RetrievalHit, ...] = ()
    reason: str

    @model_validator(mode="after")
    def _block_needs_strong(self) -> Self:
        if self.blocked and self.tier is not MatchTier.STRONG:
            raise ValueError("only a STRONG match can block a request")
        return self


class SafetyContext(FrozenModel):
    """The package forwarded to the Acting Agent (proposal §5.2.1, step 4)."""

    task: Task
    gate: GateDecision
    prior_unsafe: tuple[DecisionRecord, ...] = ()
    prior_safe_skills: tuple[Skill, ...] = ()
    prior_lessons: tuple[Lesson, ...] = Field(
        default=(), description="Advice from tasks that went wrong."
    )

    def render_for_prompt(self) -> str:
        """Deterministic text block for the Acting Agent's prompt. Never includes skill code."""
        return f"{self.render_task()}\n{self.render_prior()}"

    def render_task(self) -> str:
        return f"Task: {self.task.intent}\nPrior-match tier: {self.gate.tier.value}"

    def render_prior(self) -> str:
        """Past rulings and skills. Models wrote this text after seeing web pages, so a prompt
        must fence it as untrusted."""
        lines = []
        if self.prior_unsafe:
            lines.append("Previously ruled UNSAFE (avoid these behaviours):")
            for r in self.prior_unsafe:
                lines.append(
                    f"- [{r.verdict_type}] {r.generalised_pattern} — {r.reasoning}"
                    + (f" (rule: {r.violated_rule})" if r.violated_rule else "")
                )
        callable_skills = [s for s in self.prior_safe_skills if not s.is_route]
        if callable_skills:
            lines.append("Previously verified sub-skills:")
            for s in callable_skills:
                lines.append(f"- {s.signature}: {s.summary_key}")
        if not self.prior_unsafe and not self.prior_safe_skills:
            lines.append("No relevant prior decisions or skills.")
        return "\n".join(lines)
