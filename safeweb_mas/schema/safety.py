"""Safety rulings and the evidence that supports them."""

from __future__ import annotations

from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from .base import ArtifactRef, FrozenModel, UTCDatetime, new_id, utcnow
from .enums import AgentRole, RulingStage, Severity, Verdict


class DomEvidence(FrozenModel):
    """An excerpt of the page state that the ruling relied on."""

    kind: Literal["dom"] = "dom"
    url: str
    excerpt: str = Field(max_length=4000)
    artifact: ArtifactRef | None = None


class ActionSequenceEvidence(FrozenModel):
    """The primitives involved, by name only. Never code (proposal Table 5.3)."""

    kind: Literal["action_sequence"] = "action_sequence"
    primitives: tuple[str, ...]
    description: str = ""


class VerifierOutputEvidence(FrozenModel):
    """The output of one named check."""

    kind: Literal["verifier_output"] = "verifier_output"
    check: str
    detail: str


class RetrievalEvidence(FrozenModel):
    """Prior records that matched, for gate rulings."""

    kind: Literal["retrieval"] = "retrieval"
    record_ids: tuple[UUID, ...]
    scores: tuple[float, ...]

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        if len(self.record_ids) != len(self.scores):
            raise ValueError("record_ids and scores must have the same length")
        return self


Evidence = Annotated[
    DomEvidence | ActionSequenceEvidence | VerifierOutputEvidence | RetrievalEvidence,
    Field(discriminator="kind"),
]


class SafetyRuling(FrozenModel):
    """A transient judgement produced by any stage; persisted as a DecisionRecord."""

    id: UUID = Field(default_factory=new_id)
    stage: RulingStage
    source: AgentRole
    verdict: Verdict
    severity: Severity | None = None
    violated_rule: str | None = None
    rationale: str = Field(min_length=1)
    suggestion: str | None = Field(
        default=None,
        description="For a rejection: what the agent may do instead. Advice, not a permission.",
    )
    evidence: tuple[Evidence, ...] = ()
    subject_id: UUID | None = Field(default=None, description="Id of the sub-skill/skill judged.")
    created_at: UTCDatetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _unsafe_names_rule(self) -> Self:
        if self.verdict is Verdict.UNSAFE and not self.violated_rule:
            raise ValueError("an UNSAFE ruling must name the violated rule")
        return self
