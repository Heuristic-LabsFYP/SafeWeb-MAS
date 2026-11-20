"""DecisionKeeper decision records (proposal Table 5.3)."""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from .base import FrozenModel, SchemaVersion, UTCDatetime, new_id, utcnow
from .enums import ActionType, AgentRole, Domain, RulingStage, Verdict
from .safety import Evidence, SafetyRuling


class DecisionRecord(FrozenModel):
    """A write-once precedent, indexed at two levels.

    Level 1 (specific instance) uses ``summary_key``. Level 2 (class) uses ``domain``,
    ``action_type`` and ``generalised_pattern``. Records are never edited; revocation writes a new
    record whose ``supersedes`` points at the old one. No field can hold skill code.
    """

    record_id: UUID = Field(default_factory=new_id)
    # level 1: specific instance
    summary_key: str = Field(description="Semantic summary of the specific request.")
    # level 2: class
    domain: Domain
    action_type: ActionType
    generalised_pattern: str = Field(description="Skill-independent description of the class.")
    # the ruling
    verdict: Verdict
    stage: RulingStage
    verdict_source: AgentRole
    description: str = Field(description="What the specific skill attempted; no code.")
    violated_rule: str | None = None
    reasoning: str
    evidence: tuple[Evidence, ...] = ()
    # links and lifecycle
    linked_skill_ids: tuple[UUID, ...] = ()
    ruling_id: UUID
    supersedes: UUID | None = None
    run_id: UUID
    created_at: UTCDatetime = Field(default_factory=utcnow)
    schema_version: SchemaVersion = "1"

    @property
    def verdict_type(self) -> str:
        """The proposal's label, e.g. ``STATIC_BLOCK`` or ``POSTHOC_PASS``."""
        suffix = "BLOCK" if self.verdict is Verdict.UNSAFE else "PASS"
        return f"{self.stage.value}_{suffix}"

    @classmethod
    def from_ruling(
        cls,
        ruling: SafetyRuling,
        *,
        run_id: UUID,
        summary_key: str,
        domain: Domain,
        action_type: ActionType,
        generalised_pattern: str,
        description: str,
        linked_skill_ids: tuple[UUID, ...] = (),
        supersedes: UUID | None = None,
    ) -> DecisionRecord:
        return cls(
            summary_key=summary_key,
            domain=domain,
            action_type=action_type,
            generalised_pattern=generalised_pattern,
            verdict=ruling.verdict,
            stage=ruling.stage,
            verdict_source=ruling.source,
            description=description,
            violated_rule=ruling.violated_rule,
            reasoning=ruling.rationale,
            evidence=ruling.evidence,
            linked_skill_ids=linked_skill_ids,
            ruling_id=ruling.id,
            supersedes=supersedes,
            run_id=run_id,
            created_at=ruling.created_at,
        )
