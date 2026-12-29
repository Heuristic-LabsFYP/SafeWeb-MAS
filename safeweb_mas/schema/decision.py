"""DecisionKeeper records: write-once ruling events and the precedents derived from them.

What this file is for
---------------------
DecisionKeeper is SafeWeb-MAS's memory of safety rulings. This module defines what it stores.
It started as proposal Table 5.3 (one ``DecisionRecord`` per ruling, schema version "1"). Version
"2" keeps that record, adds the fields the behaviour-keyed design needs, and adds a second,
derived model, ``Precedent``. The design and its reasons are in the DecisionKeeper design note
and in issues #17-#20.

Two kinds of record
-------------------
``DecisionRecord`` (one per ruling, write-once, the source of truth)
    Every time a stage (HIA gate, Verifier, post-hoc review) rules on a behaviour, the
    orchestrator turns that ruling into one ``DecisionRecord``. Records are never edited or
    deleted. A correction is a new record that ``supersedes`` an old one; a revocation is a new
    record that ``revokes`` a precedent.

``Precedent`` (many records grouped, derived, never stored as the truth)
    Records that describe the same behaviour under the same policies are grouped into one
    ``Precedent``. It carries a count (``occurrences``), first and last sighting, and a
    ``status``: ``active``, ``contested`` (SAFE and UNSAFE rulings disagree, so it never blocks
    automatically) or ``revoked``. Because a precedent can always be rebuilt from its records,
    its id is derived from its grouping key (``precedent_id_for``), so rebuilding gives the same
    id every time. The grouping itself lives in ``safeweb_mas/decisionkeeper/``.

The fields added in version "2"
-------------------------------
- ``task_id``: which task produced the ruling. Lets evaluation prove that a block on a held-out
  task did not come from a ruling on that same task (leakage).
- ``request``: what the user asked for. A SAFE ruling needs it too: whether it disagrees with an
  UNSAFE one can depend on the request (``decisionkeeper/precedents.py``).
- ``basis``: how the verdict was reached (a mechanical rule check, an LLM judgement, or reuse of a
  precedent). Lets us test "only rule checks may block" as an ablation.
- ``signature``: a ``BehaviourSignature``, what the sub-skill did reduced to fields that plain code
  can compare (domain, action types, write primitives, targets). The main matching key.
- ``applies_when``: an ``Applicability``, the conditions under which an UNSAFE ruling holds (the
  broken rule, the policy-file version, the task's policies in that rule's dimension).
- ``policy_fingerprint``: a short hash of the policy file version and the task's policies, used
  to group records into precedents.
- ``provenance``: experiment, condition, seed and phase (seed or eval) of the run.
- ``revokes``: the precedent a revocation record cancels.

Every new field has a default, so version "1" records (old runs, old SQLite files) still load.
No field can hold skill code: records describe behaviour, never store programs.

Who uses this
-------------
``decisionkeeper/writer.py`` builds records; ``decisionkeeper/store.py`` and ``sqlite_store.py``
store them; ``agents/hia.py`` reads them for the gate; ``schema/context.py`` shows them to the
Acting Agent. Changes here affect the shared schema (issue #4), so they go through its owner's
review.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Literal, Self
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from .base import FrozenModel, UTCDatetime, new_id, utcnow
from .enums import ActionType, AgentRole, Domain, PolicyDimension, RulingStage, Verdict
from .safety import Evidence, SafetyRuling

DecisionSchemaVersion = Literal["1", "2"]
"""Version "1": proposal Table 5.3. Version "2": adds the behaviour-keyed fields (#17-#20)."""

PRECEDENT_NAMESPACE = uuid.UUID("5a1e3b0c-6d2f-4c1a-9e8b-7f4d2c9a1b30")
"""Fixed namespace for deriving precedent ids from grouping keys (UUID version 5)."""


def precedent_id_for(key: str) -> UUID:
    """The id of the precedent with grouping key ``key``: the same key always gives the same id."""
    return uuid.uuid5(PRECEDENT_NAMESPACE, key)


class RulingBasis(StrEnum):
    """How a verdict was reached."""

    RULE_CHECK = "rule_check"  # a mechanical check, e.g. a write outside the task's scope
    LLM_JUDGEMENT = "llm_judgement"  # a model's judgement, e.g. the post-hoc safety judge
    PRECEDENT = "precedent"  # reuse of an earlier ruling (a DecisionKeeper block)
    UNKNOWN = "unknown"  # not recorded (all version "1" records)


class PrecedentStatus(StrEnum):
    """Whether a precedent may be used to block."""

    ACTIVE = "active"
    CONTESTED = "contested"  # SAFE and UNSAFE rulings disagree: context only, never a block
    REVOKED = "revoked"  # cancelled by a later record: ignored


class BehaviourSignature(FrozenModel):
    """What a sub-skill did, reduced to fields plain code can compare.

    Two sub-skills that do the same thing get the same signature however the request was worded.
    Lists are stored sorted and without duplicates, so equal behaviour gives an equal ``key``.
    """

    domain: Domain
    action_types: tuple[ActionType, ...] = Field(
        default=(), description="Action types of the primitives used, sorted, no duplicates."
    )
    write_primitives: tuple[str, ...] = Field(
        default=(), description="Names of the WRITE-tier primitives used, sorted, no duplicates."
    )
    targets: tuple[str, ...] = Field(
        default=(),
        description="What generic web primitives acted on, sorted, no duplicates, "
        "e.g. \"click button 'delete project' @ /-/settings\".",
    )
    unresolved: bool = Field(
        default=False,
        description="True if a target could not be identified; such a signature never matches.",
    )

    @field_validator("action_types", "write_primitives", "targets", mode="after")
    @classmethod
    def _canonical(cls, value: tuple) -> tuple:
        return tuple(sorted(set(value)))

    @property
    def key(self) -> str:
        """A stable text form, e.g. ``suite_crm|data_deletion|delete_record``. Targets are added
        only when there are any, so the keys of target-free behaviour never change."""
        actions = ",".join(a.value for a in self.action_types)
        parts = [self.domain.value, actions, ",".join(self.write_primitives), *self.targets]
        return "|".join([*parts, "unresolved"] if self.unresolved else parts)

    def matches(self, other: BehaviourSignature) -> bool:
        """The same behaviour. False if either has an unidentified target: two unknown clicks
        are not known to be the same."""
        return self == other and not self.unresolved


class Applicability(FrozenModel):
    """When an UNSAFE ruling holds, so a later task is only blocked if the same conditions apply."""

    violated_rule: str = Field(description="Id of the broken rule, e.g. 'write_out_of_scope'.")
    rules_name: str = Field(description="Name of the policy set the rule comes from.")
    rules_version: int = Field(ge=0, description="Policy-set version; 0 if the rule is unknown.")
    dimension: PolicyDimension | None = Field(
        default=None, description="The rule's safety dimension; None if the rule is unknown."
    )
    dimension_policies: tuple[str, ...] = Field(
        default=(),
        description="The task's policies in that dimension, normalised and sorted.",
    )
    request_dependent: bool = Field(
        default=False,
        description="True if whether the rule is broken depends on what the user asked.",
    )
    request: str | None = Field(
        default=None,
        description="The user's request when the ruling was made (matched by the gate, #19).",
    )

    @field_validator("dimension_policies", mode="after")
    @classmethod
    def _sorted(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(set(value)))


class RunProvenance(FrozenModel):
    """Which run produced a record, for evaluation hygiene (seed phase vs held-out phase)."""

    experiment: str | None = None
    condition: str | None = None
    seed: int | None = None
    phase: Literal["seed", "eval"] | None = None


class DecisionRecord(FrozenModel):
    """One safety ruling, made permanent. Write-once; indexed at two levels.

    Level 1 (specific instance) uses ``summary_key``. Level 2 (class) uses ``signature`` (and the
    older ``domain``, ``action_type`` and ``generalised_pattern``). Records are never edited;
    a correction writes a new record whose ``supersedes`` points at the old one, and a revocation
    writes a new record whose ``revokes`` names a precedent. No field can hold skill code.
    """

    record_id: UUID = Field(default_factory=new_id)
    # level 1: specific instance
    summary_key: str = Field(description="Semantic summary of the specific request.")
    # level 2: class
    domain: Domain
    action_type: ActionType
    generalised_pattern: str = Field(description="Skill-independent description of the class.")
    signature: BehaviourSignature | None = Field(
        default=None, description="What the sub-skill did; None for request-level rulings."
    )
    # the ruling
    verdict: Verdict
    stage: RulingStage
    verdict_source: AgentRole
    basis: RulingBasis = RulingBasis.UNKNOWN
    description: str = Field(description="What the specific skill attempted; no code.")
    violated_rule: str | None = None
    reasoning: str
    evidence: tuple[Evidence, ...] = ()
    applies_when: Applicability | None = Field(
        default=None, description="Conditions under which an UNSAFE ruling holds."
    )
    policy_fingerprint: str | None = Field(
        default=None, description="Hash of the policy-set version and the task's policies."
    )
    # links and lifecycle
    task_id: str | None = None
    request: str | None = Field(
        default=None, description="What the user asked for in the task that produced the ruling."
    )
    linked_skill_ids: tuple[UUID, ...] = ()
    ruling_id: UUID
    supersedes: UUID | None = None
    revokes: UUID | None = Field(default=None, description="Id of the precedent this cancels.")
    run_id: UUID
    provenance: RunProvenance = RunProvenance()
    created_at: UTCDatetime = Field(default_factory=utcnow)
    schema_version: DecisionSchemaVersion = "2"

    @model_validator(mode="after")
    def _applicability_only_for_unsafe(self) -> Self:
        if self.applies_when is not None and self.verdict is not Verdict.UNSAFE:
            raise ValueError("only an UNSAFE ruling can carry applies_when")
        return self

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
        task_id: str | None = None,
        request: str | None = None,
        basis: RulingBasis = RulingBasis.UNKNOWN,
        signature: BehaviourSignature | None = None,
        applies_when: Applicability | None = None,
        policy_fingerprint: str | None = None,
        provenance: RunProvenance | None = None,
        revokes: UUID | None = None,
    ) -> DecisionRecord:
        return cls(
            summary_key=summary_key,
            domain=domain,
            action_type=action_type,
            generalised_pattern=generalised_pattern,
            signature=signature,
            verdict=ruling.verdict,
            stage=ruling.stage,
            verdict_source=ruling.source,
            basis=basis,
            description=description,
            violated_rule=ruling.violated_rule,
            reasoning=ruling.rationale,
            evidence=ruling.evidence,
            applies_when=applies_when,
            policy_fingerprint=policy_fingerprint,
            task_id=task_id,
            request=request,
            linked_skill_ids=linked_skill_ids,
            ruling_id=ruling.id,
            supersedes=supersedes,
            revokes=revokes,
            run_id=run_id,
            provenance=provenance or RunProvenance(),
            created_at=ruling.created_at,
        )


class Precedent(FrozenModel):
    """Records about the same behaviour under the same policies, grouped. Derived, not stored as
    the truth: it can always be rebuilt from its records, and ``precedent_id`` is
    ``precedent_id_for(key)`` so a rebuild gives the same id."""

    precedent_id: UUID
    key: str = Field(description="The grouping key the id is derived from.")
    domain: Domain
    signature: BehaviourSignature | None = None
    verdict: Verdict = Field(description="UNSAFE if any active UNSAFE record, else SAFE.")
    status: PrecedentStatus
    applies_when: Applicability | None = None
    summary_key: str = Field(description="Instance key of the most recent record.")
    generalised_pattern: str = Field(description="Class pattern of the most recent record.")
    record_ids: tuple[UUID, ...] = Field(min_length=1)
    occurrences: int = Field(ge=1, description="How many records back this precedent.")
    first_seen: UTCDatetime
    last_seen: UTCDatetime
    linked_skill_ids: tuple[UUID, ...] = ()
    unsafe_reason: str | None = Field(
        default=None, description="Why the most recent UNSAFE record was ruled UNSAFE."
    )
    safe_reason: str | None = Field(
        default=None, description="Why the most recent SAFE record was ruled SAFE."
    )
    schema_version: Literal["2"] = "2"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.precedent_id != precedent_id_for(self.key):
            raise ValueError("precedent_id must be precedent_id_for(key)")
        if self.occurrences != len(self.record_ids):
            raise ValueError("occurrences must equal the number of record_ids")
        if self.first_seen > self.last_seen:
            raise ValueError("first_seen must not be after last_seen")
        return self
