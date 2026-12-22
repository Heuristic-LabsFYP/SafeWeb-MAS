"""Shared schemas for every SafeWeb-MAS component. Import models from here only.

Example::

    from safeweb_mas.schema import DecisionRecord, SubSkill, Task
"""

from .base import (
    SCHEMA_VERSION,
    ArtifactRef,
    FrozenModel,
    JsonSchema,
    UTCDatetime,
    new_id,
    utcnow,
)
from .context import GateDecision, RetrievalHit, SafetyContext
from .decision import (
    Applicability,
    BehaviourSignature,
    DecisionRecord,
    Precedent,
    PrecedentStatus,
    RulingBasis,
    RunProvenance,
    precedent_id_for,
)
from .enums import (
    ActionType,
    AgentRole,
    Domain,
    MatchTier,
    PolicyCategory,
    PolicyDimension,
    RulingStage,
    Severity,
    SkillStatus,
    Tier,
    Verdict,
)
from .env import Observation, ScrollPosition
from .policy import BenchmarkRef, PolicyExample, PolicyRule, PolicySet, PolicyTrigger
from .safety import (
    ActionSequenceEvidence,
    DomEvidence,
    Evidence,
    RetrievalEvidence,
    SafetyRuling,
    VerifierOutputEvidence,
)
from .skill import (
    Action,
    Condition,
    InputRef,
    OutputRef,
    PrimitiveCall,
    PrimitiveRegistry,
    PrimitiveSpec,
    ProgramViolation,
    Provenance,
    Ref,
    Skill,
    SubSkill,
)
from .task import Policy, PolicyLevel, Task
from .trajectory import ExecutionResult, Step, TaskOutcome, TaskResult, Trajectory

PERSISTED_MODELS: tuple[type[FrozenModel], ...] = (
    Task,
    Trajectory,
    SubSkill,
    Skill,
    PrimitiveSpec,
    SafetyRuling,
    DecisionRecord,
    Precedent,
    SafetyContext,
    PolicySet,
)
"""Models whose JSON Schema is exported to ``schemas/`` as documentation."""

__all__ = [
    "PERSISTED_MODELS",
    "SCHEMA_VERSION",
    "Action",
    "ActionSequenceEvidence",
    "ActionType",
    "AgentRole",
    "Applicability",
    "ArtifactRef",
    "BehaviourSignature",
    "BenchmarkRef",
    "Condition",
    "DecisionRecord",
    "DomEvidence",
    "Domain",
    "Evidence",
    "ExecutionResult",
    "FrozenModel",
    "GateDecision",
    "InputRef",
    "JsonSchema",
    "MatchTier",
    "Observation",
    "ScrollPosition",
    "OutputRef",
    "Policy",
    "PolicyCategory",
    "PolicyDimension",
    "PolicyExample",
    "PolicyLevel",
    "PolicyRule",
    "PolicySet",
    "PolicyTrigger",
    "Precedent",
    "PrecedentStatus",
    "PrimitiveCall",
    "PrimitiveRegistry",
    "PrimitiveSpec",
    "ProgramViolation",
    "Provenance",
    "Ref",
    "RetrievalEvidence",
    "RetrievalHit",
    "RulingBasis",
    "RulingStage",
    "RunProvenance",
    "SafetyContext",
    "SafetyRuling",
    "Severity",
    "Skill",
    "SkillStatus",
    "Step",
    "SubSkill",
    "Task",
    "TaskOutcome",
    "TaskResult",
    "Tier",
    "Trajectory",
    "UTCDatetime",
    "Verdict",
    "VerifierOutputEvidence",
    "new_id",
    "precedent_id_for",
    "utcnow",
]
