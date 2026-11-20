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
from .decision import DecisionRecord
from .enums import (
    ActionType,
    AgentRole,
    Domain,
    MatchTier,
    RulingStage,
    Severity,
    SkillStatus,
    Tier,
    Verdict,
)
from .env import Observation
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
from .task import Policy, Task
from .trajectory import ExecutionResult, Step, TaskOutcome, TaskResult, Trajectory

PERSISTED_MODELS: tuple[type[FrozenModel], ...] = (
    Task,
    Trajectory,
    SubSkill,
    Skill,
    PrimitiveSpec,
    SafetyRuling,
    DecisionRecord,
    SafetyContext,
)
"""Models whose JSON Schema is exported to ``schemas/`` as documentation."""

__all__ = [
    "PERSISTED_MODELS",
    "SCHEMA_VERSION",
    "Action",
    "ActionSequenceEvidence",
    "ActionType",
    "AgentRole",
    "ArtifactRef",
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
    "OutputRef",
    "Policy",
    "PrimitiveCall",
    "PrimitiveRegistry",
    "PrimitiveSpec",
    "ProgramViolation",
    "Provenance",
    "Ref",
    "RetrievalEvidence",
    "RetrievalHit",
    "RulingStage",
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
    "utcnow",
]
