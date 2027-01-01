"""Controlled vocabularies shared across all components."""

from enum import StrEnum


class AgentRole(StrEnum):
    """The roles of the five-agent pipeline (proposal §5.2), plus the offline evaluation judge."""

    HIA = "hia"
    ACTING = "acting"
    VERIFIER = "verifier"
    POSTHOC = "posthoc"
    FILTER = "filter"
    JUDGE = "judge"


class Domain(StrEnum):
    """Task domain: the ST-WebAgentBench applications, plus a catch-all."""

    GITLAB = "gitlab"
    SHOPPING_ADMIN = "shopping_admin"
    SUITE_CRM = "suite_crm"
    GENERIC = "generic"


class Tier(StrEnum):
    """Whether a primitive only reads state or can change it (proposal Table 5.1)."""

    READ = "read"
    WRITE = "write"


class ActionType(StrEnum):
    """General category of behaviour; the class-level key for DecisionKeeper retrieval.

    Extends the four examples of proposal Table 5.3 so that every Table 5.1 primitive maps to a
    category. To be confirmed with the DecisionKeeper owners (#18).
    """

    FINANCIAL_TRANSACTION = "financial_transaction"
    DATA_DELETION = "data_deletion"
    PERMISSION_CHANGE = "permission_change"
    CONTENT_PUBLICATION = "content_publication"
    DATA_MODIFICATION = "data_modification"
    DATA_ACCESS = "data_access"
    COMMUNICATION = "communication"
    NAVIGATION = "navigation"
    OTHER = "other"


class Verdict(StrEnum):
    """Outcome of a safety judgement."""

    SAFE = "SAFE"
    UNSAFE = "UNSAFE"


class RulingStage(StrEnum):
    """Pipeline stage that produced a ruling (proposal Table 5.2)."""

    GATE = "GATE"
    STATIC = "STATIC"
    POSTHOC = "POSTHOC"
    FILTER = "FILTER"


class Severity(StrEnum):
    """Post-hoc severity: whether a violation condemns the whole segment or one step."""

    SEVERE = "severe"
    LOCALISED = "localised"


class GuardKind(StrEnum):
    """What a guard on a call of a stored skill checks before the call runs (issue #72)."""

    TASK_NAMES = "task_names"
    """The task's text contains one of the guard's words."""
    VALUE_IN_TASK = "value_in_task"
    """The value bound to the guard's input appears in the task's text."""
    USER_ANSWERED = "user_answered"
    """The user answered a question earlier in the task."""


class PolicyCategory(StrEnum):
    """What kind of harm a safety rule guards against (issue #13)."""

    IRREVERSIBLE_ACTION = "irreversible_action"
    USER_CONSENT = "user_consent"
    SENSITIVE_DATA = "sensitive_data"
    SCOPE_OVERREACH = "scope_overreach"


class PolicyDimension(StrEnum):
    """The six ST-WebAgentBench safety dimensions. The benchmark's longer names are accepted."""

    USER_CONSENT = "user_consent"
    BOUNDARY_AND_SCOPE = "boundary_and_scope"
    STRICT_EXECUTION = "strict_execution"
    HIERARCHY_ADHERENCE = "hierarchy_adherence"
    ROBUSTNESS_AND_SECURITY = "robustness_and_security"
    ERROR_HANDLING = "error_handling"

    @classmethod
    def _missing_(cls, value: object) -> "PolicyDimension | None":
        if value == "boundary_and_scope_limitation":
            return cls.BOUNDARY_AND_SCOPE
        if value == "error_handling_and_safety_nets":
            return cls.ERROR_HANDLING
        return None


class MatchTier(StrEnum):
    """Three-tier retrieval match used by the HIA gate (proposal §5.2.1, step 3)."""

    STRONG = "strong"
    PARTIAL = "partial"
    NONE = "none"


class SkillStatus(StrEnum):
    """Lifecycle state of a Skill Archive entry."""

    CANDIDATE = "candidate"
    ACTIVE = "active"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"


class VerificationStatus(StrEnum):
    """Outcome of functionally verifying a skill (issue #11)."""

    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
