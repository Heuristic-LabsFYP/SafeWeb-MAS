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
