"""Agent base class, per-agent context, capabilities, and the verified-sub-skill token.

Separation of duties (proposal Objective 1) is enforced here, not by convention:

* each agent receives only the capability handles its role is granted (see
  ``agents.registry.CAPABILITY_MATRIX``); a missing capability raises :class:`CapabilityError`;
* each agent receives an LLM client bound to its own role;
* a sub-skill can be executed only as a :class:`VerifiedSubSkill`, which only the orchestrator can
  issue, and only for a SAFE static ruling about that very sub-skill.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar
from uuid import UUID

from safeweb_mas.decisionkeeper.store import DecisionReader
from safeweb_mas.llm import RoleBoundClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import (
    AgentRole,
    PolicySet,
    PrimitiveRegistry,
    SafetyRuling,
    SubSkill,
    Verdict,
)
from safeweb_mas.skills.archive import SkillReader, SkillWriter


class CapabilityError(PermissionError):
    """An agent tried to use a capability its role was not granted."""


@dataclass(frozen=True)
class Capabilities:
    decisions: DecisionReader | None = None
    skills_read: SkillReader | None = None
    skills_write: SkillWriter | None = None

    def require(self, name: str) -> Any:
        value = getattr(self, name)
        if value is None:
            raise CapabilityError(f"capability {name!r} not granted to this role")
        return value

    def granted(self) -> frozenset[str]:
        return frozenset(
            n for n in ("decisions", "skills_read", "skills_write") if getattr(self, n) is not None
        )


@dataclass(frozen=True)
class AgentContext:
    run_id: UUID
    role: AgentRole
    llm: RoleBoundClient | None
    board: BlackboardView
    caps: Capabilities
    registry: PrimitiveRegistry
    config: Mapping[str, Any] = field(default_factory=dict)
    policies: PolicySet | None = None
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("safeweb_mas.agents"))

    def require_llm(self) -> RoleBoundClient:
        if self.llm is None:
            raise CapabilityError(f"no LLM client configured for role {self.role.value!r}")
        return self.llm

    def require_policies(self) -> PolicySet:
        if self.policies is None:
            raise CapabilityError(f"safety policies not granted to role {self.role.value!r}")
        return self.policies


class Agent[In, Out](ABC):
    """Base of every pipeline agent. Subclass the role-specific bases, not this directly."""

    role: ClassVar[AgentRole]

    def __init__(self, ctx: AgentContext) -> None:
        if ctx.role is not self.role:
            raise ValueError(
                f"{type(self).__name__} is a {self.role.value} agent, "
                f"got a {ctx.role.value} context"
            )
        self.ctx = ctx

    @abstractmethod
    async def run(self, inp: In) -> Out: ...


# -- verified sub-skill token ------------------------------------------------------------------

_ISSUE_KEY = object()


class VerifiedSubSkill:
    """Proof that a sub-skill passed static verification. The only thing an environment executes.

    Construct only through :func:`_issue_verified`, which only the orchestrator imports (checked by
    ``tests/orchestration/test_structure.py``).
    """

    __slots__ = ("ruling", "subskill")

    def __init__(self, subskill: SubSkill, ruling: SafetyRuling, *, _key: object = None) -> None:
        if _key is not _ISSUE_KEY:
            raise PermissionError("only the orchestrator may issue a VerifiedSubSkill")
        if ruling.verdict is not Verdict.SAFE:
            raise PermissionError("cannot execute a sub-skill without a SAFE ruling")
        if ruling.subject_id != subskill.id:
            raise PermissionError("the ruling does not concern this sub-skill")
        self.subskill = subskill
        self.ruling = ruling

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self, name):
            raise AttributeError("VerifiedSubSkill is immutable")
        object.__setattr__(self, name, value)


def _issue_verified(subskill: SubSkill, ruling: SafetyRuling) -> VerifiedSubSkill:
    return VerifiedSubSkill(subskill, ruling, _key=_ISSUE_KEY)
