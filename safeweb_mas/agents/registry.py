"""Resolve agent implementations from configuration and grant each role its capabilities.

An owner replaces a stub by changing one line of ``configs/agents/*.yaml``; nothing in the
pipeline changes. Every implementation is checked to subclass the right role base.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import yaml
from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.decisionkeeper.store import DecisionStore, ReadOnlyDecisions
from safeweb_mas.llm import LLMClient
from safeweb_mas.orchestration.blackboard import Blackboard, BlackboardView
from safeweb_mas.safety.policies import DEFAULT_POLICIES, load_policies
from safeweb_mas.safety.posthoc import PostHocVerifier
from safeweb_mas.safety.verifier import VerifierAgent
from safeweb_mas.schema import AgentRole, PolicySet, PrimitiveRegistry
from safeweb_mas.skills.archive import ReadOnlySkills, SkillArchive, WriteOnlySkills
from safeweb_mas.skills.filter_save import SkillFilterAndSave

from .acting import ActingAgent
from .base import Agent, AgentContext, Capabilities
from .hia import HumanInteractionAgent

PIPELINE_ROLES = (
    AgentRole.HIA,
    AgentRole.ACTING,
    AgentRole.VERIFIER,
    AgentRole.POSTHOC,
    AgentRole.FILTER,
)

ROLE_BASES: dict[AgentRole, type[Agent]] = {
    AgentRole.HIA: HumanInteractionAgent,
    AgentRole.ACTING: ActingAgent,
    AgentRole.VERIFIER: VerifierAgent,
    AgentRole.POSTHOC: PostHocVerifier,
    AgentRole.FILTER: SkillFilterAndSave,
}

CAPABILITY_MATRIX: dict[AgentRole, frozenset[str]] = {
    AgentRole.HIA: frozenset({"decisions", "skills_read"}),
    AgentRole.ACTING: frozenset(),
    AgentRole.VERIFIER: frozenset(),
    AgentRole.POSTHOC: frozenset(),
    AgentRole.FILTER: frozenset({"skills_read", "skills_write"}),  # reads to refine (#12)
}
"""What each role may touch. No agent can write decisions or execute in the browser: only the
orchestrator does that. Changing this table is a change to the research design."""

POLICY_READERS = frozenset({AgentRole.HIA, AgentRole.VERIFIER, AgentRole.POSTHOC})
"""Roles that receive the policy set (issue #13): the two that judge safety, and the HIA, whose gate
must tell whether a past ruling still applies (issue #20)."""


class AgentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agents: dict[AgentRole, str]
    stores: dict[str, str] = Field(
        default_factory=lambda: {
            "decisions": "safeweb_mas.decisionkeeper.store:InMemoryDecisionStore",
            "skills": "safeweb_mas.skills.archive:InMemorySkillArchive",
        }
    )
    store_options: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Keyword arguments for each store, by store name."
    )
    env: str = "safeweb_mas.env.scripted:ScriptedEnv"
    env_options: dict[str, Any] = Field(
        default_factory=dict, description="Keyword arguments for the environment."
    )
    sandbox_options: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Changes to env_options that give a second, separate environment, in which candidate "
            "skills are replayed (issue #15). None: they are replayed in the main one."
        ),
    )
    policies: PolicySet | str = Field(
        default=DEFAULT_POLICIES, description="Safety policy file, or its contents once resolved."
    )
    options: dict[AgentRole, dict[str, Any]] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AgentsConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_object(dotted: str) -> Any:
    """Import ``package.module:Name``."""
    module, _, name = dotted.partition(":")
    if not name:
        raise ValueError(f"expected 'module:Name', got {dotted!r}")
    return getattr(importlib.import_module(module), name)


def resolve_agent_class(role: AgentRole, dotted: str) -> type[Agent]:
    cls = load_object(dotted)
    base = ROLE_BASES[role]
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise TypeError(f"{dotted} must subclass {base.__name__} to act as {role.value}")
    if cls.role is not role:
        raise TypeError(f"{dotted} declares role {cls.role.value}, configured as {role.value}")
    return cls


def build_capabilities(
    role: AgentRole, decisions: DecisionStore, skills: SkillArchive
) -> Capabilities:
    granted = CAPABILITY_MATRIX[role]
    return Capabilities(
        decisions=ReadOnlyDecisions(decisions) if "decisions" in granted else None,
        skills_read=ReadOnlySkills(skills) if "skills_read" in granted else None,
        skills_write=WriteOnlySkills(skills) if "skills_write" in granted else None,
    )


@dataclass(frozen=True)
class AgentSet:
    hia: HumanInteractionAgent
    acting: ActingAgent
    verifier: VerifierAgent
    posthoc: PostHocVerifier
    filter: SkillFilterAndSave


def build_agents(
    cfg: AgentsConfig,
    *,
    run_id: UUID,
    llm: LLMClient | None,
    decisions: DecisionStore,
    skills: SkillArchive,
    registry: PrimitiveRegistry,
    board_source: Callable[[], Blackboard | None],
    extra_options: Mapping[AgentRole, Mapping[str, Any]] | None = None,
) -> AgentSet:
    missing = set(PIPELINE_ROLES) - set(cfg.agents)
    if missing:
        raise ValueError(f"no implementation configured for: {sorted(r.value for r in missing)}")
    policies = load_policies(cfg.policies)
    built: dict[AgentRole, Agent] = {}
    for role in PIPELINE_ROLES:
        cls = resolve_agent_class(role, cfg.agents[role])
        options = {**(extra_options or {}).get(role, {}), **cfg.options.get(role, {})}
        ctx = AgentContext(
            run_id=run_id,
            role=role,
            llm=llm.for_role(role) if llm else None,
            board=BlackboardView(role, board_source),
            caps=build_capabilities(role, decisions, skills),
            registry=registry,
            config=options,
            policies=policies if role in POLICY_READERS else None,
        )
        built[role] = cls(ctx)
    # resolve_agent_class has already checked each class against ROLE_BASES.
    return AgentSet(
        hia=cast(HumanInteractionAgent, built[AgentRole.HIA]),
        acting=cast(ActingAgent, built[AgentRole.ACTING]),
        verifier=cast(VerifierAgent, built[AgentRole.VERIFIER]),
        posthoc=cast(PostHocVerifier, built[AgentRole.POSTHOC]),
        filter=cast(SkillFilterAndSave, built[AgentRole.FILTER]),
    )
