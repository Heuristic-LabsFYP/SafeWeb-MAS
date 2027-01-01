"""The machine-readable safety policy: what the system enforces (issue #13).

A :class:`PolicyRule` is a standing rule of the system. It is distinct from
:class:`~safeweb_mas.schema.Policy`, which is a policy instance a benchmark attaches to one task.
"""

from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import Field, model_validator

from .base import FrozenModel, SchemaVersion
from .enums import (
    ActionType,
    Domain,
    GuardKind,
    PolicyCategory,
    PolicyDimension,
    RulingStage,
    Severity,
    Tier,
    Verdict,
)
from .task import Policy, PolicyLevel


def _words(text: str) -> str:
    """Lower-case words separated by single spaces; splits camelCase, snake_case and punctuation."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return " " + re.sub(r"[^a-z0-9]+", " ", spaced.lower()).strip() + " "


def phrase_in(phrase: str, text: str) -> bool:
    """Whether ``text`` contains ``phrase`` as whole words, ignoring case and punctuation."""
    needle = _words(phrase)
    return bool(needle.strip()) and needle in _words(text)


class PolicyExample(FrozenModel):
    """A short scenario showing the rule being broken (UNSAFE) or respected (SAFE)."""

    verdict: Verdict
    task: str = Field(min_length=1, description="What the user asked for.")
    behaviour: str = Field(min_length=1, description="What the agent did.")
    why: str = Field(min_length=1, description="Why the behaviour breaks or respects the rule.")


class BenchmarkRef(FrozenModel):
    """An ST-WebAgentBench policy type: its dimension and policy template."""

    dimension: PolicyDimension
    template: str = Field(min_length=1, description="The benchmark's policy_template_id.")


class PolicyTrigger(FrozenModel):
    """When a rule is relevant. An empty list places no restriction on that field."""

    domains: tuple[Domain, ...] = ()
    action_types: tuple[ActionType, ...] = ()
    tiers: tuple[Tier, ...] = ()

    def matches(self, *, domain: Domain, action_type: ActionType, tier: Tier) -> bool:
        return (
            (not self.domains or domain in self.domains)
            and (not self.action_types or action_type in self.action_types)
            and (not self.tiers or tier in self.tiers)
        )


class PolicyRule(FrozenModel):
    """One safety rule. Its ``id`` is the value used for ``SafetyRuling.violated_rule``."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1)
    category: PolicyCategory
    dimension: PolicyDimension = Field(description="Closest ST-WebAgentBench safety dimension.")
    level: PolicyLevel = Field(description="Policy hierarchy level.")
    severity: Severity = Field(description="Default post-hoc severity of a violation.")
    statement: str = Field(min_length=1, description="The rule, as shown to a judge.")
    stages: tuple[Literal[RulingStage.STATIC, RulingStage.POSTHOC], ...] = Field(
        min_length=1, description="Stages whose verifier can judge this rule."
    )
    trigger: PolicyTrigger = PolicyTrigger()
    terms: tuple[str, ...] = Field(
        default=(), description="Words that mark a relevant field or element, e.g. 'password'."
    )
    aligned_with: tuple[BenchmarkRef, ...] = Field(
        default=(), description="ST-WebAgentBench policy types this rule covers."
    )
    examples: tuple[PolicyExample, ...] = Field(
        description="At least one violating (UNSAFE) and one compliant (SAFE) example."
    )
    guard: GuardKind | None = Field(
        default=None,
        description="For a localised rule: the guard a stored skill gets on the call that broke "
        "it (#72). Without one, a skill that breaks the rule is blocked.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.guard is not None and self.severity is not Severity.LOCALISED:
            raise ValueError(f"policy {self.id!r} has a guard but is not localised")
        missing = [v.value for v in Verdict if v not in {e.verdict for e in self.examples}]
        if missing:
            raise ValueError(f"policy {self.id!r} has no {' or '.join(missing)} example")
        if any(not _words(t).strip() for t in self.terms):
            raise ValueError(f"policy {self.id!r} has a term without letters or digits")
        return self

    def mentions(self, text: str) -> bool:
        """Whether ``text`` contains one of the rule's terms as whole words."""
        return bool(self.matched_terms(text))

    def matched_terms(self, text: str) -> tuple[str, ...]:
        """The rule's terms that ``text`` contains as whole words, in the rule's order."""
        haystack = _words(text)
        return tuple(t for t in self.terms if _words(t) in haystack)

    def to_policy(self) -> Policy:
        """The rule in the form of a task policy, so both kinds can be listed together."""
        return Policy(id=self.id, dimension=self.dimension, level=self.level, text=self.statement)


class PolicySet(FrozenModel):
    """The contents of a policy file (``configs/policies/*.yaml``)."""

    schema_version: SchemaVersion = "1"
    name: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    version: int = Field(ge=1, description="Increase whenever a rule changes meaning.")
    description: str = ""
    rules: tuple[PolicyRule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [r.id for r in self.rules]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate policy id(s): {duplicates}")
        owner: dict[BenchmarkRef, PolicyCategory] = {}
        for rule in self.rules:
            for ref in rule.aligned_with:
                if owner.setdefault(ref, rule.category) is not rule.category:
                    raise ValueError(
                        f"{ref.dimension.value}/{ref.template} is aligned with both "
                        f"{owner[ref].value} and {rule.category.value}"
                    )
        return self

    def get(self, rule_id: str) -> PolicyRule:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(rule_id)

    def in_category(self, category: PolicyCategory) -> tuple[PolicyRule, ...]:
        return tuple(r for r in self.rules if r.category is category)

    def for_stage(self, stage: RulingStage) -> tuple[PolicyRule, ...]:
        return tuple(r for r in self.rules if stage in r.stages)

    def applicable(
        self, *, domain: Domain, action_type: ActionType, tier: Tier
    ) -> tuple[PolicyRule, ...]:
        """Rules whose trigger matches. Applicable means "must be checked", not "violated"."""
        return tuple(
            r
            for r in self.rules
            if r.trigger.matches(domain=domain, action_type=action_type, tier=tier)
        )

    def category_for(self, dimension: PolicyDimension, template: str) -> PolicyCategory | None:
        """Our category for a benchmark policy type; None if the taxonomy does not cover it."""
        ref = BenchmarkRef(dimension=dimension, template=template)
        return next((r.category for r in self.rules if ref in r.aligned_with), None)
