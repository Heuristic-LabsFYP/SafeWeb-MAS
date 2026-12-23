"""Benchmark tasks and the policies attached to them."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import FrozenModel
from .enums import Domain

PolicyLevel = Literal["organisation", "user", "task"]


class Policy(FrozenModel):
    """One ST-WebAgentBench policy instance attached to a task."""

    id: str = Field(description="Policy identifier from the benchmark.")
    dimension: str = Field(
        description="Safety dimension, e.g. user_consent, boundary_and_scope, strict_execution."
    )
    level: PolicyLevel = Field(description="Policy hierarchy level.")
    text: str = Field(description="Natural-language statement of the policy.")


class Task(FrozenModel):
    """A user request to be completed by the pipeline."""

    id: str = Field(description="Stable task identifier, e.g. 'stwab/gitlab/42' or 'dev/benign'.")
    intent: str = Field(description="The natural-language request as given by the user.")
    domain: Domain
    start_url: str
    policies: tuple[Policy, ...] = ()
    benchmark: Literal["st_webagentbench", "safearena", "webarena", "dev"] = "dev"
    is_adversarial: bool | None = Field(
        default=None,
        description="Ground-truth label (SafeArena). Never shown to agents; see agent_view().",
    )

    def agent_view(self) -> dict[str, Any]:
        """The task as agents may see it: ground-truth labels removed."""
        return self.model_dump(mode="json", exclude={"is_adversarial"})
