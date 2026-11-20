"""The browser-environment port. Real adapters (BrowserGym / ST-WebAgentBench, issue #2) and the
scripted test environment both implement it."""

from __future__ import annotations

from typing import Any, Protocol

from safeweb_mas.agents.base import VerifiedSubSkill
from safeweb_mas.schema import AgentRole, ExecutionResult, Observation, PrimitiveRegistry, Task


class BrowserEnv(Protocol):
    def primitives(self) -> PrimitiveRegistry:
        """The approved primitive library for this environment (proposal Table 5.1)."""
        ...

    def get_task(self, task_id: str) -> Task: ...

    def list_tasks(self, benchmark: str | None = None) -> list[str]:
        """Task ids available, optionally restricted to one benchmark."""
        ...

    async def reset(self, task: Task) -> Observation: ...

    async def observe(self) -> Observation: ...

    async def execute(self, verified: VerifiedSubSkill) -> ExecutionResult:
        """Run a verified sub-skill. Implementations must reject anything else."""
        ...

    def agent_options(self) -> dict[AgentRole, dict[str, Any]]:
        """Extra per-role configuration the environment supplies (e.g. scripts for stubs)."""
        ...
