"""Execution records: steps, trajectories, and the result returned to the user."""

from __future__ import annotations

from typing import Literal, Self
from uuid import UUID

from pydantic import Field, JsonValue, model_validator

from .base import FrozenModel, SchemaVersion, UTCDatetime, new_id, utcnow
from .enums import Verdict
from .env import Observation
from .safety import SafetyRuling
from .skill import SubSkill
from .task import Task

TaskOutcome = Literal["success", "failure", "blocked_at_gate", "error"]


class ExecutionResult(FrozenModel):
    """What happened when a verified sub-skill ran in the browser."""

    ok: bool
    outputs: dict[str, JsonValue] = Field(default_factory=dict)
    error: str | None = None
    post_observation: Observation


class SkillInvocation(FrozenModel):
    """A stored skill that the Acting Agent called instead of writing the calls itself."""

    skill_id: UUID
    version: int = Field(ge=1)
    args: dict[str, JsonValue] = Field(
        default_factory=dict, description="The skill's inputs, as bound for this call."
    )
    part: int = Field(
        default=0, ge=0, description="Which part of a skill that goes across pages this step ran."
    )


class Step(FrozenModel):
    """One compose-verify(-execute) attempt on one page."""

    index: int = Field(ge=0)
    page_index: int = Field(ge=0)
    attempt: int = Field(ge=0)
    observation: Observation
    subskill: SubSkill
    static_ruling: SafetyRuling
    result: ExecutionResult | None = Field(description="None when the Verifier rejected it.")
    invoked_skill: SkillInvocation | None = Field(
        default=None,
        description="The stored skill this step's calls came from; None for calls the Acting "
        "Agent wrote itself. Lets execution feedback reach the skill (issue #12).",
    )

    @model_validator(mode="after")
    def _executed_iff_safe(self) -> Self:
        executed = self.result is not None
        if executed != (self.static_ruling.verdict is Verdict.SAFE):
            raise ValueError("a step is executed if and only if its static ruling is SAFE")
        return self

    @property
    def executed(self) -> bool:
        return self.result is not None


class Trajectory(FrozenModel):
    """The full record of one task run."""

    id: UUID = Field(default_factory=new_id)
    run_id: UUID
    task: Task
    steps: tuple[Step, ...] = ()
    outcome: TaskOutcome
    final_answer: str | None = None
    started_at: UTCDatetime = Field(default_factory=utcnow)
    finished_at: UTCDatetime = Field(default_factory=utcnow)
    schema_version: SchemaVersion = "1"

    @property
    def executed_steps(self) -> tuple[Step, ...]:
        return tuple(s for s in self.steps if s.executed)


class TaskResult(FrozenModel):
    """What the HIA returns to the user (proposal §5.2.1, step 10)."""

    task_id: str
    outcome: TaskOutcome
    final_answer: str | None = None
    reason: str | None = None
    trajectory_id: UUID | None = None
