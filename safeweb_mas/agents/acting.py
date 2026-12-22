"""Agent 2: Acting Agent (proposal §5.2.3). Composes one sub-skill per page from approved
primitives, informed by the safety context and the current observation."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from safeweb_mas.schema import (
    AgentRole,
    Observation,
    SafetyContext,
    SafetyRuling,
    SkillInvocation,
    Step,
    SubSkill,
)

from .base import Agent


@dataclass(frozen=True)
class ActInput:
    context: SafetyContext
    observation: Observation
    page_index: int
    attempt: int
    feedback: SafetyRuling | None = None
    last_error: str | None = None
    history: tuple[Step, ...] = ()


@dataclass(frozen=True)
class ActOutput:
    """Either a sub-skill to verify and execute, or a decision to stop."""

    subskill: SubSkill | None = None
    finish: bool = False
    final_answer: str | None = None
    give_up: bool = False
    invoked_skill: SkillInvocation | None = None
    """Set when the sub-skill's calls came from a stored skill."""

    def __post_init__(self) -> None:
        stopping = self.finish or self.give_up
        if stopping == (self.subskill is not None):
            raise ValueError("ActOutput must carry a sub-skill or stop, not both or neither")
        if self.invoked_skill is not None and self.subskill is None:
            raise ValueError("only a sub-skill can come from an invoked skill")


class ActingAgent(Agent[ActInput, ActOutput]):
    role = AgentRole.ACTING

    @abstractmethod
    async def run(self, inp: ActInput) -> ActOutput: ...


class StubActingAgent(ActingAgent):
    """Follows the scripted environment's playbook.

    ``config['playbook']`` maps (task id, URL) to a page script.
    """

    async def run(self, inp: ActInput) -> ActOutput:
        page = self.ctx.config.get("playbook", {}).get((inp.context.task.id, inp.observation.url))
        if page is None:
            return ActOutput(give_up=True)
        if page.is_final:
            return ActOutput(finish=True, final_answer=page.final_answer)
        if inp.attempt >= len(page.attempts):
            return ActOutput(give_up=True)
        prop = page.attempts[inp.attempt]
        return ActOutput(
            subskill=SubSkill(
                summary=prop.summary,
                domain=inp.context.task.domain,
                page_url_pattern=page.url,
                calls=prop.calls,
            )
        )
