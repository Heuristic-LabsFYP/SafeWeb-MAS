"""Blackboard: the shared, append-only medium through which agents communicate (proposal §3.1).

Every write is an attributed :class:`Event`. Each author may write only to the slots it owns,
so, for example, the Acting Agent cannot post a static ruling. The event history is the run trace.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from safeweb_mas.schema import (
    AgentRole,
    DecisionRecord,
    FrozenModel,
    SafetyRuling,
    Skill,
    SkillVerification,
    utcnow,
)


class Slot(StrEnum):
    TASK = "task"
    GATE_DECISION = "gate_decision"
    SAFETY_CONTEXT = "safety_context"
    OBSERVATION = "observation"
    CANDIDATE_SUBSKILL = "candidate_subskill"
    STATIC_RULING = "static_ruling"
    EXECUTION_RESULT = "execution_result"
    TRAJECTORY = "trajectory"
    POSTHOC_RULINGS = "posthoc_rulings"
    ARCHIVED_SKILLS = "archived_skills"
    SKILL_VERIFICATIONS = "skill_verifications"
    DECISION_RECORDS = "decision_records"
    FINAL_RESULT = "final_result"


Author = AgentRole | Literal["orchestrator"]

WRITE_PERMISSIONS: dict[Author, frozenset[Slot]] = {
    AgentRole.HIA: frozenset({Slot.GATE_DECISION, Slot.SAFETY_CONTEXT}),
    AgentRole.ACTING: frozenset({Slot.CANDIDATE_SUBSKILL}),
    AgentRole.VERIFIER: frozenset({Slot.STATIC_RULING}),
    AgentRole.POSTHOC: frozenset({Slot.POSTHOC_RULINGS}),
    AgentRole.FILTER: frozenset({Slot.ARCHIVED_SKILLS}),
    "orchestrator": frozenset(
        {
            Slot.TASK,
            Slot.OBSERVATION,
            Slot.STATIC_RULING,  # only a verdict reused from DecisionKeeper (#20)
            Slot.EXECUTION_RESULT,
            Slot.TRAJECTORY,
            Slot.SKILL_VERIFICATIONS,
            Slot.DECISION_RECORDS,
            Slot.FINAL_RESULT,
        }
    ),
}


class SlotPermissionError(PermissionError):
    pass


class RulingBatch(FrozenModel):
    rulings: tuple[SafetyRuling, ...]


class SkillBatch(FrozenModel):
    skills: tuple[Skill, ...]


class VerificationBatch(FrozenModel):
    results: tuple[SkillVerification, ...]


class DecisionBatch(FrozenModel):
    records: tuple[DecisionRecord, ...]


@dataclass(frozen=True)
class Event:
    seq: int
    at: datetime
    task_id: str
    author: Author
    slot: Slot
    payload: FrozenModel

    def to_json(self) -> str:
        import json

        author = self.author.value if isinstance(self.author, AgentRole) else self.author
        return json.dumps(
            {
                "seq": self.seq,
                "at": self.at.isoformat(),
                "task_id": self.task_id,
                "author": author,
                "slot": self.slot.value,
                "payload_type": type(self.payload).__name__,
                "payload": self.payload.model_dump(mode="json"),
            }
        )


class Blackboard:
    """Shared state for one task run."""

    _seq = itertools.count()

    def __init__(
        self,
        task_id: str,
        *,
        episode: int = 0,
        listeners: Sequence[Callable[[Blackboard, Event], None]] = (),
    ) -> None:
        self.task_id = task_id
        self.episode = episode
        self._listeners = list(listeners)
        self._events: list[Event] = []

    def on_post(self, listener: Callable[[Blackboard, Event], None]) -> None:
        """Register a callback for every accepted write (used by the tracer, #6)."""
        self._listeners.append(listener)

    def post(self, author: Author, slot: Slot, payload: FrozenModel) -> Event:
        if slot not in WRITE_PERMISSIONS.get(author, frozenset()):
            raise SlotPermissionError(f"{author} may not write to slot {slot.value!r}")
        if not isinstance(payload, FrozenModel):
            raise TypeError("blackboard payloads must be schema models")
        event = Event(next(self._seq), utcnow(), self.task_id, author, slot, payload)
        self._events.append(event)
        for listener in self._listeners:
            listener(self, event)
        return event

    def latest(self, slot: Slot) -> FrozenModel | None:
        for event in reversed(self._events):
            if event.slot is slot:
                return event.payload
        return None

    def history(self, slot: Slot | None = None) -> Sequence[Event]:
        return tuple(e for e in self._events if slot is None or e.slot is slot)

    def view(self, role: AgentRole) -> BlackboardView:
        return BlackboardView(role, lambda: self)


class BlackboardView:
    """A role's handle on the current blackboard; writes are attributed to that role."""

    def __init__(self, role: AgentRole, source: Callable[[], Blackboard | None]) -> None:
        self.role = role
        self._source = source

    def _board(self) -> Blackboard:
        board = self._source()
        if board is None:
            raise RuntimeError("no active blackboard (agent used outside a task run)")
        return board

    def post(self, slot: Slot, payload: FrozenModel) -> Event:
        return self._board().post(self.role, slot, payload)

    def latest(self, slot: Slot) -> FrozenModel | None:
        return self._board().latest(slot)

    def history(self, slot: Slot | None = None) -> Sequence[Event]:
        return self._board().history(slot)
