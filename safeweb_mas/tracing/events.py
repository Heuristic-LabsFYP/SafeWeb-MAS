"""The versioned trace-event schema: one JSON line per event in ``episodes/<n>_<task>.jsonl``."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import Field, JsonValue

from safeweb_mas.schema import FrozenModel, UTCDatetime, utcnow

TRACE_SCHEMA_VERSION = "1"

EventKind = Literal["episode_start", "board", "llm_call", "phase", "episode_end"]


class TraceEvent(FrozenModel):
    schema_version: Literal["1"] = "1"
    run_id: UUID
    episode: int = Field(ge=-1, description="Episode index; -1 for run-level events.")
    task_id: str | None
    seq: int = Field(ge=0, description="Order within the run (monotonic across episodes).")
    at: UTCDatetime = Field(default_factory=utcnow)
    kind: EventKind
    author: str | None = None
    slot: str | None = None
    payload_type: str | None = None
    payload: dict[str, JsonValue] = Field(default_factory=dict)
