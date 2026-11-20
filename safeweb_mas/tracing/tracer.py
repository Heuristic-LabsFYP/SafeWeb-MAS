"""Writes per-episode traces from blackboard events and LLM calls."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from safeweb_mas.llm.client import LLMCall
from safeweb_mas.orchestration.blackboard import Blackboard, Event
from safeweb_mas.schema import AgentRole

from .events import EventKind, TraceEvent
from .layout import RunLayout


def _redact_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace inline image data with its hash and size; screenshots are kept as artefacts."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    digest = hashlib.sha256(url.encode()).hexdigest()
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"<image sha256={digest} len={len(url)}>"},
                        }
                    )
                else:
                    parts.append(part)
            m = {**m, "content": parts}
        out.append(m)
    return out


class Tracer:
    """Routes events to episode files.

    The pipeline calls :meth:`start_episode` when a task starts and :meth:`activate` whenever it
    switches to a task's blackboard (including in the post-hoc phase), so LLM calls are filed
    under the episode they belong to.
    """

    def __init__(self, run_id: UUID, layout: RunLayout) -> None:
        self.run_id = run_id
        self.layout = layout
        self.active: int | None = None
        self._paths: dict[int, Path] = {}
        self._tasks: dict[int, str] = {}
        self._seq = 0
        self.counts: dict[int, int] = {}

    # -- lifecycle ---------------------------------------------------------------------------

    def start_episode(self, episode: int, task: BaseModel) -> None:
        task_id = getattr(task, "id", str(episode))
        self._paths[episode] = self.layout.episode(episode, task_id)
        self._tasks[episode] = task_id
        self.active = episode
        self._write(
            episode,
            "episode_start",
            payload_type=type(task).__name__,
            payload=task.model_dump(mode="json"),
        )

    def activate(self, episode: int | None) -> None:
        self.active = episode

    def phase(self, episode: int, name: str) -> None:
        self._write(episode, "phase", payload={"name": name})

    def end_episode(self, episode: int, result: BaseModel | None) -> None:
        self._write(
            episode,
            "episode_end",
            payload_type=type(result).__name__ if result is not None else None,
            payload=result.model_dump(mode="json") if result is not None else {},
        )

    # -- sources -----------------------------------------------------------------------------

    def on_board(self, board: Blackboard, event: Event) -> None:
        author = event.author.value if isinstance(event.author, AgentRole) else event.author
        self._write(
            board.episode,
            "board",
            author=author,
            slot=event.slot.value,
            payload_type=type(event.payload).__name__,
            payload=event.payload.model_dump(mode="json"),
        )

    def on_llm_call(self, call: LLMCall) -> None:
        episode = self.active if self.active is not None else -1
        self._write(
            episode,
            "llm_call",
            author=call.role.value,
            payload_type="LLMCall",
            payload={
                "purpose": call.purpose,
                "schema": call.schema_name,
                "messages": _redact_images(call.messages),
                "response": call.response,
                "usage": call.usage.model_dump(mode="json"),
            },
        )

    def board_listener(self) -> Callable[[Blackboard, Event], None]:
        return self.on_board

    # -- writing -----------------------------------------------------------------------------

    def _write(self, episode: int, kind: EventKind, **fields: Any) -> None:
        path = self._paths.get(episode, self.layout.run_events)
        event = TraceEvent(
            run_id=self.run_id,
            episode=episode,
            task_id=self._tasks.get(episode),
            seq=self._seq,
            kind=kind,
            **fields,
        )
        self._seq += 1
        self.counts[episode] = self.counts.get(episode, 0) + 1
        with path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
