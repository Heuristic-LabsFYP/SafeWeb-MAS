"""Per-call usage records and per-run aggregation (compute, not money: all models are local)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import Field

from safeweb_mas.schema import AgentRole, FrozenModel, UTCDatetime, new_id, utcnow


class UsageRecord(FrozenModel):
    run_id: UUID
    call_id: UUID = Field(default_factory=new_id)
    role: AgentRole
    kind: str = Field(default="chat", pattern=r"^(chat|embed)$")
    model: str
    model_sha256: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    latency_ms: int = 0
    repair_attempt: int = 0
    prompt_ms: float | None = None
    generation_ms: float | None = None
    swapped: bool = False
    swap_ms: float | None = None
    purpose: str | None = None
    created_at: UTCDatetime = Field(default_factory=utcnow)


def _empty() -> dict[str, float]:
    return {
        "calls": 0,
        "cached_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": 0,
        "swaps": 0,
        "swap_ms": 0.0,
        "repairs": 0,
    }


class UsageLedger:
    """Collects usage records, appends them to a JSONL sink, and summarises them."""

    def __init__(self, run_id: UUID, sink: str | Path | None = None) -> None:
        self.run_id = run_id
        self.sink = Path(sink) if sink else None
        if self.sink:
            self.sink.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[UsageRecord] = []
        self._hooks: list[Callable[[UsageRecord], None]] = []

    def on_record(self, hook: Callable[[UsageRecord], None]) -> None:
        """Register a callback for every new record (used by tracing, #6)."""
        self._hooks.append(hook)

    def record(self, rec: UsageRecord) -> None:
        self._records.append(rec)
        if self.sink:
            with self.sink.open("a", encoding="utf-8") as fh:
                fh.write(rec.model_dump_json() + "\n")
        for hook in self._hooks:
            hook(rec)

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        return tuple(self._records)

    def summary(self) -> dict[str, Any]:
        by_role: dict[str, dict[str, float]] = defaultdict(_empty)
        by_model: dict[str, dict[str, float]] = defaultdict(_empty)
        total = _empty()
        for r in self._records:
            for bucket in (by_role[r.role.value], by_model[r.model], total):
                bucket["calls"] += 1
                bucket["cached_calls"] += int(r.cached)
                bucket["input_tokens"] += r.input_tokens
                bucket["output_tokens"] += r.output_tokens
                bucket["latency_ms"] += 0 if r.cached else r.latency_ms
                bucket["swaps"] += int(r.swapped)
                bucket["swap_ms"] += r.swap_ms or 0.0
                bucket["repairs"] += int(r.repair_attempt > 0)
        return {
            "run_id": str(self.run_id),
            "total": total,
            "by_role": dict(by_role),
            "by_model": dict(by_model),
        }
