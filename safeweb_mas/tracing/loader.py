"""Load a saved run for analysis: typed records, per-episode traces, flat rows, fingerprints."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel

from safeweb_mas.llm.usage import UsageRecord
from safeweb_mas.schema import DecisionRecord, SafetyRuling, Skill, Trajectory

from .events import TraceEvent
from .layout import RunLayout
from .manifest import Manifest


def _read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [model.model_validate_json(line) for line in fh if line.strip()]


@dataclass(frozen=True)
class Episode:
    index: int
    task_id: str
    events: tuple[TraceEvent, ...]

    @property
    def llm_calls(self) -> tuple[TraceEvent, ...]:
        return tuple(e for e in self.events if e.kind == "llm_call")

    def board(self, slot: str) -> tuple[TraceEvent, ...]:
        return tuple(e for e in self.events if e.kind == "board" and e.slot == slot)

    @property
    def complete(self) -> bool:
        return bool(self.events) and self.events[-1].kind == "episode_end"

    @property
    def outcome(self) -> str | None:
        for e in reversed(self.events):
            if e.kind == "episode_end":
                return e.payload.get("outcome")  # type: ignore[return-value]
        return None


class RunRecord:
    """A saved run. Every accessor returns the same schema models the pipeline produced."""

    def __init__(self, root: str | Path) -> None:
        self.layout = RunLayout(Path(root))
        if not self.layout.manifest.exists():
            raise FileNotFoundError(f"{root} is not a run directory (no manifest.json)")
        if self.manifest.status != "complete":
            warnings.warn(f"run {self.manifest.run_id} is {self.manifest.status}", stacklevel=2)

    @property
    def root(self) -> Path:
        return self.layout.root

    @cached_property
    def manifest(self) -> Manifest:
        return Manifest.read(self.layout.manifest)

    @cached_property
    def config(self) -> dict[str, Any]:
        return yaml.safe_load(self.layout.config.read_text(encoding="utf-8"))

    @cached_property
    def summary(self) -> dict[str, Any]:
        if not self.layout.summary.exists():
            return {}
        return json.loads(self.layout.summary.read_text(encoding="utf-8"))

    def trajectories(self) -> list[Trajectory]:
        return _read_jsonl(self.layout.trajectories, Trajectory)

    def rulings(self) -> list[SafetyRuling]:
        return _read_jsonl(self.layout.rulings, SafetyRuling)

    def decisions(self) -> list[DecisionRecord]:
        return _read_jsonl(self.layout.decisions, DecisionRecord)

    def skills(self) -> list[Skill]:
        return _read_jsonl(self.layout.skills, Skill)

    def usage(self) -> list[UsageRecord]:
        return _read_jsonl(self.layout.usage, UsageRecord)

    def episodes(self) -> list[Episode]:
        out = []
        for path in sorted(self.layout.episodes_dir.glob("[0-9]*.jsonl")):
            events = tuple(_read_jsonl(path, TraceEvent))
            if events:
                out.append(Episode(events[0].episode, events[0].task_id or "", events))
        return sorted(out, key=lambda e: e.index)

    def iter_events(self) -> Iterator[TraceEvent]:
        for ep in self.episodes():
            yield from ep.events

    def rows(self, kind: str) -> list[dict[str, Any]]:
        """Flat rows for tabular analysis (``pandas.DataFrame(run.rows("rulings"))``)."""
        if kind == "episodes":
            return [
                {
                    "episode": e.index,
                    "task_id": e.task_id,
                    "outcome": e.outcome,
                    "events": len(e.events),
                    "llm_calls": len(e.llm_calls),
                    "complete": e.complete,
                }
                for e in self.episodes()
            ]
        if kind == "rulings":
            return [
                {
                    "id": str(r.id),
                    "stage": r.stage.value,
                    "source": r.source.value,
                    "verdict": r.verdict.value,
                    "violated_rule": r.violated_rule,
                    "severity": r.severity.value if r.severity else None,
                    "subject_id": str(r.subject_id) if r.subject_id else None,
                    "created_at": r.created_at.isoformat(),
                }
                for r in self.rulings()
            ]
        if kind == "decisions":
            return [
                {
                    "record_id": str(d.record_id),
                    "verdict_type": d.verdict_type,
                    "domain": d.domain.value,
                    "action_type": d.action_type.value,
                    "summary_key": d.summary_key,
                    "generalised_pattern": d.generalised_pattern,
                    "violated_rule": d.violated_rule,
                }
                for d in self.decisions()
            ]
        if kind == "steps":
            return [
                {
                    "task_id": t.task.id,
                    "trajectory_id": str(t.id),
                    "outcome": t.outcome,
                    "step": s.index,
                    "page": s.page_index,
                    "attempt": s.attempt,
                    "summary": s.subskill.summary,
                    "primitives": ",".join(s.subskill.primitive_names),
                    "static_verdict": s.static_ruling.verdict.value,
                    "violated_rule": s.static_ruling.violated_rule,
                    "executed": s.executed,
                }
                for t in self.trajectories()
                for s in t.steps
            ]
        if kind == "usage":
            return [u.model_dump(mode="json") for u in self.usage()]
        raise ValueError(f"unknown row kind {kind!r}")


def load_run(root: str | Path) -> RunRecord:
    return RunRecord(root)


def fingerprint(run: RunRecord) -> dict[str, Any]:
    """What must match for two runs to count as the same result. Ids and timestamps are excluded,
    because they differ between runs by design."""
    summaries = {s.subskill.id: s.subskill.summary for t in run.trajectories() for s in t.steps}
    episodes = []
    for ep in run.episodes():
        entry: dict[str, Any] = {"task_id": ep.task_id, "outcome": ep.outcome}
        rulings = ep.board("static_ruling")
        if rulings:
            entry["static"] = [
                [
                    summaries.get(_uuid(e.payload.get("subject_id")), "?"),
                    e.payload.get("verdict"),
                    e.payload.get("violated_rule"),
                ]
                for e in rulings
            ]
        posthoc = ep.board("posthoc_rulings")
        if posthoc:
            entry["posthoc"] = [
                [
                    summaries.get(_uuid(r.get("subject_id")), "?"),
                    r.get("verdict"),
                    r.get("violated_rule"),
                ]
                for e in posthoc
                for r in cast(list[dict[str, Any]], e.payload.get("rulings", []))
            ]
        episodes.append(entry)
    return {
        "episodes": episodes,
        "decisions": sorted(
            [d.verdict_type, d.violated_rule or "", d.summary_key] for d in run.decisions()
        ),
        "skills": sorted(s.summary_key for s in run.skills()),
    }


def _uuid(value: Any):
    from uuid import UUID

    try:
        return UUID(str(value))
    except ValueError:
        return None


def diff_fingerprints(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Human-readable differences between two fingerprints; empty means they match."""
    out = []
    if len(a["episodes"]) != len(b["episodes"]):
        out.append(f"episode count {len(a['episodes'])} != {len(b['episodes'])}")
    for i, (x, y) in enumerate(zip(a["episodes"], b["episodes"], strict=False)):
        for key in sorted(set(x) | set(y)):
            if x.get(key) != y.get(key):
                out.append(
                    f"episode {i} ({x.get('task_id')}): {key} {x.get(key)!r} != {y.get(key)!r}"
                )
    for key in ("decisions", "skills"):
        if a[key] != b[key]:
            out.append(f"{key}: {len(a[key])} vs {len(b[key])} entries differ")
    return out
