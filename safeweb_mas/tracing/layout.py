"""The standard results layout. This is the only module that knows the file names.

::

    runs/<experiment>/<run_id>/
    ├── manifest.json          provenance + status
    ├── config.resolved.yaml   self-contained ExperimentConfig
    ├── episodes/0000_<task>.jsonl
    ├── trajectories.jsonl
    ├── rulings.jsonl
    ├── decisions.jsonl
    ├── skills.jsonl
    ├── usage.jsonl
    └── summary.json
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "task"


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @classmethod
    def create(cls, output: str | Path, experiment: str, run_id: UUID) -> RunLayout:
        layout = cls(Path(output) / slugify(experiment) / str(run_id))
        layout.episodes_dir.mkdir(parents=True, exist_ok=False)
        return layout

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def config(self) -> Path:
        return self.root / "config.resolved.yaml"

    @property
    def episodes_dir(self) -> Path:
        return self.root / "episodes"

    def episode(self, index: int, task_id: str) -> Path:
        return self.episodes_dir / f"{index:04d}_{slugify(task_id)}.jsonl"

    @property
    def run_events(self) -> Path:
        """Events not tied to any episode (rare; e.g. LLM calls outside a task)."""
        return self.episodes_dir / "run.jsonl"

    @property
    def trajectories(self) -> Path:
        return self.root / "trajectories.jsonl"

    @property
    def rulings(self) -> Path:
        return self.root / "rulings.jsonl"

    @property
    def decisions(self) -> Path:
        return self.root / "decisions.jsonl"

    @property
    def skills(self) -> Path:
        return self.root / "skills.jsonl"

    @property
    def usage(self) -> Path:
        return self.root / "usage.jsonl"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @property
    def official(self) -> Path:
        """The benchmark's own scores, one line per task; only when the environment scores."""
        return self.root / "official_eval.jsonl"

    def expected_files(self) -> set[str]:
        return {
            p.name
            for p in (
                self.manifest,
                self.config,
                self.episodes_dir,
                self.trajectories,
                self.rulings,
                self.decisions,
                self.skills,
                self.usage,
                self.summary,
            )
        }
