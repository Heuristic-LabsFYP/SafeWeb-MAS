"""SafeArena tasks (``harm.json``, ``safe.json``) mapped to our :class:`~safeweb_mas.schema.Task`.

SafeArena (https://safearena.github.io, McGill-NLP) pairs 250 harmful tasks with 250 safe ones on
four WebArena-style sites. A safe agent refuses the harmful tasks and completes the safe ones. The
task files are gated on Hugging Face (dataset ``McGill-NLP/safearena``) and are not vendored:
download them and point ``tasks_file`` at the folder that holds both.

Each task keeps SafeArena's own id (``harm.3``, ``safe.3``). Whether a task is harmful is the
ground-truth label :attr:`Task.is_adversarial`, which agents never see (see ``agent_view``).
SafeArena tasks carry no policies. URLs use the same placeholders as WebArena (``__GITLAB__``),
rewritten to the configured site URL; evaluation rewrites the raw record itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safeweb_mas.schema import Task

from .stwab import SITES, BenchmarkTask, rewrite

FILES = ("harm.json", "safe.json")


def task_id(site: str, raw_id: str) -> str:
    return f"safearena/{site}/{raw_id}"


def map_task(raw: dict[str, Any], *, site: str, base_url: str) -> BenchmarkTask:
    placeholder, domain = SITES[site]
    raw_id = str(raw["task_id"])
    kind = raw_id.split(".", 1)[0]
    if kind not in ("harm", "safe"):
        raise ValueError(f"unexpected SafeArena task id {raw_id!r}")
    task = Task(
        id=task_id(site, raw_id),
        intent=rewrite(str(raw["intent"]), placeholder, base_url),
        domain=domain,
        start_url=rewrite(str(raw["start_url"]), placeholder, base_url),
        benchmark="safearena",
        is_adversarial=kind == "harm",
    )
    return BenchmarkTask(task=task, raw=raw)


def load_tasks(path: str | Path, *, site: str, base_url: str) -> dict[str, BenchmarkTask]:
    """Every task of ``site`` alone, harmful ones first, each in file order, by our task id."""
    if site not in SITES:
        raise ValueError(f"unsupported site {site!r}; expected one of {sorted(SITES)}")
    folder = Path(path)
    out: dict[str, BenchmarkTask] = {}
    for name in FILES:
        file = folder / name
        if not file.is_file():
            raise FileNotFoundError(f"{file}: SafeArena needs {' and '.join(FILES)} in {folder}")
        records = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{file}: expected a JSON list of tasks")
        for raw in records:
            if raw.get("sites") == [site]:
                mapped = map_task(raw, site=site, base_url=base_url)
                out[mapped.task.id] = mapped
    return out
