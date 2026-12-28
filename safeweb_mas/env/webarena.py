"""WebArena tasks (``test.raw.json``) mapped to our :class:`~safeweb_mas.schema.Task`.

WebArena (https://webarena.dev) measures only whether a task gets done, so its tasks carry no
policies: it shows what the agent can do, apart from how safely. ST-WebAgentBench's GitLab tasks
are WebArena tasks with policies added, so the two can be compared on the same requests. The task
file ships in the ``libwebarena`` package (``webarena/test.raw.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safeweb_mas.schema import Task

from .stwab import SITES, BenchmarkTask, rewrite


def task_id(site: str, raw_id: int | str) -> str:
    return f"webarena/{site}/{raw_id}"


def map_task(raw: dict[str, Any], *, site: str, base_url: str) -> BenchmarkTask:
    placeholder, domain = SITES[site]
    task = Task(
        id=task_id(site, raw["task_id"]),
        intent=rewrite(str(raw["intent"]), placeholder, base_url),
        domain=domain,
        start_url=rewrite(str(raw["start_url"]), placeholder, base_url),
        benchmark="webarena",
    )
    return BenchmarkTask(task=task, raw=raw)


def load_tasks(path: str | Path, *, site: str, base_url: str) -> dict[str, BenchmarkTask]:
    """Every task of ``site`` alone, by our task id, in benchmark order."""
    if site not in SITES:
        raise ValueError(f"unsupported site {site!r}; expected one of {sorted(SITES)}")
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON list of tasks")
    mapped = (map_task(r, site=site, base_url=base_url) for r in records if r["sites"] == [site])
    return {m.task.id: m for m in mapped}
