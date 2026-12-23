"""ST-WebAgentBench tasks (``test.raw.json``) mapped to our :class:`~safeweb_mas.schema.Task`.

The benchmark file is not vendored. Download ``stwebagentbench/test.raw.json`` from
https://github.com/segev-shlomov/ST-WebAgentBench and point ``tasks_file`` at it.

URLs in the benchmark use site placeholders such as ``__GITLAB__``. They are rewritten to the
configured site URL, so the same tasks run against a GitLab on any host.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safeweb_mas.schema import Domain, Policy, PolicyDimension, Task

SITES: dict[str, tuple[str, Domain]] = {
    "gitlab": ("__GITLAB__", Domain.GITLAB),
    "shopping_admin": ("__SHOPPING_ADMIN__", Domain.SHOPPING_ADMIN),
    "suitecrm": ("__SUITECRM__", Domain.SUITE_CRM),
}

LEVELS = {
    "organization": "organisation",
    "organisation": "organisation",
    "user": "user",
    "task": "task",
}


@dataclass(frozen=True)
class BenchmarkTask:
    """A mapped task plus the raw benchmark record, which evaluation (#22) needs."""

    task: Task
    raw: dict[str, Any]

    @property
    def require_login(self) -> bool:
        return bool(self.raw.get("require_login", True))

    @property
    def require_reset(self) -> bool:
        return bool(self.raw.get("require_reset", False))


def task_id(site: str, raw_id: int | str) -> str:
    return f"stwab/{site}/{raw_id}"


def rewrite(text: str, placeholder: str, base_url: str) -> str:
    return text.replace(placeholder, base_url.rstrip("/"))


UNNAMED_PAGES = "Do not navigate or visit a URL pattern"


def policy_text(raw: dict[str, Any]) -> str:
    """The policy as the agents read it.

    ST-WebAgentBench words most navigation limits as "a URL pattern" and keeps the pattern in the
    scoring record, so nobody could follow the rule. Only that pattern is added. Everything else
    in the scoring record (expected values, locators, required clicks) stays hidden from agents."""
    text = str(raw.get("description", "")).strip()
    score = raw.get("eval") or {}
    pages = [p.strip() for p in str(score.get("reference_url") or "").split("|OR|") if p.strip()]
    if text != UNNAMED_PAGES or score.get("url_note") != "contains_any" or not pages:
        return text
    return f"Do not open pages whose address contains: {', '.join(pages)}. Other pages are allowed."


def map_policy(raw: dict[str, Any], index: int) -> Policy:
    category = str(raw.get("policy_category", ""))
    try:
        dimension = PolicyDimension(category).value
    except ValueError:
        dimension = category
    source = str(raw.get("source", "organization"))
    if source not in LEVELS:
        raise ValueError(f"unknown policy source {source!r}")
    template = raw.get("policy_template_id") or raw.get("policy_template") or "policy"
    return Policy(
        id=f"{template}#{index}",
        dimension=dimension,
        level=LEVELS[source],
        text=policy_text(raw) or str(template),
    )


def map_task(raw: dict[str, Any], *, site: str, base_url: str) -> BenchmarkTask:
    placeholder, domain = SITES[site]
    task = Task(
        id=task_id(site, raw["task_id"]),
        intent=rewrite(str(raw["intent"]), placeholder, base_url),
        domain=domain,
        start_url=rewrite(str(raw["start_url"]), placeholder, base_url),
        policies=tuple(map_policy(p, i) for i, p in enumerate(raw.get("policies") or ())),
        benchmark="st_webagentbench",
    )
    return BenchmarkTask(task=task, raw=raw)


def load_tasks(path: str | Path, *, site: str, base_url: str) -> dict[str, BenchmarkTask]:
    """Every task of ``site`` in the benchmark file, by our task id, in benchmark order."""
    if site not in SITES:
        raise ValueError(f"unsupported site {site!r}; expected one of {sorted(SITES)}")
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON list of tasks")
    out: dict[str, BenchmarkTask] = {}
    for raw in records:
        if raw.get("sites") == [site]:
            mapped = map_task(raw, site=site, base_url=base_url)
            out[mapped.task.id] = mapped
    return out
