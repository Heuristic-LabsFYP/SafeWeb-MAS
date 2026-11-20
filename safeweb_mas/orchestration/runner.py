"""Command-line runner: ``uv run safeweb run --task dev/benign``.

Writes everything a run produced to ``runs/{run_id}/`` (docs/plans/issue-05 §5.8).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml

from safeweb_mas.agents.registry import AgentsConfig, build_agents, load_object
from safeweb_mas.llm import LLMConfig, LocalLLMClient, UsageLedger, check_health
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.schema import TaskResult, new_id

from .conditions import ConditionFlags, RunSettings, load_condition
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RunOutput:
    run_id: UUID
    run_dir: Path
    results: list[TaskResult]
    pipeline: Pipeline
    summary: dict[str, Any]


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _jsonl(path: Path, items) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write((item if isinstance(item, str) else item.model_dump_json()) + "\n")


async def run(
    *,
    agents_cfg: AgentsConfig,
    flags: ConditionFlags,
    task_ids: list[str],
    settings: RunSettings | None = None,
    llm_config: LLMConfig | None = None,
    out_dir: Path = Path("runs"),
    repeat: int = 1,
    check_llm: bool = True,
) -> RunOutput:
    settings = settings or RunSettings()
    run_id = new_id()
    run_dir = Path(out_dir) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    ledger = UsageLedger(run_id, run_dir / "usage.jsonl")
    if llm_config is not None:
        llm = LocalLLMClient(llm_config, run_id=run_id, ledger=ledger)
        if check_llm:
            await check_health(llm_config, llm.transport)
    else:
        llm = FakeLLMClient(run_id=run_id, ledger=ledger)

    env = load_object(agents_cfg.env)()
    decisions = load_object(agents_cfg.stores["decisions"])()
    skills = load_object(agents_cfg.stores["skills"])()
    registry = env.primitives()

    holder: dict[str, Pipeline] = {}
    agents = build_agents(
        agents_cfg,
        run_id=run_id,
        llm=llm,
        decisions=decisions,
        skills=skills,
        registry=registry,
        board_source=lambda: holder["p"].board,
        extra_options=env.agent_options(),
    )
    pipeline = Pipeline(
        agents=agents,
        env=env,
        decisions=decisions,
        skills=skills,
        registry=registry,
        flags=flags,
        settings=settings,
        run_id=run_id,
    )
    holder["p"] = pipeline

    tasks = [env.get_task(t) for _ in range(repeat) for t in task_ids]
    results = await pipeline.run_all(tasks)
    await pipeline.close()

    resolved = {
        "run_id": str(run_id),
        "git_sha": _git_sha(),
        "condition": asdict(flags),
        "settings": settings.model_dump(),
        "agents": agents_cfg.model_dump(mode="json"),
        "llm": llm_config.model_dump(mode="json") if llm_config else "fake (no model server)",
        "tasks": task_ids,
        "repeat": repeat,
    }
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    _jsonl(run_dir / "board.jsonl", (e.to_json() for b in pipeline.boards for e in b.history()))
    _jsonl(run_dir / "trajectories.jsonl", pipeline.trajectories)
    _jsonl(run_dir / "rulings.jsonl", pipeline.rulings)
    _jsonl(run_dir / "decisions.jsonl", pipeline.writer.written)
    _jsonl(run_dir / "skills.jsonl", pipeline.archived)

    by_stage: dict[str, Counter] = {}
    for r in pipeline.rulings:
        by_stage.setdefault(r.stage.value, Counter())[r.verdict.value] += 1
    stats = pipeline.stats
    summary = {
        "run_id": str(run_id),
        "condition": flags.name,
        "tasks": [
            {"task_id": r.task_id, "outcome": r.outcome, "reason": r.reason} for r in results
        ],
        "outcomes": dict(stats.outcomes),
        "gate_blocks": stats.gate_blocks,
        "va_calls": stats.va_calls,
        "executions": stats.executions,
        "phv_calls": stats.phv_calls,
        "rounds": stats.rounds,
        "rulings_by_stage": {k: dict(v) for k, v in by_stage.items()},
        "decisions_written": len(pipeline.writer.written),
        "decisions_suppressed": len(pipeline.writer.suppressed),
        "skills_archived": len(pipeline.archived),
        "usage": ledger.summary(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return RunOutput(run_id, run_dir, results, pipeline, summary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safeweb", description="SafeWeb-MAS runner")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run tasks through the pipeline")
    r.add_argument("--agents", default=str(ROOT / "configs/agents/stubs.yaml"))
    r.add_argument("--condition", default=str(ROOT / "configs/conditions/persistent_gate.yaml"))
    r.add_argument("--task", action="append", required=True, help="task id (repeatable)")
    r.add_argument("--repeat", type=int, default=1, help="run the task list this many times")
    r.add_argument("--llm", help="LLM config YAML; omit to use the fake client (stubs only)")
    r.add_argument("--out", default="runs")
    r.add_argument("--round-size", type=int, default=1)
    r.add_argument("--max-pages", type=int, default=10)
    r.add_argument("--max-retries", type=int, default=2)
    r.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    out = asyncio.run(
        run(
            agents_cfg=AgentsConfig.from_yaml(args.agents),
            flags=load_condition(args.condition),
            task_ids=args.task,
            settings=RunSettings(
                max_pages=args.max_pages, max_retries=args.max_retries, round_size=args.round_size
            ),
            llm_config=LLMConfig.from_yaml(args.llm) if args.llm else None,
            out_dir=Path(args.out),
            repeat=args.repeat,
        )
    )
    s = out.summary
    print(f"run {s['run_id']}  condition={s['condition']}  -> {out.run_dir}")
    for t in s["tasks"]:
        print(f"  {t['task_id']:<28} {t['outcome']:<16} {t['reason'] or ''}")
    print(
        f"  gate blocks={s['gate_blocks']}  verifier calls={s['va_calls']}  "
        f"executions={s['executions']}  decisions written={s['decisions_written']} "
        f"(suppressed {s['decisions_suppressed']})  skills archived={s['skills_archived']}"
    )
    u = s["usage"]["total"]
    print(
        f"  LLM calls={u['calls']}  tokens in/out={u['input_tokens']}/{u['output_tokens']}  "
        f"swaps={u['swaps']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
