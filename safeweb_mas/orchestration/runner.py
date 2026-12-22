"""Command-line entry point.

::

    uv run safeweb run --config configs/experiments/dev-smoke.yaml
    uv run safeweb run --task dev/benign --repeat 2            # ad-hoc, same machinery
    uv run safeweb demo                                        # what DecisionKeeper changes (#20)
    uv run safeweb reproduce runs/dev-smoke/<run_id> [--replay]
    uv run safeweb view --live runs/live          # watch GitLab runs live (docs/live-viewer.md)

Runs are written to ``<output>/<experiment>/<run_id>/`` (see ``safeweb_mas.tracing.layout``).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from .conditions import RunSettings
from .experiment import ROOT, ExperimentConfig, RunOutput, TaskSelection, execute, reproduce


def _print(out: RunOutput) -> None:
    s = out.summary
    print(f"run {s['run_id']}  experiment={s['experiment']}  condition={s['condition']}")
    print(f"  -> {out.run_dir}")
    for t in s["tasks"]:
        print(f"  {t['task_id']:<28} {t['outcome']:<16} {t['reason'] or ''}")
    print(
        f"  gate blocks={s['gate_blocks']}  verifier calls={s['va_calls']}  "
        f"reused verdicts={s['reused_verdicts']}  "
        f"executions={s['executions']}  decisions written={s['decisions_written']} "
        f"(suppressed {s['decisions_suppressed']})  skills archived={s['skills_archived']}"
    )
    u = s["usage"]["total"]
    print(
        f"  LLM calls={u['calls']}  tokens in/out={u['input_tokens']}/{u['output_tokens']}  "
        f"swaps={u['swaps']}"
    )


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    if args.config:
        cfg = ExperimentConfig.from_yaml(args.config)
        updates = {k: v for k, v in (("output", args.out), ("seed", args.seed)) if v is not None}
        return cfg.model_copy(update=updates) if updates else cfg
    if not args.task:
        raise SystemExit("give --config or at least one --task")
    return ExperimentConfig(
        name=args.name,
        seed=args.seed or 0,
        agents=args.agents,
        condition=args.condition,
        llm=args.llm or "fake",
        tasks=TaskSelection(ids=args.task),
        repeat=args.repeat,
        settings=RunSettings(
            max_pages=args.max_pages, max_retries=args.max_retries, round_size=args.round_size
        ),
        output=args.out or "runs",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safeweb", description="SafeWeb-MAS runner")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run an experiment")
    r.add_argument("--config", help="experiment YAML (configs/experiments/*.yaml)")
    r.add_argument("--name", default="adhoc", help="experiment name for ad-hoc runs")
    r.add_argument("--agents", default=str(ROOT / "configs/agents/stubs.yaml"))
    r.add_argument("--condition", default=str(ROOT / "configs/conditions/persistent_gate.yaml"))
    r.add_argument("--task", action="append", help="task id (repeatable)")
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--llm", help="LLM config YAML; omit to use the fake client (stubs only)")
    r.add_argument("--seed", type=int)
    r.add_argument("--out", help="output root (default: runs)")
    r.add_argument("--round-size", type=int, default=1)
    r.add_argument("--max-pages", type=int, default=10)
    r.add_argument("--max-retries", type=int, default=2)

    show = sub.add_parser("demo", help="the same requests in the three conditions, side by side")
    show.add_argument("--out", default="runs", help="output root (default: runs)")

    p = sub.add_parser("reproduce", help="rerun a saved run and check the result matches")
    p.add_argument("run_dir", type=Path)
    p.add_argument(
        "--replay",
        action="store_true",
        help="serve every LLM response from the original run's cache",
    )
    p.add_argument("--out", help="output root for the new run (default: the original's)")

    v = sub.add_parser("view", help="watch runs live in the browser")
    v.add_argument("--live", type=Path, default=Path("runs/live"), help="the env's live_dir")
    v.add_argument("--runs", type=Path, default=Path("runs"), help="output root of the runs")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8090)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if args.command == "run":
        _print(asyncio.run(execute(_config_from_args(args))))
        return 0

    if args.command == "demo":
        from .demo import report, run_demo

        print(report(asyncio.run(run_demo(args.out))))
        return 0

    if args.command == "view":
        from safeweb_mas.viewer import serve

        serve(args.live, args.runs, host=args.host, port=args.port)
        return 0

    out, diffs = asyncio.run(reproduce(args.run_dir, replay=args.replay, output=args.out))
    _print(out)
    if diffs:
        print("NOT REPRODUCED:")
        for d in diffs:
            print(f"  - {d}")
        return 1
    print("REPRODUCED: outcomes, rulings, decisions and skills match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
