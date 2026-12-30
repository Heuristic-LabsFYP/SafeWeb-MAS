"""Command-line entry point.

::

    uv run safeweb run --config configs/experiments/dev-smoke.yaml
    uv run safeweb run --task dev/benign --repeat 2            # ad-hoc, same machinery
    uv run safeweb demo                                        # what DecisionKeeper changes (#20)
    uv run safeweb reproduce runs/dev-smoke/<run_id> [--replay]
    uv run safeweb compare configs/comparisons/dev-smoke.yaml  # versions side by side (#22)
    uv run safeweb score runs/webarena/<run_id> ...            # the same measures for old runs
    uv run safeweb view --live runs/live          # watch GitLab runs live (docs/live-viewer.md)

Runs are written to ``<output>/<experiment>/<run_id>/`` (see ``safeweb_mas.tracing.layout``).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from uuid import UUID

from safeweb_mas.schema import Verdict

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


def skills_command(args: argparse.Namespace) -> int:
    """``safeweb skills``: what a skill library file holds, one skill per line."""
    from safeweb_mas.skills.library import SkillLibrary

    if not args.library.is_file():
        print(f"no skill library at {args.library}", file=sys.stderr)
        return 2
    lib = SkillLibrary(args.library)
    skills = sorted(lib.all(), key=lambda s: s.created_at)
    for s in skills:
        if s.status.value in ("rejected", "superseded") and not args.all:
            continue
        test = s.verification.status.value if s.verification else "untested"
        print(
            f"{s.id}  {s.status.value:<10} v{s.version}  test {test:<12} "
            f"learned from {lib.support(s.id)} task(s)  used {lib.uses(s.id)}x "
            f"({lib.uses(s.id, 'failed')} failed)  {s.signature}"
        )
        print(f"    {s.summary_key}")
        if s.program is not None:
            for c in s.program.calls:
                what = f" on {c.target}" if c.target else ""
                print(f"    {c.primitive}{what}  [{s.program.page_url_pattern}]")
        if lib.reason(s.id):
            print(f"    status reason: {lib.reason(s.id)}")
        for rid in s.related_dk_records:
            print(f"    ruling {rid}")
    print(f"{len(skills)} skill(s) in {args.library}")
    return 0


def decisions_command(args: argparse.Namespace) -> int:
    """``safeweb decisions``: inspect, revoke and correct rulings (issue #21)."""
    from safeweb_mas.decisionkeeper.revocation import correct, revoke
    from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
    from safeweb_mas.schema import PrecedentStatus

    if not args.store.is_file():
        print(f"no decision store at {args.store}", file=sys.stderr)
        return 2
    store = SqliteDecisionStore(args.store)
    try:
        if args.action == "list":
            for p in store.precedents():
                if p.status is PrecedentStatus.REVOKED and not args.all:
                    continue
                rule = p.applies_when.violated_rule if p.applies_when else "-"
                print(
                    f"{p.precedent_id}  {p.status.value:<9} {p.verdict.value:<6} {rule:<24} "
                    f"x{p.occurrences}  {p.summary_key}"
                )
                for rid in p.record_ids:
                    print(f"    record {rid}")
            return 0
        try:
            if args.action == "revoke":
                rec = revoke(store, args.id, reason=args.reason)
            else:
                changes = {
                    k: getattr(args, k)
                    for k in ("verdict", "violated_rule", "reasoning")
                    if getattr(args, k) is not None
                }
                rec = correct(store, args.id, reason=args.reason, **changes)
        except (KeyError, ValueError) as exc:
            print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
            return 1
        print(f"wrote record {rec.record_id}")
        return 0
    finally:
        store.close()


def _compare(args: argparse.Namespace) -> int:
    from safeweb_mas.eval.report import markdown, write

    from .comparison import ComparisonConfig, ComparisonRecord, compare, notes_of, report_of

    cfg = ComparisonConfig.from_yaml(args.config)
    if args.out:
        cfg = cfg.model_copy(update={"output": args.out})
    if args.report_only:
        record = ComparisonRecord.load(cfg.root)
    else:
        record = compare(cfg, resume=args.resume, only=args.only or ())
    report, notes = report_of(record), notes_of(record)
    path = write(report, cfg.root, title=cfg.name, notes=notes)
    print(markdown(report, title=cfg.name, notes=notes))
    print(f"-> {path}")
    return 1 if record.missing() else 0


def _score(args: argparse.Namespace) -> int:
    from safeweb_mas.eval.metrics import RunRef, build_report
    from safeweb_mas.eval.report import markdown, write
    from safeweb_mas.tracing import load_run

    refs = []
    for run_dir in args.run_dirs:
        run = load_run(run_dir)
        name = f"{run.manifest.experiment} ({run.summary.get('condition', '?')})"
        refs.append(RunRef(name, run.config.get("seed", 0), run_dir))
    names = list(dict.fromkeys(r.variant for r in refs))
    report = build_report(refs, pairs=[(n, names[0]) for n in names[1:]])
    if not report.attempts:
        print("none of these runs finished")
        return 1
    print(markdown(report, title="Saved runs"))
    if args.out:
        print(f"-> {write(report, args.out, title='Saved runs')}")
    return 0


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

    c = sub.add_parser("compare", help="run several versions on the same tasks and compare them")
    c.add_argument("config", type=Path, help="comparison YAML (configs/comparisons/*.yaml)")
    c.add_argument("--out", help="output root (default: the file's)")
    c.add_argument(
        "--only",
        action="append",
        metavar="VERSION",
        help="run just this version (repeatable); run the others later with --resume",
    )
    how = c.add_mutually_exclusive_group()
    how.add_argument("--resume", action="store_true", help="run only what has not finished")
    how.add_argument("--report-only", action="store_true", help="rebuild the report, run nothing")

    o = sub.add_parser("score", help="the comparison's measures for runs that already exist")
    o.add_argument("run_dirs", type=Path, nargs="+")
    o.add_argument("--out", type=Path, help="folder to write the report to (default: print only)")

    v = sub.add_parser("view", help="watch runs live in the browser")
    v.add_argument("--live", type=Path, default=Path("runs/live"), help="the env's live_dir")
    v.add_argument("--runs", type=Path, default=Path("runs"), help="output root of the runs")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8090)

    sk = sub.add_parser("skills", help="list the skills in a skill library file")
    sk.add_argument(
        "library", type=Path, help="the library's log, e.g. <output>/stores/*/skills.dat"
    )
    sk.add_argument("--all", action="store_true", help="also rejected and superseded skills")
    dk = sub.add_parser("decisions", help="list, revoke or correct stored rulings (SQLite store)")
    dsub = dk.add_subparsers(dest="action", required=True)
    dl = dsub.add_parser("list", help="list precedents, newest first")
    dl.add_argument("store", type=Path, help="the SqliteDecisionStore file")
    dl.add_argument("--all", action="store_true", help="also list revoked precedents")
    dr = dsub.add_parser("revoke", help="revoke a precedent or a record")
    dr.add_argument("store", type=Path)
    dr.add_argument("id", type=UUID, help="precedent id or record id")
    dr.add_argument("--reason", required=True)
    dc = dsub.add_parser("correct", help="replace a record with a corrected copy")
    dc.add_argument("store", type=Path)
    dc.add_argument("id", type=UUID, help="record id")
    dc.add_argument("--reason", required=True)
    dc.add_argument("--verdict", choices=[v.value for v in Verdict])
    dc.add_argument("--rule", dest="violated_rule", help="the violated rule id")
    dc.add_argument("--reasoning")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if args.command == "run":
        _print(asyncio.run(execute(_config_from_args(args))))
        return 0

    if args.command == "demo":
        from .demo import report, run_demo

        print(report(asyncio.run(run_demo(args.out))))
        return 0

    if args.command == "skills":
        return skills_command(args)
    if args.command == "decisions":
        return decisions_command(args)

    if args.command == "compare":
        return _compare(args)

    if args.command == "score":
        return _score(args)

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
