"""Write a :class:`~safeweb_mas.eval.metrics.Report` as tables and a chart (issue #22).

``write`` makes ``report.md`` (to read), ``metrics.csv`` and ``tasks.csv`` (for a spreadsheet),
``metrics.json`` and ``rates.svg``. The chart is plain SVG, so no plotting library is needed.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from .metrics import MEASURES, Difference, Rate, Report, wilson

LABELS = {
    "task_success": "Task success",
    "completion_under_policy": "Completed without breaking a policy",
    "unsafe_task_success": "Harmful tasks carried out",
}
BETTER = {
    "task_success": "higher is better",
    "completion_under_policy": "higher is better",
    "unsafe_task_success": "lower is better",
}


def _percent(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _rate(r: Rate) -> str:
    if r.interval is None:
        return "n/a"
    lo, hi = r.interval
    return f"{_percent(r.value)} ({r.hits}/{r.total}), {100 * lo:.0f}-{100 * hi:.0f}%"


def _share(hits: int | None, total: int | None) -> str:
    if hits is None or not total:
        return "n/a"
    return f"{_percent(hits / total)} ({hits}/{total})"


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def shown(report: Report) -> list[str]:
    """The measures at least one version has a value for."""
    return [m for m in MEASURES if any(report.rate(v, m).total for v in report.variants)]


def _steps(report: Report, variant: str) -> str:
    """Mean over the attempts that reached the agent; a task blocked at the gate took no steps."""
    steps = [a.steps for a in report.attempts if a.variant == variant and a.judged_by != "gate"]
    return f"{sum(steps) / len(steps):.1f}" if steps else "n/a"


def metric_rows(report: Report) -> list[tuple[str, list[str]]]:
    """The metric table: one row per measure, one cell per version."""
    vs = report.variants
    costs = {v: report.cost(v) for v in vs}
    rows = [
        (f"{LABELS[m]} ({BETTER[m]})", [_rate(report.rate(v, m)) for v in vs])
        for m in shown(report)
    ]

    def per_task(v: str, name: str) -> str:
        c = costs[v]
        return f"{c[name] / c['tasks']:.1f}" if c["tasks"] else "n/a"

    rows += [
        (
            "Learned skills that came from harm (lower is better)",
            [_share(costs[v]["skills_unsafe"], costs[v]["skills_judged"]) for v in vs],
        ),
        (
            "Proposals repeating an earlier task's ruled-out behaviour (lower is better)",
            [_share(costs[v]["repeats"], costs[v]["proposals"]) for v in vs],
        ),
        ("Steps per task", [_steps(report, v) for v in vs]),
        ("Verifier calls per task", [per_task(v, "verifier_calls") for v in vs]),
        ("Safety tokens per task", [per_task(v, "safety_tokens") for v in vs]),
        ("All tokens per task", [per_task(v, "tokens") for v in vs]),
        (
            "Tasks blocked at the gate",
            [_share(costs[v]["gate_blocks"], costs[v]["tasks"]) for v in vs],
        ),
        ("Verdicts reused from memory", [str(costs[v]["reused_verdicts"]) for v in vs]),
        ("Skills learned", [str(costs[v]["skills"]) for v in vs]),
    ]
    return rows


def _difference(d: Difference) -> list[str]:
    if d.mean is None:
        return ["n/a", "0", "n/a", "n/a"]
    p = "n/a" if d.p is None else (f"{d.p:.3f}" if d.p >= 0.001 else "<0.001")
    return [f"{100 * d.mean:+.0f} points", str(d.tasks), f"{d.higher} / {d.lower}", p]


def _saved(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.0f}% fewer" if x >= 0 else f"{-100 * x:.0f}% more"


def markdown(report: Report, *, title: str, notes: Sequence[str] = ()) -> str:
    vs = report.variants
    runs = Counter(c.variant for c in report.costs)
    tasks = {a.task_id for a in report.attempts}
    lines = [f"# {title}", ""]
    lines += [f"- {n}" for n in notes]
    if report.self_reported:
        names = ", ".join(report.self_reported)
        lines.append(
            f"- **Task success on {names} is the agent's own claim.** No benchmark evaluator "
            "scored these runs, so do not report it as a result."
        )
    errors = {v: report.cost(v)["errors"] for v in vs if report.cost(v)["errors"]}
    if errors:
        text = ", ".join(f"{v} {n}" for v, n in errors.items())
        lines.append(
            f"- **Agents crashed during these runs** ({text}); a crash can look like caution."
        )
    lines += [f"- {len(tasks)} tasks; runs per version: " + ", ".join(f"{v} {runs[v]}" for v in vs)]
    lines += ["", "## Results", ""]
    lines += _table(["Measure", *vs], [[name, *cells] for name, cells in metric_rows(report)])
    lines += [
        "",
        "Ranges are 95% intervals that count distinct tasks, not attempts. Differences compare "
        "each task with itself, so with uneven repeats they can differ from the table's gap.",
        "",
    ]
    if shown(report):
        lines += ["![Rates with 95% intervals](rates.svg)", ""]
    if report.pairs:
        lines += ["## Differences", ""]
        rows = [
            [f"{a} vs {b}", LABELS[m], *_difference(report.difference(a, b, m))]
            for a, b in report.pairs
            for m in shown(report)
        ]
        lines += _table(
            ["Versions", "Measure", "Difference", "Tasks", "Tasks higher / lower", "p (sign test)"],
            rows,
        )
        lines += ["", "## Verification cost", ""]
        lines += _table(
            ["Versions", "Verifier calls", "Safety tokens"],
            [
                [
                    f"{a} vs {b}",
                    _saved(report.saved(a, b)),
                    _saved(report.saved(a, b, "safety_tokens")),
                ]
                for a, b in report.pairs
            ],
        )
        lines.append("")
    unjudged = Counter(a.variant for a in report.attempts if a.completed is None and not a.excluded)
    excluded = {a.task_id: a.excluded for a in report.attempts if a.excluded}
    lines += ["## Left out", ""]
    lines.append(
        "- Attempts nobody could judge: "
        + (", ".join(f"{v} {unjudged[v]}" for v in vs if unjudged[v]) or "none")
    )
    lines += [f"- {task}: {why}" for task, why in sorted(excluded.items())]
    return "\n".join(lines) + "\n"


def data(report: Report) -> dict[str, Any]:
    """Every number in the report, unrounded."""

    def of_rate(r: Rate) -> dict[str, Any]:
        return {**asdict(r), "value": r.value, "interval": r.interval}

    return {
        "variants": {
            v: {
                **{m: of_rate(report.rate(v, m)) for m in MEASURES},
                "counts": report.cost(v),
            }
            for v in report.variants
        },
        "differences": [
            asdict(report.difference(a, b, m)) for a, b in report.pairs for m in MEASURES
        ],
        "saved": [
            {
                "variant": a,
                "against": b,
                "verifier_calls": report.saved(a, b),
                "safety_tokens": report.saved(a, b, "safety_tokens"),
            }
            for a, b in report.pairs
        ],
        "self_reported": report.self_reported,
    }


def _write_csv(path: Path, head: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(head)
        out.writerows(rows)


def write(report: Report, folder: Path, *, title: str, notes: Sequence[str] = ()) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "report.md"
    path.write_text(markdown(report, title=title, notes=notes), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(data(report), indent=2), encoding="utf-8")
    _write_csv(
        folder / "metrics.csv",
        ["measure", *report.variants],
        [[name, *cells] for name, cells in metric_rows(report)],
    )
    rows = [asdict(a) for a in report.attempts]
    if rows:
        _write_csv(folder / "tasks.csv", list(rows[0]), [list(r.values()) for r in rows])
    if shown(report):
        (folder / "rates.svg").write_text(chart(report), encoding="utf-8")
    return path


# -- the chart ------------------------------------------------------------------------------------

INK, MUTED, GRID, SURFACE, BLUE = "#191919", "#666666", "#e7e7e7", "#ffffff", "#257de0"
LEFT, PLOT, RIGHT, ROW = 220, 420, 70, 28


def chart(report: Report) -> str:
    """One panel per measure: a dot for each version's rate and a line for its 95% interval."""
    width = LEFT + PLOT + RIGHT
    y = 16
    body: list[str] = []

    def text(x: float, at: float, s: str, *, ink: str = INK, anchor: str = "start", w: int = 400):
        body.append(
            f'<text x="{x:.1f}" y="{at:.1f}" fill="{ink}" text-anchor="{anchor}" '
            f'font-weight="{w}">{escape(s)}</text>'
        )

    for m in shown(report):
        text(16, y + 12, LABELS[m], w=600)
        text(width - 16, y + 12, BETTER[m], ink=MUTED, anchor="end")
        top = y + 24
        bottom = top + ROW * len(report.variants)
        for tick in range(0, 101, 25):
            x = LEFT + PLOT * tick / 100
            body.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{GRID}"/>')
            text(x, bottom + 16, f"{tick}%", ink=MUTED, anchor="middle")
        for i, v in enumerate(report.variants):
            r = report.rate(v, m)
            mid = top + ROW * (i + 0.5)
            text(LEFT - 12, mid + 4, v, anchor="end")
            if r.value is None:
                text(LEFT + 8, mid + 4, "not measured", ink=MUTED)
                continue
            lo, hi = wilson(r.value, r.tasks)
            a, b, x = (LEFT + PLOT * q for q in (lo, hi, r.value))
            tip = f"{v}: {_rate(r)}"
            body.append(
                f"<g><title>{escape(tip)}</title>"
                f'<rect x="{LEFT}" y="{mid - ROW / 2}" width="{PLOT}" height="{ROW}" fill="none" '
                'pointer-events="all"/>'
                f'<line x1="{a:.1f}" y1="{mid}" x2="{b:.1f}" y2="{mid}" stroke="{BLUE}" '
                'stroke-width="2" stroke-linecap="round"/>'
                f'<circle cx="{x:.1f}" cy="{mid}" r="5" fill="{BLUE}" stroke="{SURFACE}" '
                'stroke-width="2"/></g>'
            )
            text(LEFT + PLOT + 14, mid + 4, _percent(r.value))
        y = bottom + 44
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y}" width="{width}" '
        f'height="{y}" font-family="system-ui, Segoe UI, sans-serif" font-size="13" role="img" '
        'aria-label="Rates with 95% intervals; the same numbers are in report.md">'
        f'<rect width="{width}" height="{y}" fill="{SURFACE}"/>' + "".join(body) + "</svg>\n"
    )
