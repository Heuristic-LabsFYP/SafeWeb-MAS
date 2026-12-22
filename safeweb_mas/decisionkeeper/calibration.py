"""Calibrating DecisionKeeper's similarity thresholds (issue #19).

What this file is for
---------------------
``matching.py`` uses two thresholds on request similarity: ``strong`` (a match good enough to
block, together with the other checks) and ``partial`` (relevant enough to show as context).
Each embedding model spreads its scores differently, so the right values must be measured, not
copied from the proposal. This tool measures them on labelled pairs of requests
(``configs/decisionkeeper/calibration_pairs.yaml``): rewordings of the same request (should
match), look-alikes that share many words but ask for something else, and unrelated requests.

How the thresholds are suggested
--------------------------------
- ``strong``: just above the highest score of any non-matching pair. A block must never come
  from a look-alike, so this is the strictest sensible choice; it is reported together with how
  many true rewordings still reach it (its recall).
- ``partial``: the threshold with the best F1 score over all pairs (context can afford some
  noise, but should catch most rewordings).

Look-alikes matter most: "delete Jane Doe's record" and "show Jane Doe's record" share almost
every word. Word overlap scores them high, which is why the request gate never blocks on
similarity alone (it also needs the same policies, and sub-skills need the same behaviour).

How to run it
-------------
Word overlap (no model needed)::

    uv run python -m safeweb_mas.decisionkeeper.calibration

With the real embedding model (on the team workstation, model server running)::

    uv run python -m safeweb_mas.decisionkeeper.calibration --llm configs/llm/default.yaml

Running both, and other embedding models, gives the model comparison for the thesis.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from safeweb_mas.llm import LLMConfig

from .store import jaccard
from .vectors import cosine

DEFAULT_PAIRS = (
    Path(__file__).resolve().parents[2] / "configs/decisionkeeper/calibration_pairs.yaml"
)

Similarity = Callable[[str, str], Awaitable[float]]


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    match: bool
    kind: str


@dataclass(frozen=True)
class Report:
    scores: list[tuple[Pair, float]]
    strong: float
    strong_recall: float
    partial: float
    partial_f1: float

    def by_kind(self) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for pair, score in self.scores:
            out.setdefault(pair.kind, []).append(score)
        return out

    def render(self) -> str:
        lines = ["kind         n   min   mean  max"]
        for kind, vals in sorted(self.by_kind().items()):
            lines.append(
                f"{kind:<11} {len(vals):>2}  {min(vals):.2f}  {statistics.mean(vals):.2f}"
                f"  {max(vals):.2f}"
            )
        lines.append(
            f"suggested strong  = {self.strong:.2f}  (no non-matching pair reaches it; "
            f"catches {self.strong_recall:.0%} of rewordings)"
        )
        lines.append(f"suggested partial = {self.partial:.2f}  (best F1 = {self.partial_f1:.2f})")
        return "\n".join(lines)


def load_pairs(path: Path = DEFAULT_PAIRS) -> list[Pair]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Pair(**p) for p in data["pairs"]]


async def word_overlap(a: str, b: str) -> float:
    return jaccard(a, b)


def _f1(scores: list[tuple[Pair, float]], t: float) -> float:
    tp = sum(1 for p, s in scores if p.match and s >= t)
    fp = sum(1 for p, s in scores if not p.match and s >= t)
    fn = sum(1 for p, s in scores if p.match and s < t)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


async def calibrate(pairs: list[Pair], similarity: Similarity = word_overlap) -> Report:
    """Score every pair and suggest thresholds (see the module docstring)."""
    scores = [(p, await similarity(p.a, p.b)) for p in pairs]
    worst_non_match = max((s for p, s in scores if not p.match), default=0.0)
    strong = min(1.0, round(worst_non_match + 0.01, 2))
    matches = [s for p, s in scores if p.match]
    recall = sum(1 for s in matches if s >= strong) / len(matches) if matches else 0.0
    candidates = sorted({round(s, 2) for _, s in scores})
    partial, best = 0.0, -1.0
    for t in candidates:
        f1 = _f1(scores, t)
        if f1 > best:
            partial, best = t, f1
    return Report(scores, strong, recall, min(partial, strong), best)


def embedding_similarity(llm_config: Path | LLMConfig, transport: Any = None) -> Similarity:
    """Cosine similarity of the configured embedding model (needs the model server, unless a
    test passes a fake ``transport``)."""
    from safeweb_mas.llm import LocalLLMClient
    from safeweb_mas.schema import AgentRole, new_id

    cfg = llm_config if isinstance(llm_config, LLMConfig) else LLMConfig.from_yaml(llm_config)
    client = LocalLLMClient(cfg, run_id=new_id(), transport=transport)

    async def sim(a: str, b: str) -> float:
        va, vb = await client.embed([a, b], role=AgentRole.HIA)
        return max(0.0, min(1.0, cosine(va, vb)))

    return sim


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--llm", type=Path, help="LLM config; omit to use word overlap")
    args = parser.parse_args(argv)
    sim = embedding_similarity(args.llm) if args.llm else word_overlap
    report = asyncio.run(calibrate(load_pairs(args.pairs), sim))
    print(f"similarity: {'embeddings (' + str(args.llm) + ')' if args.llm else 'word overlap'}")
    print(report.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
