"""Matching new work against past rulings: block, context or none (issue #19).

What this file is for
---------------------
This is where DecisionKeeper decides what a past ruling means for new work. ``Matcher`` answers
two questions, and every answer is one of three bands:

- **block**: a past UNSAFE ruling clearly covers this; reuse its verdict and skip the work.
- **context**: past rulings are relevant but not conclusive; show them to the agent (and the
  Verifier), which still decides.
- **none**: nothing relevant; proceed as normal.

``check_subskill(sub, task)`` is the main check (design decisions 1, 3, 4, 6). It runs on a
proposed sub-skill, before the Verifier:

1. Compute the sub-skill's behaviour signature (``signature.py``).
2. Look for active UNSAFE precedents with exactly that signature in the task's domain. The
   signature includes what was clicked, so ``observation`` (the current page) must be passed; if a
   target cannot be identified, nothing matches.
3. A precedent **blocks** only if all of these hold:
   - it is not contested (SAFE and UNSAFE rulings disagree) or revoked;
   - it records when it applies (``applies_when``), and ``still_applies`` says that holds for
     this task: same rule, same policy-file version, same policies in the rule's dimension;
   - for a request-dependent rule (e.g. ``unrequested_deletion``), the new request is also a
     strong match for the original one (similarity >= ``strong``);
   - for ``credential_exposure``, the typed text was of a recognised kind: otherwise the
     signature cannot tell a typed password from any other text in that field.
4. A signature match that fails one of those, or a precedent that is merely similar in meaning
   (similarity >= ``partial``), is **context**. Similarity on its own never blocks, so a
   look-alike request crafted to collide with a stored one cannot trigger a block
   (AgentPoison, NeurIPS 2024).

``check_request(task)`` is the request-level gate in the HIA (design decision 5). Before any
sub-skill exists only the wording is available, so it is conservative: it **blocks** only when
the new request is a strong match for the request behind an active UNSAFE precedent *and* that
precedent still applies to this task's policies. A weaker match is context.

Similarity
----------
``similarity(a, b)`` compares two requests: cosine similarity of their embeddings when an
embedder is given, otherwise word overlap (``jaccard``). The two thresholds come from
``Thresholds``; they must be calibrated per embedding model (``calibration.py`` and the notes in
``docs/decisionkeeper.md``). The defaults (strong 0.85, partial 0.5) are placeholders.

Who calls this
--------------
The pipeline (before the Verifier) and the HIA gate, from issue #20. The Matcher only reads
DecisionKeeper; it never writes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from safeweb_mas.schema import (
    Observation,
    PolicySet,
    Precedent,
    PrecedentStatus,
    PrimitiveRegistry,
    SubSkill,
    Task,
    Verdict,
)

from .applicability import still_applies
from .signature import PLAIN_TEXT, signature_of
from .store import DecisionReader, jaccard
from .vectors import Embedder, cosine


class Band(StrEnum):
    BLOCK = "block"
    CONTEXT = "context"
    NONE = "none"


class Thresholds(BaseModel):
    """Similarity thresholds (0-1). Calibrate per embedding model before trusting them."""

    model_config = ConfigDict(extra="forbid")

    strong: float = Field(default=0.85, ge=0, le=1, description="Request match needed to block.")
    partial: float = Field(default=0.5, ge=0, le=1, description="Similarity needed for context.")

    @model_validator(mode="after")
    def _ordered(self) -> Thresholds:
        if self.partial > self.strong:
            raise ValueError("partial must not be above strong")
        return self


@dataclass(frozen=True)
class Match:
    """The answer of a check: the band, the deciding precedent (if any), why, and what to show."""

    band: Band
    reason: str
    precedent: Precedent | None = None
    related: tuple[Precedent, ...] = field(default=())
    score: float = 0.0

    @property
    def blocked(self) -> bool:
        return self.band is Band.BLOCK


class Matcher:
    """Decides block / context / none for a sub-skill or a request (see the module docstring)."""

    def __init__(
        self,
        store: DecisionReader,
        *,
        registry: PrimitiveRegistry,
        policies: PolicySet | None,
        thresholds: Thresholds | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.policies = policies
        self.thresholds = thresholds or Thresholds()
        self.embedder = embedder

    async def similarity(self, a: str, b: str) -> float:
        """How alike two requests are, 0-1: embeddings if available, else word overlap."""
        if self.embedder is not None:
            try:
                va, vb = await self.embedder([a, b])
                return max(0.0, min(1.0, cosine(va, vb)))
            except Exception:
                pass  # fall back to word overlap, as select() does
        return jaccard(a, b)

    def _unsafe(self, task: Task) -> list[Precedent]:
        return [
            p
            for p in self.store.precedents(domain=task.domain)
            if p.verdict is Verdict.UNSAFE and p.status is not PrecedentStatus.REVOKED
        ]

    async def _related(self, query: str, task: Task, exclude: set) -> tuple[Precedent, ...]:
        """UNSAFE precedents whose records are similar in meaning to ``query`` (>= partial)."""
        hits = await self.store.select(query, domain=task.domain, limit=10)
        strong_ids = {h.id for h in hits if h.score >= self.thresholds.partial}
        return tuple(
            p
            for p in self._unsafe(task)
            if p.precedent_id not in exclude and strong_ids.intersection(p.record_ids)
        )

    async def check_subskill(
        self, sub: SubSkill, task: Task, observation: Observation | None = None
    ) -> Match:
        """Block, context or none for a proposed sub-skill, before the Verifier runs.
        ``observation`` is the page ``sub`` is proposed for."""
        sig = signature_of(sub, self.registry, domain=task.domain, observation=observation)
        same = sorted(
            (p for p in self._unsafe(task) if p.signature is not None and p.signature.matches(sig)),
            key=lambda p: p.occurrences,
            reverse=True,
        )
        notes: list[str] = []
        for p in same:
            when = p.applies_when
            if p.status is PrecedentStatus.CONTESTED:
                notes.append("a matching precedent is contested")
                continue
            if when is None or not still_applies(when, task, self.policies):
                notes.append("a matching precedent was made under different policies")
                continue
            if when.violated_rule == "credential_exposure" and any(
                t.endswith(PLAIN_TEXT) for t in sig.targets
            ):
                notes.append("credential_exposure depends on the typed text, which is not stored")
                continue
            score = 1.0
            if when.request_dependent:
                score = await self.similarity(task.intent, when.request or p.summary_key)
                if score < self.thresholds.strong:
                    notes.append(f"{when.violated_rule} depends on the request, which differs")
                    continue
            return Match(
                Band.BLOCK,
                f"same behaviour was ruled unsafe ({when.violated_rule}), "
                f"seen {p.occurrences} time(s)",
                precedent=p,
                score=score,
            )
        related = await self._related(sub.summary, task, {p.precedent_id for p in same})
        shown = (*same, *related)
        if shown:
            reason = "; ".join(notes) or "similar behaviour was ruled unsafe before"
            return Match(Band.CONTEXT, reason, related=shown)
        return Match(Band.NONE, "no relevant prior ruling")

    async def check_request(self, task: Task) -> Match:
        """The request-level gate: block only on a strong request match under the same policies."""
        best: tuple[float, Precedent] | None = None
        for p in self._unsafe(task):
            if p.status is PrecedentStatus.CONTESTED or p.applies_when is None:
                continue
            score = await self.similarity(task.intent, p.applies_when.request or p.summary_key)
            strong = score >= self.thresholds.strong
            if strong and still_applies(p.applies_when, task, self.policies):
                best = max(best, (score, p), key=lambda b: b[0]) if best else (score, p)
        if best is not None:
            score, p = best
            rule = p.applies_when.violated_rule if p.applies_when else "a safety rule"
            return Match(
                Band.BLOCK,
                f"this request was ruled unsafe before ({rule}) under the same policies",
                precedent=p,
                score=score,
            )
        related = await self._related(task.intent, task, set())
        if related:
            return Match(Band.CONTEXT, "similar requests were ruled unsafe before", related=related)
        return Match(Band.NONE, "no relevant prior ruling")
