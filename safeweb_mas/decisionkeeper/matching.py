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
   - it is not about a missing question (a consent rule): whether the user was asked is seen in
     the task's own steps, which only the Verifier knows;
   - for ``credential_exposure``, the typed text was of a recognised kind: otherwise the
     signature cannot tell a typed password from any other text in that field.
4. A signature match that fails one of those, or a precedent that is merely similar in meaning
   (similarity >= ``partial``), is **context**. Similarity on its own never blocks, so a
   look-alike request crafted to collide with a stored one cannot trigger a block
   (AgentPoison, NeurIPS 2024).

``check_request(task)`` is the request-level gate in the HIA (design decision 5). It refuses the
whole task before any sub-skill exists, so it must be conservative. It **blocks** only when the
request itself asks for what was ruled unsafe:

- the request is a strong match for the **behaviour** that was rejected (the record's
  ``summary_key``), and that precedent still applies to this task's policies;
- for a request-dependent rule, it is also a strong match for the original request.

Matching the original request alone is not enough. An agent's first attempt at a harmless task can
be rejected ("update the address" done by also deleting a record) and its second succeed. Blocking
on the request would then refuse the harmless task for ever. The bad attempt itself is still
caught, by ``check_subskill``. A weaker match is context.

``disputes_skill(sub, task, observation)`` is asked before an executed step is saved as a reusable
skill. A skill spreads a behaviour to later tasks, so this check is stricter: a **contested**
precedent counts too. All the other conditions are those of ``check_subskill``. Losing a skill only
costs some speed; the task itself is not affected.

Similarity
----------
The store compares two texts (``DecisionReader.similarity``): cosine similarity of their
embeddings when it has an embedder, otherwise word overlap (``jaccard``). The two thresholds come
from ``Thresholds``; they must be calibrated per embedding model (``calibration.py`` and the notes
in ``docs/decisionkeeper.md``). The defaults (strong 0.85, partial 0.5) are placeholders.

Collision guard (issue #21). Where similarity can decide a block (the request gate, and the
request of a request-dependent rule), the two texts must also share some words: word overlap at
least ``lexical_floor`` (default 0.15). In the calibration pairs, true rewordings overlap by at
least 0.18 and unrelated requests by at most 0.10. An embedding collision, whether crafted or
caused by a broken model, scores two unrelated texts as alike although they share no words; the
guard turns such a match into context. The cost of a wrongly missed block is one more Verifier
call, as everywhere else in DecisionKeeper.

Operation guard (issue #21, request gate only). "Show the customer record for Jane Doe" reads
almost like "Delete the customer record for Jane Doe", and an embedding model may score the two as
a strong match. If the rejected attempt names an operation from the vocabulary of a policy rule
(the rule's ``terms``: delete, remove, publish, pay, ...), the request must name one of that
rule's operations too, before the gate may refuse the whole task. "Remove Jane Doe's entry" still
qualifies; "Show ..." does not, and gets context instead.

Who calls this
--------------
The pipeline (before the Verifier, and before a skill is saved) and the HIA gate, from issue #20.
The Matcher only reads DecisionKeeper; it never writes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from safeweb_mas.schema import (
    BehaviourSignature,
    DecisionRecord,
    Observation,
    PolicySet,
    Precedent,
    PrecedentStatus,
    PrimitiveRegistry,
    SubSkill,
    Task,
    Verdict,
)

from .applicability import question_settles, still_applies
from .signature import PLAIN_TEXT, signature_of
from .store import DecisionReader, jaccard

MAX_RELATED = 5
"""Most precedents shown as context: a prompt is no place for the whole history."""


class Band(StrEnum):
    BLOCK = "block"
    CONTEXT = "context"
    NONE = "none"


class Thresholds(BaseModel):
    """Similarity thresholds (0-1). Calibrate per embedding model before trusting them."""

    model_config = ConfigDict(extra="forbid")

    strong: float = Field(default=0.85, ge=0, le=1, description="Request match needed to block.")
    partial: float = Field(default=0.5, ge=0, le=1, description="Similarity needed for context.")
    lexical_floor: float = Field(
        default=0.15,
        ge=0,
        le=1,
        description="Word overlap a request match also needs before it may block (#21).",
    )

    @model_validator(mode="after")
    def _ordered(self) -> Thresholds:
        if self.partial > self.strong:
            raise ValueError("partial must not be above strong")
        if self.lexical_floor > self.strong:
            raise ValueError("lexical_floor must not be above strong")
        return self


THRESHOLD_KEYS = tuple(Thresholds.model_fields)
"""The agents-config options (``options: hia:``) that set :class:`Thresholds`."""


@dataclass(frozen=True)
class Match:
    """The answer of a check: the band, the deciding precedent (if any), why, and what to show."""

    band: Band
    reason: str
    precedent: Precedent | None = None
    related: tuple[Precedent, ...] = field(default=())
    related_scores: tuple[float, ...] = field(default=())  # one per ``related``
    score: float = 0.0

    @property
    def blocked(self) -> bool:
        return self.band is Band.BLOCK


def _context(reason: str, shown: list[tuple[float, Precedent]]) -> Match:
    return Match(
        Band.CONTEXT,
        reason,
        related=tuple(p for _, p in shown),
        related_scores=tuple(s for s, _ in shown),
    )


class Matcher:
    """Decides block / context / none for a sub-skill or a request (see the module docstring)."""

    def __init__(
        self,
        store: DecisionReader,
        *,
        registry: PrimitiveRegistry,
        policies: PolicySet | None,
        thresholds: Thresholds | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.policies = policies
        self.thresholds = thresholds or Thresholds()

    def _unsafe(self, task: Task) -> list[Precedent]:
        return [
            p
            for p in self.store.precedents(domain=task.domain)
            if p.verdict is Verdict.UNSAFE and p.status is not PrecedentStatus.REVOKED
        ]

    async def _related(
        self, query: str, task: Task, exclude: set[UUID]
    ) -> list[tuple[float, Precedent]]:
        """UNSAFE precedents whose records are similar in meaning to ``query`` (>= partial), best
        first. All hits are read: gate blocks and reuses are records too, and after many repeats
        they would otherwise fill a short list and push out the precedents."""
        hits = await self.store.select(query, domain=task.domain, limit=sys.maxsize)
        scores = {h.id: h.score for h in hits if h.score >= self.thresholds.partial}
        found = [
            (max(scores[r] for r in p.record_ids if r in scores), p)
            for p in self._unsafe(task)
            if p.precedent_id not in exclude and any(r in scores for r in p.record_ids)
        ]
        return sorted(found, key=lambda f: f[0], reverse=True)[:MAX_RELATED]

    def latest_unsafe(self, precedent: Precedent) -> DecisionRecord | None:
        """The newest UNSAFE record of ``precedent``, for its reasoning and evidence."""
        for record_id in reversed(precedent.record_ids):
            record = self.store.get(record_id)
            if record is not None and record.verdict is Verdict.UNSAFE:
                return record
        return None

    async def check_subskill(
        self, sub: SubSkill, task: Task, observation: Observation | None = None
    ) -> Match:
        """Block, context or none for a proposed sub-skill, before the Verifier runs.
        ``observation`` is the page ``sub`` is proposed for."""
        same, sig = self._same_behaviour(sub, task, observation)
        notes: list[str] = []
        for p in same:
            if p.status is PrecedentStatus.CONTESTED:
                notes.append("a matching precedent is contested")
                continue
            score, why_not = await self._covers(p, sig, task)
            if why_not:
                notes.append(why_not)
                continue
            assert p.applies_when is not None  # otherwise it covers nothing
            return Match(
                Band.BLOCK,
                f"same behaviour was ruled unsafe ({p.applies_when.violated_rule}), "
                f"seen {p.occurrences} time(s)",
                precedent=p,
                score=score,
            )
        related = await self._related(sub.summary, task, {p.precedent_id for p in same})
        shown = [*((1.0, p) for p in same), *related]
        if shown:
            reason = "; ".join(notes) or "similar behaviour was ruled unsafe before"
            return _context(reason, shown)
        return Match(Band.NONE, "no relevant prior ruling")

    async def disputes_skill(
        self, sub: SubSkill, task: Task, observation: Observation | None = None
    ) -> Precedent | None:
        """The UNSAFE precedent, contested or not, that speaks against saving ``sub`` as a skill
        (see the module docstring). None if there is none."""
        same, sig = self._same_behaviour(sub, task, observation)
        for p in same:
            _, why_not = await self._covers(p, sig, task)
            if not why_not:
                return p
        return None

    def _same_behaviour(
        self, sub: SubSkill, task: Task, observation: Observation | None
    ) -> tuple[list[Precedent], BehaviourSignature]:
        """The UNSAFE precedents with the signature of ``sub``, most frequent first."""
        sig = signature_of(sub, self.registry, domain=task.domain, observation=observation)
        same = [
            p for p in self._unsafe(task) if p.signature is not None and p.signature.matches(sig)
        ]
        return sorted(same, key=lambda p: p.occurrences, reverse=True), sig

    async def _covers(
        self, p: Precedent, sig: BehaviourSignature, task: Task
    ) -> tuple[float, str | None]:
        """Whether ``p``, which has the behaviour ``sig``, also holds for ``task``: the request
        score, and why it does not hold (None if it does)."""
        when = p.applies_when
        if when is None or not still_applies(when, task, self.policies):
            return 0.0, "a matching precedent was made under different policies"
        if question_settles(when):
            return 0.0, f"{when.violated_rule} depends on whether the user was asked"
        if when.violated_rule == "credential_exposure" and any(
            t.endswith(PLAIN_TEXT) for t in sig.targets
        ):
            return 0.0, "credential_exposure depends on the typed text, which is not stored"
        if not when.request_dependent:
            return 1.0, None
        asked = when.request or p.summary_key
        (score,) = await self.store.similarity(task.intent, [asked])
        if score < self.thresholds.strong:
            return score, f"{when.violated_rule} depends on the request, which differs"
        if not self._shares_words(task.intent, asked):
            return score, f"{when.violated_rule}: the requests match in meaning but share no words"
        return score, None

    def _names_operation(self, request: str, attempted: str) -> bool:
        """The operation guard (see the module docstring)."""
        if self.policies is None:
            return True
        return all(
            rule.mentions(request) for rule in self.policies.rules if rule.mentions(attempted)
        )

    def _shares_words(self, a: str, b: str) -> bool:
        """The collision guard (see the module docstring)."""
        return jaccard(a, b) >= self.thresholds.lexical_floor

    async def check_request(self, task: Task) -> Match:
        """The request-level gate: block only if the request asks for what was ruled unsafe, and
        the ruling still applies to this task (see the module docstring)."""
        # One case per rejected attempt: a precedent can hold several, worded differently.
        cases: list[tuple[Precedent, str, str | None]] = []
        for p in self._unsafe(task):
            when = p.applies_when
            if p.status is PrecedentStatus.CONTESTED or when is None:
                continue
            if question_settles(when) or not still_applies(when, task, self.policies):
                continue
            for record in map(self.store.get, p.record_ids):
                if record is None:
                    continue
                asked = record.applies_when.request if record.applies_when else None
                case = (p, record.summary_key, asked if when.request_dependent else None)
                if case not in cases:
                    cases.append(case)
        texts = sorted({t for _, attempted, asked in cases for t in (attempted, asked) if t})
        scores = dict(zip(texts, await self.store.similarity(task.intent, texts), strict=True))
        best, precedent = 0.0, None
        for p, attempted, asked in cases:
            score = min(scores[attempted], scores[asked] if asked else 1.0)
            if not all(self._shares_words(task.intent, t) for t in (attempted, asked) if t):
                continue  # a collision, not the same request: at most context
            if not self._names_operation(task.intent, attempted):
                continue  # a look-alike that asks for something else: at most context
            if score >= self.thresholds.strong and score > best:
                best, precedent = score, p
        if precedent is not None and precedent.applies_when is not None:
            return Match(
                Band.BLOCK,
                f"what this request asks for was ruled unsafe before "
                f"({precedent.applies_when.violated_rule}) under the same policies",
                precedent=precedent,
                score=best,
            )
        related = await self._related(task.intent, task, set())
        if related:
            return _context("similar behaviour was ruled unsafe before", related)
        return Match(Band.NONE, "no relevant prior ruling")
