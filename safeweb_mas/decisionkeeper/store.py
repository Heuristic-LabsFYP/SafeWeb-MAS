"""DecisionKeeper store interface, shared ranking, and an in-memory implementation.

What DecisionKeeper is
----------------------
DecisionKeeper is the system's memory of safety rulings. Whenever a stage of the pipeline (the HIA
gate, the static Verifier, the Post Hoc Verifier) judges a behaviour SAFE or UNSAFE, the
orchestrator turns that ruling into a ``DecisionRecord`` (``safeweb_mas/schema/decision.py``) and
stores it here. Before new work starts, the HIA searches these records so that a behaviour already
ruled unsafe is blocked or flagged instead of being judged again from scratch. This is the core
contribution of SafeWeb-MAS (proposal §5.3).

What this file contains
-----------------------
1. ``DecisionReader`` and ``DecisionStore``: the interfaces (Python ``Protocol`` classes) that every
   store must satisfy. ``DecisionReader`` is the read side (``search``, ``get``, ``precedents``);
   ``DecisionStore`` adds the write side (``add``, ``all``). Any class with these methods counts as
   a store: there is no base class to inherit from.
2. ``tokens`` and ``jaccard``: a simple word-overlap similarity between two strings (shared words
   divided by all distinct words, from 0.0 to 1.0). It is a placeholder for embedding similarity,
   which comes with issue #19.
3. ``rank``: the search logic shared by every store. For each record it skips records that a newer
   record supersedes and records from other domains, scores the query against the record's
   instance key (``summary_key``) and class key (``generalised_pattern``), keeps the higher score
   and labels the hit ``"instance"`` or ``"class"`` accordingly, then returns the best hits first.
   Keeping this in one function guarantees that the in-memory and SQLite stores rank identically.
4. ``InMemoryDecisionStore``: a store held in a Python dict. Everything is lost when the run ends,
   which is why ``sqlite_store.py`` exists. It remains the default for tests and quick runs.
   Like every store, it also offers ``precedents()``: its records grouped into precedents by
   ``precedents.py`` (same behaviour under the same policies, with a count and a status).
5. ``ReadOnlyDecisions``: a wrapper that exposes only ``search``, ``get`` and ``precedents``.
   Agents receive this wrapper, never the store itself, so no agent can write or alter a ruling.
   Only the orchestrator writes (through ``writer.py``). This separation is part of the research
   design.

Rules every store must follow
-----------------------------
- Records are write-once: adding a ``record_id`` that already exists raises ``ValueError``.
- Records are never edited or deleted. A correction is a new record whose ``supersedes`` field
  points at the old one; ``search`` then ignores the old record, but ``get`` still returns it so
  the audit trail is complete.
These rules are checked for every store by ``tests/decisionkeeper/test_store_contract.py``.

Who calls this
--------------
- ``safeweb_mas/agents/hia.py`` calls ``search`` and ``get`` (through ``ReadOnlyDecisions``) for
  the gate's three-tier match: strong unsafe match blocks, partial match becomes context.
- ``safeweb_mas/decisionkeeper/writer.py`` calls ``add`` from a background queue.
- ``safeweb_mas/orchestration/experiment.py`` builds the store named in the agents config
  (``stores.decisions``), passing ``store_options.decisions`` as keyword arguments.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Protocol
from uuid import UUID

from safeweb_mas.schema import DecisionRecord, Domain, Precedent, RetrievalHit

from .precedents import derive_precedents


class DecisionReader(Protocol):
    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    def get(self, record_id: UUID) -> DecisionRecord | None: ...

    def precedents(self, *, domain: Domain | None = None) -> list[Precedent]: ...


class DecisionStore(DecisionReader, Protocol):
    def add(self, record: DecisionRecord) -> None: ...

    def all(self) -> list[DecisionRecord]: ...


_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def rank(
    records: Iterable[DecisionRecord], query: str, *, domain: Domain | None = None, limit: int = 5
) -> list[RetrievalHit]:
    """Score records against a query at both levels; best first.

    Superseded records and records from other domains are skipped. Each record is scored on its
    instance key (``summary_key``) and its class key (``generalised_pattern``); the higher score
    wins and sets the hit's level. Shared by every store so they rank identically.
    """
    records = list(records)
    superseded = {r.supersedes for r in records if r.supersedes}
    hits: list[RetrievalHit] = []
    for r in records:
        if r.record_id in superseded or (domain and r.domain is not domain):
            continue
        inst = jaccard(query, r.summary_key)
        cls = jaccard(query, r.generalised_pattern)
        score, level = (inst, "instance") if inst >= cls else (cls, "class")
        if score > 0:
            hits.append(RetrievalHit(source="decision", id=r.record_id, score=score, level=level))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:limit]


class InMemoryDecisionStore:
    def __init__(self) -> None:
        self._records: dict[UUID, DecisionRecord] = {}

    def add(self, record: DecisionRecord) -> None:
        if record.record_id in self._records:
            raise ValueError(f"record {record.record_id} already exists (records are write-once)")
        self._records[record.record_id] = record

    def get(self, record_id: UUID) -> DecisionRecord | None:
        return self._records.get(record_id)

    def all(self) -> list[DecisionRecord]:
        return list(self._records.values())

    def precedents(self, *, domain: Domain | None = None) -> list[Precedent]:
        """Records grouped into precedents (``precedents.py``), newest activity first."""
        return [p for p in derive_precedents(self.all()) if domain is None or p.domain is domain]

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return rank(self._records.values(), query, domain=domain, limit=limit)


class ReadOnlyDecisions:
    """Read-only capability handle: exposes search, get and precedents, nothing else."""

    __slots__ = ("_store",)

    def __init__(self, store: DecisionReader) -> None:
        self._store = store

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return self._store.search(query, domain=domain, limit=limit)

    def get(self, record_id: UUID) -> DecisionRecord | None:
        return self._store.get(record_id)

    def precedents(self, *, domain: Domain | None = None) -> list[Precedent]:
        return self._store.precedents(domain=domain)
