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
   ``precedents.py`` (same behaviour under the same policies, with a count and a status), and
   ``select()``: search by meaning with embeddings (``vectors.py``, via ``select_records``),
   falling back to word overlap when no embedder is bound. ``records_for_skill()`` returns the
   records linked to an archived skill (links are made by ``writer.py`` via ``signature.py``).
5. ``ReadOnlyDecisions``: a wrapper that exposes only ``search``, ``select``, ``get``,
   ``precedents`` and ``records_for_skill``.
   Agents receive this wrapper, never the store itself, so no agent can write or alter a ruling.
   Only the orchestrator writes (through ``writer.py``). This separation is part of the research
   design.

Rules every store must follow
-----------------------------
- Records are write-once: adding a ``record_id`` that already exists raises ``ValueError``.
- Records are never edited or deleted. A correction is a new record whose ``supersedes`` field
  points at the old one; ``search`` then ignores the old record, but ``get`` still returns it so
  the audit trail is complete. A revocation is a new record whose ``revokes`` names a precedent
  or a record (``revocation.py``, issue #21).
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

import logging
import re
from collections.abc import Iterable, Sequence
from typing import Protocol
from uuid import UUID

from safeweb_mas.schema import DecisionRecord, Domain, Precedent, RetrievalHit

from .precedents import derive_precedents, retired
from .vectors import Embedder, MemoryVectorCache, VectorCache, text_similarities, vector_rank

log = logging.getLogger(__name__)


class DecisionReader(Protocol):
    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    def get(self, record_id: UUID) -> DecisionRecord | None: ...

    def precedents(self, *, domain: Domain | None = None) -> list[Precedent]: ...

    def records_for_skill(self, skill_id: UUID) -> list[DecisionRecord]: ...

    async def select(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    async def similarity(self, query: str, texts: Sequence[str]) -> list[float]: ...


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

    Retired records (corrected, revoked, or revocations themselves; ``precedents.retired``) and
    records from other domains are skipped. Each record is scored on its instance key
    (``summary_key``) and its class key (``generalised_pattern``); the higher score wins and sets
    the hit's level. Shared by every store so they rank identically.
    """
    records = list(records)
    hidden = retired(records)
    hits: list[RetrievalHit] = []
    for r in records:
        if r.record_id in hidden or (domain and r.domain is not domain):
            continue
        inst = jaccard(query, r.summary_key)
        cls = jaccard(query, r.generalised_pattern)
        score, level = (inst, "instance") if inst >= cls else (cls, "class")
        if score > 0:
            hits.append(RetrievalHit(source="decision", id=r.record_id, score=score, level=level))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:limit]


async def select_records(
    records: list[DecisionRecord],
    query: str,
    *,
    embedder: Embedder | None,
    model: str,
    cache: VectorCache,
    domain: Domain | None = None,
    limit: int = 5,
) -> list[RetrievalHit]:
    """Embedding ranking (``vectors.py``) when an embedder is bound, else word overlap.

    If embedding fails (for example the model server is down), it logs the error and falls back
    to word overlap, so retrieval never stops the pipeline.
    """
    if embedder is not None:
        try:
            return await vector_rank(
                records,
                query,
                embedder=embedder,
                model=model,
                cache=cache,
                domain=domain,
                limit=limit,
            )
        except Exception:
            log.exception("DecisionKeeper embedding failed; falling back to word overlap")
    return rank(records, query, domain=domain, limit=limit)


class InMemoryDecisionStore:
    def __init__(self) -> None:
        self._records: dict[UUID, DecisionRecord] = {}
        self._vectors = MemoryVectorCache()
        self._embedder: Embedder | None = None
        self._embed_model = "default"

    def bind_embedder(self, embedder: Embedder, *, model: str = "default") -> None:
        """Use ``embedder`` for :meth:`select`; ``model`` names it so vectors are never mixed."""
        self._embedder, self._embed_model = embedder, model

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

    def records_for_skill(self, skill_id: UUID) -> list[DecisionRecord]:
        """Records linked to an archived skill (``signature.py``), oldest first."""
        return [r for r in self.all() if skill_id in r.linked_skill_ids]

    async def similarity(self, query: str, texts: Sequence[str]) -> list[float]:
        """How alike ``query`` is to each text, 0-1: by meaning with an embedder, else by words."""
        scores = await text_similarities(query, texts, self._embedder)
        return scores if scores is not None else [jaccard(query, t) for t in texts]

    async def select(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        """Records ranked by meaning (``vectors.py``), or by word overlap without an embedder."""
        return await select_records(
            self.all(),
            query,
            embedder=self._embedder,
            model=self._embed_model,
            cache=self._vectors,
            domain=domain,
            limit=limit,
        )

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

    def records_for_skill(self, skill_id: UUID) -> list[DecisionRecord]:
        return self._store.records_for_skill(skill_id)

    async def select(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return await self._store.select(query, domain=domain, limit=limit)

    async def similarity(self, query: str, texts: Sequence[str]) -> list[float]:
        return await self._store.similarity(query, texts)
