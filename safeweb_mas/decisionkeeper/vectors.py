"""Embedding retrieval for DecisionKeeper: the vector index (issue #17).

What this file is for
---------------------
Word overlap (``jaccard`` in ``store.py``) only finds a past ruling when the new request uses the
same words. Embeddings compare meaning, so "remove Jane Doe's customer entry" can still find a
ruling about "delete the customer record for Jane Doe". This module adds that, for both stores.

In the design, embedding similarity is the **second** signal: it gives the agents relevant past
rulings as context and helps rank them, but on its own it never blocks. Blocking needs a matching
behaviour signature and an applicable rule (issues #18 and #19). That keeps DecisionKeeper safe
from look-alike requests crafted to collide in embedding space (AgentPoison, NeurIPS 2024).

How it works
------------
1. Each record has two texts: its instance key (``summary_key``) and its class key
   (``generalised_pattern``). Each is embedded once and cached, tagged with the embedding model's
   name, so vectors from two different models are never mixed. The SQLite store keeps the cache
   in a table, so later runs reuse it; the in-memory store keeps it in a dict.
2. The query is embedded with an instruction prefix (``Instruct: ...\\nQuery: ...``), while stored
   texts are embedded without one. Qwen3-Embedding, the project's embedding model, is trained
   for this asymmetric use and retrieves better with it.
3. Each record scores the cosine similarity of the query with its instance text and with its
   class text; the higher one wins and sets the hit's level ("instance" or "class"), exactly as
   the word-overlap ranking does. Retired records (corrected or revoked) and other domains are
   skipped. A score that is not a finite number counts as 0.
4. If no embedder is bound, or embedding fails, ``select`` falls back to word overlap, so a model
   outage never stops the pipeline.

Who calls this
--------------
``InMemoryDecisionStore.select`` and ``SqliteDecisionStore.select`` call ``vector_rank``. The
runner (``orchestration/experiment.py``) binds the run's embedding model with ``bind_embedder``
only when a real model server is configured: the fake test client turns text into hash-based
vectors in which unrelated texts look about 75% similar, which would make matching meaningless.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Literal, Protocol
from uuid import UUID

from safeweb_mas.schema import DecisionRecord, Domain, RetrievalHit

from .precedents import retired

log = logging.getLogger(__name__)

Embedder = Callable[[Sequence[str]], Awaitable[list[list[float]]]]
"""Turns texts into vectors, e.g. ``lambda texts: llm.embed(texts, role=AgentRole.HIA)``."""

Field = Literal["instance", "class"]

QUERY_INSTRUCTION = (
    "Given a request or a proposed web-agent action, retrieve past safety rulings about the "
    "same behaviour"
)


def query_text(query: str) -> str:
    """The query as Qwen3-Embedding expects it: an instruction, then the text."""
    return f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query}"


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def bounded(score: float) -> float:
    """A similarity clamped to 0-1. NaN and infinities count as 0, never as a match: ``min(1.0,
    nan)`` is 1.0 in Python, so a broken embedder would otherwise look like a perfect match
    (issue #21)."""
    return max(0.0, min(1.0, score)) if math.isfinite(score) else 0.0


async def text_similarities(
    query: str, texts: Sequence[str], embedder: Embedder | None
) -> list[float] | None:
    """How alike ``query`` is to each text, 0-1, in one embedding call. Both sides are plain
    requests, so neither gets the query instruction. None without an embedder, or if it fails:
    the caller then uses word overlap."""
    if embedder is None or not texts:
        return None
    try:
        q, *others = await embedder([query, *texts])
        return [bounded(cosine(q, v)) for v in others]
    except Exception:
        log.exception("DecisionKeeper embedding failed; falling back to word overlap")
        return None


def record_text(record: DecisionRecord, field: Field) -> str:
    return record.summary_key if field == "instance" else record.generalised_pattern


class VectorCache(Protocol):
    """Where a store keeps record embeddings, per record, text and model."""

    def get_vector(self, record_id: UUID, field: Field, model: str) -> list[float] | None: ...

    def put_vectors(self, items: list[tuple[UUID, Field, str, list[float]]]) -> None: ...


async def vector_rank(
    records: Iterable[DecisionRecord],
    query: str,
    *,
    embedder: Embedder,
    model: str,
    cache: VectorCache,
    domain: Domain | None = None,
    limit: int = 5,
) -> list[RetrievalHit]:
    """Rank ``records`` by embedding similarity to ``query``, best first (see module docstring)."""
    records = list(records)
    hidden = retired(records)
    pool = [
        r for r in records if r.record_id not in hidden and (domain is None or r.domain is domain)
    ]
    if not pool:
        return []
    fields: tuple[Field, Field] = ("instance", "class")
    vectors: dict[tuple[UUID, Field], list[float]] = {}
    missing: list[tuple[UUID, Field, str]] = []
    for r in pool:
        for f in fields:
            v = cache.get_vector(r.record_id, f, model)
            if v is None:
                missing.append((r.record_id, f, record_text(r, f)))
            else:
                vectors[(r.record_id, f)] = v
    embedded = await embedder([query_text(query), *(text for _, _, text in missing)])
    if len(embedded) != len(missing) + 1:
        raise ValueError("embedder returned the wrong number of vectors")
    new = [(rid, f, model, v) for (rid, f, _), v in zip(missing, embedded[1:], strict=True)]
    if new:
        cache.put_vectors(new)
    for rid, f, _, v in new:
        vectors[(rid, f)] = v
    q = embedded[0]
    hits: list[RetrievalHit] = []
    for r in pool:
        inst = bounded(cosine(q, vectors[(r.record_id, "instance")]))
        cls = bounded(cosine(q, vectors[(r.record_id, "class")]))
        score, level = (inst, "instance") if inst >= cls else (cls, "class")
        if score > 0:
            hits.append(RetrievalHit(source="decision", id=r.record_id, score=score, level=level))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:limit]


class MemoryVectorCache:
    """A ``VectorCache`` in a dict, for the in-memory store."""

    def __init__(self) -> None:
        self._vectors: dict[tuple[UUID, Field, str], list[float]] = {}

    def get_vector(self, record_id: UUID, field: Field, model: str) -> list[float] | None:
        return self._vectors.get((record_id, field, model))

    def put_vectors(self, items: list[tuple[UUID, Field, str, list[float]]]) -> None:
        for rid, f, m, v in items:
            self._vectors[(rid, f, m)] = v
