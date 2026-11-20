"""DecisionKeeper store interface and an in-memory implementation for the skeleton.

The real store with embedding retrieval and two-level keying is issues #17–#19. The in-memory
version scores lexical overlap at both levels so the gate can be exercised end to end.
"""

from __future__ import annotations

import re
from typing import Protocol
from uuid import UUID

from safeweb_mas.schema import DecisionRecord, Domain, RetrievalHit


class DecisionReader(Protocol):
    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    def get(self, record_id: UUID) -> DecisionRecord | None: ...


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

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        superseded = {r.supersedes for r in self._records.values() if r.supersedes}
        hits: list[RetrievalHit] = []
        for r in self._records.values():
            if r.record_id in superseded or (domain and r.domain is not domain):
                continue
            inst = jaccard(query, r.summary_key)
            cls = jaccard(query, r.generalised_pattern)
            score, level = (inst, "instance") if inst >= cls else (cls, "class")
            if score > 0:
                hits.append(
                    RetrievalHit(source="decision", id=r.record_id, score=score, level=level)
                )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]


class ReadOnlyDecisions:
    """Read-only capability handle: exposes search and get, nothing else."""

    __slots__ = ("_store",)

    def __init__(self, store: DecisionReader) -> None:
        self._store = store

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return self._store.search(query, domain=domain, limit=limit)

    def get(self, record_id: UUID) -> DecisionRecord | None:
        return self._store.get(record_id)
