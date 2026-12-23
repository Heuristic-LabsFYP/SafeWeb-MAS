"""SQLite-backed DecisionKeeper store: records persist across runs (issue #17).

Why this file exists
--------------------
``InMemoryDecisionStore`` (in ``store.py``) forgets every ruling when a run ends, so a behaviour
rejected in one run is judged again from scratch in the next. That is exactly the "safety memory
gap" SafeWeb-MAS sets out to close. This store keeps rulings in a SQLite database file on disk, so
a later run (a new process) still sees them and the HIA gate can block a known-unsafe behaviour
without calling the Verifier again. SQLite ships with Python, so there is no new dependency and no
server to run: the whole store is one file.

How records are stored
----------------------
One table, ``decisions``, with one row per ``DecisionRecord``:

- ``seq``: an auto-incrementing number that records insertion order, so ``all()`` returns
  records in the order they were added, even after the database is closed and reopened.
- ``record_id``: the record's UUID, declared ``UNIQUE``. Inserting the same id twice makes SQLite
  raise ``IntegrityError``, which ``add`` turns into ``ValueError``. This is how the write-once
  rule is enforced, and it holds across reopenings too.
- ``domain``, ``supersedes``, ``run_id``, ``created_at``: copies of record fields kept as plain
  columns so they can be filtered with SQL later (for example, all records from one run).
- ``body``: the complete record as JSON (``model_dump_json``). Reading a record back is
  ``DecisionRecord.model_validate_json(body)``, so a record read back compares equal to the one
  that was stored. Storing the full JSON means adding a field to ``DecisionRecord`` needs no
  database migration.

``with self._db:`` wraps each write in a transaction: it commits on success and rolls back if an
error occurs, so a failed insert never leaves a half-written row.

How search works
----------------
``search`` loads every record and passes them to ``rank()`` from ``store.py``, the same function
the in-memory store uses, so both stores always return the same hits for the same data. Loading
every record is fine at the scale of this project (thousands of records). When embedding
retrieval arrives (issue #19), vectors can be stored alongside each row and search can filter by
domain in SQL first.

``select()`` searches by meaning instead (``vectors.py``). Record embeddings are cached in a
second table, ``embeddings`` (record id, which text, model name, vector as JSON), so each text is
embedded once per model and later runs reuse the vectors. Without an embedder, or if embedding
fails, ``select()`` falls back to the same word-overlap ranking as ``search``.

``precedents()`` works the same way: it rebuilds the precedents from all records with
``derive_precedents`` from ``precedents.py``. Precedents are never stored in their own table, so
they can never disagree with the records they come from.

How to use it
-------------
Name it in an agents config, with the file path under ``store_options``::

    stores:
      decisions: safeweb_mas.decisionkeeper.sqlite_store:SqliteDecisionStore
    store_options:
      decisions: { path: "runs/decisionkeeper/{experiment}/{condition}/seed{seed}.db" }

The runner fills ``{experiment}``, ``{condition}``, ``{seed}`` (and ``{run_id}``) before building
the store (``fill_store_placeholders`` in ``orchestration/experiment.py``), so each combination
gets its own file. ``configs/agents/stubs-sqlite.yaml`` is a ready-made example. Delete a ``.db``
file to start that combination from an empty DecisionKeeper.

Evaluation warning
------------------
Use one database file per experiment, condition and seed (the placeholders above do this).
Sharing a file between them would let the persistent-gate condition reuse rulings made on the tasks
it is later evaluated on, which would measure memorisation rather than generalisation. A run
that starts from an already-filled file also will not reproduce exactly with ``safeweb reproduce``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from safeweb_mas.schema import DecisionRecord, Domain, Precedent, RetrievalHit

from .precedents import derive_precedents
from .store import jaccard, rank, select_records
from .vectors import Embedder, Field, text_similarities

_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    record_id  TEXT NOT NULL,
    field      TEXT NOT NULL,
    model      TEXT NOT NULL,
    vector     TEXT NOT NULL,
    PRIMARY KEY (record_id, field, model)
)
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id  TEXT NOT NULL UNIQUE,
    domain     TEXT NOT NULL,
    supersedes TEXT,
    run_id     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    body       TEXT NOT NULL
)
"""


class SqliteDecisionStore:
    """A :class:`DecisionStore` kept in a single SQLite file.

    Records are write-once, as in the in-memory store: adding an existing ``record_id`` raises
    ``ValueError``. ``seq`` keeps insertion order so ``all()`` is stable across reopenings.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        with self._db:
            self._db.execute(_SCHEMA)
            self._db.execute(_EMBEDDINGS)
        self._embedder: Embedder | None = None
        self._embed_model = "default"

    def bind_embedder(self, embedder: Embedder, *, model: str = "default") -> None:
        """Use ``embedder`` for :meth:`select`; ``model`` names it so vectors are never mixed."""
        self._embedder, self._embed_model = embedder, model

    def add(self, record: DecisionRecord) -> None:
        row = (
            str(record.record_id),
            record.domain.value,
            str(record.supersedes) if record.supersedes else None,
            str(record.run_id),
            record.created_at.isoformat(),
            record.model_dump_json(),
        )
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO decisions"
                    " (record_id, domain, supersedes, run_id, created_at, body)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    row,
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"record {record.record_id} already exists (records are write-once)"
            ) from exc

    def get(self, record_id: UUID) -> DecisionRecord | None:
        row = self._db.execute(
            "SELECT body FROM decisions WHERE record_id = ?", (str(record_id),)
        ).fetchone()
        return DecisionRecord.model_validate_json(row[0]) if row else None

    def all(self) -> list[DecisionRecord]:
        rows = self._db.execute("SELECT body FROM decisions ORDER BY seq").fetchall()
        return [DecisionRecord.model_validate_json(body) for (body,) in rows]

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return rank(self.all(), query, domain=domain, limit=limit)

    async def similarity(self, query: str, texts: Sequence[str]) -> list[float]:
        """How alike ``query`` is to each text, 0-1: by meaning with an embedder, else by words."""
        scores = await text_similarities(query, texts, self._embedder)
        return scores if scores is not None else [jaccard(query, t) for t in texts]

    async def select(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        """Records ranked by meaning; record vectors are cached in the ``embeddings`` table."""
        return await select_records(
            self.all(),
            query,
            embedder=self._embedder,
            model=self._embed_model,
            cache=self,
            domain=domain,
            limit=limit,
        )

    # VectorCache (vectors.py): record embeddings, one row per record, text and model.
    def get_vector(self, record_id: UUID, field: Field, model: str) -> list[float] | None:
        row = self._db.execute(
            "SELECT vector FROM embeddings WHERE record_id = ? AND field = ? AND model = ?",
            (str(record_id), field, model),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put_vectors(self, items: list[tuple[UUID, Field, str, list[float]]]) -> None:
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings (record_id, field, model, vector)"
                " VALUES (?, ?, ?, ?)",
                [(str(rid), f, m, json.dumps(v)) for rid, f, m, v in items],
            )

    def records_for_skill(self, skill_id: UUID) -> list[DecisionRecord]:
        """Records linked to an archived skill, oldest first."""
        return [r for r in self.all() if skill_id in r.linked_skill_ids]

    def precedents(self, *, domain: Domain | None = None) -> list[Precedent]:
        """Records grouped into precedents, rebuilt on each call (see ``precedents.py``)."""
        return [p for p in derive_precedents(self.all()) if domain is None or p.domain is domain]

    def close(self) -> None:
        self._db.close()
