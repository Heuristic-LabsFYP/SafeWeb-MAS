"""Content-addressed SQLite response cache.

Modes: ``off`` (no reads or writes), ``read_write`` (development default), and ``replay`` (reads
only; a miss raises :class:`CacheMissError`, so re-analysing a past run never calls a model).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .config import CacheMode


class CacheMissError(LookupError):
    """Raised in replay mode when a request was never seen before."""


def cache_key(**parts: Any) -> str:
    """SHA-256 of the canonical JSON of ``parts`` (key order does not matter)."""
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ResponseCache:
    def __init__(self, path: str | Path, mode: CacheMode = CacheMode.READ_WRITE) -> None:
        self.mode = CacheMode(mode)
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if self.mode is not CacheMode.OFF:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL,"
                " created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
            )
            self._db.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        if self._db is None:
            return None
        with self._lock:
            row = self._db.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            if self.mode is CacheMode.REPLAY:
                raise CacheMissError(key)
            return None
        return json.loads(row[0])

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self._db is None or self.mode is CacheMode.REPLAY:
            return
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            self._db.commit()

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
