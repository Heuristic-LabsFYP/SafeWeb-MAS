"""Run manifest: provenance needed to trust a result, and the run's status."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas import __version__
from safeweb_mas.schema import UTCDatetime, utcnow

ROOT = Path(__file__).resolve().parents[2]


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    git_sha: str | None = None
    git_dirty: bool | None = None
    uv_lock_sha256: str | None = None
    python: str = Field(default_factory=lambda: sys.version.split()[0])
    platform: str = Field(default_factory=platform.platform)
    package_version: str = __version__
    model_hashes: dict[str, str | None] = Field(default_factory=dict)


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = "1"
    run_id: UUID
    experiment: str
    status: Literal["running", "complete", "failed"] = "running"
    created_at: UTCDatetime = Field(default_factory=utcnow)
    finished_at: UTCDatetime | None = None
    error: str | None = None
    reproduces: UUID | None = Field(default=None, description="Run this one re-executes.")
    provenance: Provenance = Field(default_factory=Provenance)

    def write(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> Manifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def finish(
        self, path: Path, *, error: BaseException | None = None, at: datetime | None = None
    ) -> None:
        self.finished_at = at or utcnow()
        self.status = "failed" if error else "complete"
        self.error = f"{type(error).__name__}: {error}" if error else None
        self.write(path)


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=ROOT, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_provenance(model_hashes: dict[str, str | None] | None = None) -> Provenance:
    lock = ROOT / "uv.lock"
    status = _git("status", "--porcelain", "--untracked-files=no")
    return Provenance(
        git_sha=_git("rev-parse", "HEAD"),
        git_dirty=None if status is None else bool(status),
        uv_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
        model_hashes=model_hashes or {},
    )
