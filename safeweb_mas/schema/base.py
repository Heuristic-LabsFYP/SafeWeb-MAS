"""Base classes and shared field types for every SafeWeb-MAS schema."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

SCHEMA_VERSION = "1"
"""Current version of every persisted schema. Bump together with an upgrade function."""

SchemaVersion = Literal["1"]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UTCDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
"""A timezone-aware timestamp, normalised to UTC. Naive datetimes are rejected."""

JsonSchema = dict[str, JsonValue]
"""A JSON Schema fragment describing one parameter or return value."""

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def utcnow() -> datetime:
    """Current time as an aware UTC datetime."""
    return datetime.now(UTC)


def new_id() -> UUID:
    """A fresh random identifier."""
    return uuid4()


class FrozenModel(BaseModel):
    """Immutable, strict base for records that are persisted or exchanged between agents.

    ``extra="forbid"`` turns a misspelt or hallucinated field (for example from an LLM) into a
    validation error instead of silently dropped data.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        use_enum_values=False,
    )


class ArtifactRef(FrozenModel):
    """Reference to a large binary artefact stored on disk under ``runs/{run_id}/artifacts/``."""

    kind: Literal["screenshot", "dom", "har", "other"] = Field(
        description="What the artefact contains."
    )
    path: str = Field(description="Path relative to the run directory.")
    sha256: Sha256 = Field(description="SHA-256 of the artefact's bytes.")
    bytes: int = Field(ge=0, description="Size of the artefact in bytes.")


def walk_annotation(annotation: Any) -> list[Any]:
    """Flatten a type annotation into its component types (used by structural tests)."""
    from typing import get_args

    out = [annotation]
    for arg in get_args(annotation):
        out.extend(walk_annotation(arg))
    return out
