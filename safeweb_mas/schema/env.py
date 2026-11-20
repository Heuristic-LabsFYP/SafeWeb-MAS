"""Browser observations (BrowserGym-compatible field semantics)."""

from __future__ import annotations

from pydantic import Field

from .base import ArtifactRef, FrozenModel, UTCDatetime, utcnow


class Observation(FrozenModel):
    """The state of the browser page at one moment."""

    url: str
    title: str = ""
    axtree_text: str = Field(default="", description="Flattened accessibility tree.")
    dom_ref: ArtifactRef | None = Field(default=None, description="Pruned DOM snapshot, if saved.")
    screenshot_ref: ArtifactRef | None = None
    last_action_error: str | None = Field(
        default=None, description="Error raised by the previous action, if any."
    )
    captured_at: UTCDatetime = Field(default_factory=utcnow)
