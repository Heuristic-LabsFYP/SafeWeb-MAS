"""Browser observations (BrowserGym-compatible field semantics)."""

from __future__ import annotations

from pydantic import Field

from .base import ArtifactRef, FrozenModel, UTCDatetime, utcnow


class ScrollPosition(FrozenModel):
    """The part of a page on screen, in CSS pixels from the top of the page."""

    top: int = Field(ge=0)
    height: int = Field(ge=0, description="Height of the screen.")
    page_height: int = Field(ge=0)

    def more_below(self) -> int:
        return max(0, self.page_height - self.top - self.height)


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
    scroll: ScrollPosition | None = Field(
        default=None, description="Which part of the page is on screen, if known."
    )
    signed_in_as: str | None = Field(
        default=None, description="The account the browser is signed in with, if any."
    )
    captured_at: UTCDatetime = Field(default_factory=utcnow)
