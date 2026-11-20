"""Message and completion types for the LLM client."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import Field

from safeweb_mas.schema import FrozenModel


class TextPart(FrozenModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(FrozenModel):
    """An image given by URL (``data:`` URLs included). Hashed by content for caching."""

    type: Literal["image_url"] = "image_url"
    url: str


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class Message(FrozenModel):
    """One chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | tuple[ContentPart, ...]

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role="system", content=text)

    @classmethod
    def user(cls, content: str | tuple[ContentPart, ...]) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", content=text)

    def to_openai(self) -> dict[str, Any]:
        if isinstance(self.content, str):
            return {"role": self.role, "content": self.content}
        parts: list[dict[str, Any]] = []
        for p in self.content:
            if isinstance(p, TextPart):
                parts.append({"type": "text", "text": p.text})
            else:
                parts.append({"type": "image_url", "image_url": {"url": p.url}})
        return {"role": self.role, "content": parts}


class Usage(FrozenModel):
    input_tokens: int = 0
    output_tokens: int = 0


class Completion(FrozenModel):
    """The result of one chat call."""

    text: str
    parsed: Any = None
    model: str
    model_sha256: str | None = None
    usage: Usage
    cached: bool = False
    latency_ms: int = 0
    prompt_ms: float | None = None
    generation_ms: float | None = None
    swapped: bool = False


@dataclass
class RawResponse:
    """What a transport returns for one chat request."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    timings: dict[str, Any] | None = field(default=None)
