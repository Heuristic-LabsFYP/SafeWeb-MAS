"""Network-free test doubles. ``FakeLLMClient`` runs the real client logic over a scripted wire."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from safeweb_mas.schema import AgentRole

from .client import LocalLLMClient
from .config import (
    CacheConfig,
    CacheMode,
    EmbeddingConfig,
    LLMConfig,
    ModelSpec,
    RetryConfig,
    RoleProfile,
    UsageConfig,
)
from .types import RawResponse
from .usage import UsageLedger

type Scripted = str | BaseModel | dict[str, Any] | Exception | RawResponse
type Responder = Callable[[dict[str, Any]], Scripted]


def fake_config(**overrides: Any) -> LLMConfig:
    """Every role and the embedder on one fake model; cache off; instant retries."""
    data: dict[str, Any] = dict(
        models={"fake": ModelSpec()},
        roles={r: RoleProfile(model="fake") for r in AgentRole},
        embedding=EmbeddingConfig(model="fake"),
        cache=CacheConfig(mode=CacheMode.OFF),
        usage=UsageConfig(sink=None),
        retry=RetryConfig(attempts=3, backoff_initial_s=0, backoff_max_s=0),
    )
    data.update(overrides)
    return LLMConfig(**data)


class ScriptedTransport:
    """Returns scripted responses in order (or from a responder function) and records requests."""

    def __init__(
        self,
        script: Iterable[Scripted] | Responder = (),
        *,
        default: Scripted | None = "ok",
        served: Iterable[str] = ("fake",),
    ) -> None:
        self._responder = script if callable(script) else None
        self._queue = [] if callable(script) else list(script)
        self.default = default
        self.served = list(served)
        self.requests: list[dict[str, Any]] = []
        self.embed_requests: list[tuple[str, list[str]]] = []

    def _next(self, request: dict[str, Any]) -> Scripted:
        if self._responder is not None:
            return self._responder(request)
        if self._queue:
            return self._queue.pop(0)
        if self.default is None:
            raise AssertionError(f"unscripted LLM call: {request['messages'][-1]}")
        return self.default

    async def chat(self, request: dict[str, Any]) -> RawResponse:
        self.requests.append(request)
        item = self._next(request)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, RawResponse):
            return item
        if isinstance(item, BaseModel):
            text = item.model_dump_json()
        elif isinstance(item, dict):
            text = json.dumps(item)
        else:
            text = item
        words = sum(len(str(m.get("content", "")).split()) for m in request["messages"])
        return RawResponse(text=text, input_tokens=words, output_tokens=len(text.split()))

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        self.embed_requests.append((model, list(texts)))
        return [deterministic_vector(t) for t in texts]

    async def list_models(self) -> list[str]:
        return list(self.served)


def deterministic_vector(text: str, dim: int = 16) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [b / 255.0 for b in digest[:dim]]


class FakeLLMClient(LocalLLMClient):
    """A :class:`LocalLLMClient` wired to a :class:`ScriptedTransport`."""

    def __init__(
        self,
        script: Iterable[Scripted] | Responder = (),
        *,
        default: Scripted | None = "ok",
        config: LLMConfig | None = None,
        run_id: UUID | None = None,
        ledger: UsageLedger | None = None,
    ) -> None:
        self.wire = ScriptedTransport(script, default=default)
        super().__init__(config or fake_config(), transport=self.wire, run_id=run_id, ledger=ledger)
