"""The single entry point through which agents reach a language model."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from safeweb_mas.schema import AgentRole, new_id

from .cache import ResponseCache, cache_key
from .config import CacheMode, LLMConfig, ResolvedProfile
from .residency import ModelResidency
from .structured import StructuredOutputError, repair_prompt, response_format_for, schema_hash
from .types import Completion, Message, RawResponse, Usage
from .usage import UsageLedger, UsageRecord

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMCall:
    """One chat call as seen by tracing hooks: what the role was asked and what it answered."""

    role: AgentRole
    purpose: str | None
    messages: list[dict[str, Any]]
    response: str
    schema_name: str | None
    usage: UsageRecord


class TransientError(RuntimeError):
    """A failure worth retrying: connection refused, timeout, or a 5xx from the server."""


class Transport(Protocol):
    """Wire protocol to an OpenAI-compatible server. Swappable for tests."""

    async def chat(self, request: dict[str, Any]) -> RawResponse: ...

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]: ...

    async def list_models(self) -> list[str]: ...


class OpenAITransport:
    """Talks to llama-server / llama-swap / Ollama / vLLM through the OpenAI SDK."""

    def __init__(self, base_url: str, api_key: str = "local") -> None:
        import openai

        self._openai = openai
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    def _transient(self, exc: Exception) -> bool:
        o = self._openai
        return isinstance(
            exc, o.APIConnectionError | o.APITimeoutError | o.InternalServerError | o.RateLimitError
        )

    async def chat(self, request: dict[str, Any]) -> RawResponse:
        try:
            resp = await self._client.chat.completions.create(**request)
        except Exception as exc:
            if self._transient(exc):
                raise TransientError(str(exc)) from exc
            raise
        usage = resp.usage
        timings = (resp.model_extra or {}).get("timings")
        return RawResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            timings=timings if isinstance(timings, dict) else None,
        )

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        try:
            resp = await self._client.embeddings.create(model=model, input=texts)
        except Exception as exc:
            if self._transient(exc):
                raise TransientError(str(exc)) from exc
            raise
        return [list(d.embedding) for d in resp.data]

    async def list_models(self) -> list[str]:
        try:
            page = await self._client.models.list()
        except Exception as exc:
            if self._transient(exc):
                raise TransientError(str(exc)) from exc
            raise
        return [m.id for m in page.data]


@runtime_checkable
class LLMClient(Protocol):
    async def chat(
        self,
        messages: Sequence[Message],
        *,
        role: AgentRole,
        purpose: str | None = None,
        **overrides: Any,
    ) -> Completion: ...

    async def structured(
        self,
        messages: Sequence[Message],
        *,
        schema: type[T],
        role: AgentRole,
        max_repairs: int = 2,
        purpose: str | None = None,
        **overrides: Any,
    ) -> T: ...

    async def embed(self, texts: Sequence[str], *, role: AgentRole) -> list[list[float]]: ...

    def for_role(self, role: AgentRole) -> RoleBoundClient: ...


class RoleBoundClient:
    """A client with its role fixed. Each agent receives only its own (see #5)."""

    def __init__(self, client: LLMClient, role: AgentRole) -> None:
        self._client = client
        self.role = role

    async def chat(self, messages: Sequence[Message], **kw: Any) -> Completion:
        return await self._client.chat(messages, role=self.role, **kw)

    async def structured(self, messages: Sequence[Message], *, schema: type[T], **kw: Any) -> T:
        return await self._client.structured(messages, schema=schema, role=self.role, **kw)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._client.embed(texts, role=self.role)

    @property
    def model_key(self) -> str | None:
        cfg = getattr(self._client, "config", None)
        if cfg is None or self.role not in cfg.roles:
            return None
        return cfg.roles[self.role].model


class LocalLLMClient:
    """LLM client for locally served open-weight models.

    Adds, around a :class:`Transport`: per-role profiles, constrained structured output with a
    repair loop, a response cache, retries on transient errors, model-residency tracking, and a
    usage ledger.
    """

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: Transport | None = None,
        run_id: UUID | None = None,
        ledger: UsageLedger | None = None,
        cache: ResponseCache | None = None,
        residency: ModelResidency | None = None,
    ) -> None:
        self.config = config
        self.transport = transport or OpenAITransport(config.server.base_url, config.server.api_key)
        self.run_id = run_id or new_id()
        if ledger is None:
            sink = config.usage.sink.format(run_id=self.run_id) if config.usage.sink else None
            ledger = UsageLedger(self.run_id, sink)
        self.ledger = ledger
        self.cache = cache or ResponseCache(config.cache.path, config.cache.mode)
        self.residency = residency or ModelResidency(config.always_resident())
        self._call_hooks: list[Callable[[LLMCall], None]] = []

    # -- public API ---------------------------------------------------------------------------

    def on_call(self, hook: Callable[[LLMCall], None]) -> None:
        """Register a callback receiving every chat call's messages and response (tracing, #6)."""
        self._call_hooks.append(hook)

    def for_role(self, role: AgentRole) -> RoleBoundClient:
        self.config.resolve(role)  # fail fast on an unconfigured role
        return RoleBoundClient(self, role)

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        role: AgentRole,
        purpose: str | None = None,
        **overrides: Any,
    ) -> Completion:
        profile = self._profile(role, overrides)
        return await self._complete(list(messages), profile, None, purpose, 0)

    async def structured(
        self,
        messages: Sequence[Message],
        *,
        schema: type[T],
        role: AgentRole,
        max_repairs: int = 2,
        purpose: str | None = None,
        **overrides: Any,
    ) -> T:
        profile = self._profile(role, overrides)
        convo = list(messages)
        raw_texts: list[str] = []
        errors: list[str] = []
        for attempt in range(max_repairs + 1):
            comp = await self._complete(convo, profile, schema, purpose, attempt)
            raw_texts.append(comp.text)
            try:
                return schema.model_validate_json(comp.text)
            except ValidationError as exc:
                errors.append(str(exc))
                convo = [
                    *convo,
                    Message.assistant(comp.text),
                    Message.user(repair_prompt(str(exc))),
                ]
        raise StructuredOutputError(schema, raw_texts, errors)

    async def embed(self, texts: Sequence[str], *, role: AgentRole) -> list[list[float]]:
        key_name, served, sha = self.config.resolve_embedding()
        key = cache_key(
            kind="embed",
            model=sha or served,
            texts=list(texts),
            namespace=self.config.cache.namespace,
        )
        hit = self.cache.get(key)
        if hit is not None:
            self._record(role, served, sha, kind="embed", cached=True)
            return hit["vectors"]
        swapped = self.residency.note(key_name)
        start = time.perf_counter()
        vectors = await self._retrying(lambda: self.transport.embed(served, list(texts)))
        latency = int((time.perf_counter() - start) * 1000)
        self.cache.put(key, {"vectors": vectors})
        self._record(
            role,
            served,
            sha,
            kind="embed",
            latency_ms=latency,
            swapped=swapped,
            input_tokens=sum(len(t.split()) for t in texts),
        )
        return vectors

    # -- internals ----------------------------------------------------------------------------

    def _profile(self, role: AgentRole, overrides: dict[str, Any]) -> ResolvedProfile:
        p = self.config.resolve(role)
        allowed = {"temperature", "max_tokens", "timeout_s", "seed"}
        unknown = set(overrides) - allowed
        if unknown:
            raise TypeError(f"unknown override(s): {sorted(unknown)}")
        if not overrides:
            return p
        return ResolvedProfile(**{**p.__dict__, **overrides})

    async def _retrying(self, fn):
        r = self.config.retry
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(r.attempts),
            wait=wait_exponential(multiplier=r.backoff_initial_s, max=r.backoff_max_s),
            retry=retry_if_exception_type(TransientError),
            reraise=True,
        ):
            with attempt:
                return await fn()
        raise AssertionError("unreachable")  # pragma: no cover

    async def _complete(
        self,
        messages: list[Message],
        profile: ResolvedProfile,
        schema: type[BaseModel] | None,
        purpose: str | None,
        repair_attempt: int,
    ) -> Completion:
        wire_messages = [m.to_openai() for m in messages]
        key = cache_key(
            kind="chat",
            model=profile.model_sha256 or profile.served_name,
            messages=wire_messages,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            seed=profile.seed,
            schema=schema_hash(schema),
            namespace=self.config.cache.namespace,
        )
        hit = self.cache.get(key)
        if hit is not None:
            comp = Completion(
                text=hit["text"],
                model=profile.served_name,
                model_sha256=profile.model_sha256,
                usage=Usage(input_tokens=hit["input_tokens"], output_tokens=hit["output_tokens"]),
                cached=True,
            )
            rec = self._record(
                profile.role,
                profile.served_name,
                profile.model_sha256,
                cached=True,
                input_tokens=comp.usage.input_tokens,
                output_tokens=comp.usage.output_tokens,
                repair_attempt=repair_attempt,
                purpose=purpose,
            )
            self._emit(profile.role, purpose, wire_messages, comp.text, schema, rec)
            return comp

        request: dict[str, Any] = {
            "model": profile.served_name,
            "messages": wire_messages,
            "temperature": profile.temperature,
            "max_tokens": profile.max_tokens,
            "seed": profile.seed,
            "timeout": profile.timeout_s,
        }
        if schema is not None:
            request["response_format"] = response_format_for(schema)

        swapped = self.residency.note(profile.model_key)
        start = time.perf_counter()
        raw = await self._retrying(lambda: self.transport.chat(request))
        latency = int((time.perf_counter() - start) * 1000)
        prompt_ms = generation_ms = None
        if raw.timings:
            prompt_ms = raw.timings.get("prompt_ms")
            generation_ms = raw.timings.get("predicted_ms")
        swap_ms = (
            ModelResidency.estimate_swap_ms(latency, prompt_ms, generation_ms) if swapped else None
        )

        self.cache.put(
            key,
            {
                "text": raw.text,
                "input_tokens": raw.input_tokens,
                "output_tokens": raw.output_tokens,
            },
        )
        rec = self._record(
            profile.role,
            profile.served_name,
            profile.model_sha256,
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            latency_ms=latency,
            prompt_ms=prompt_ms,
            generation_ms=generation_ms,
            swapped=swapped,
            swap_ms=swap_ms,
            repair_attempt=repair_attempt,
            purpose=purpose,
        )
        self._emit(profile.role, purpose, wire_messages, raw.text, schema, rec)
        return Completion(
            text=raw.text,
            model=profile.served_name,
            model_sha256=profile.model_sha256,
            usage=Usage(input_tokens=raw.input_tokens, output_tokens=raw.output_tokens),
            latency_ms=latency,
            prompt_ms=prompt_ms,
            generation_ms=generation_ms,
            swapped=swapped,
        )

    def _record(self, role: AgentRole, model: str, sha: str | None, **fields: Any) -> UsageRecord:
        rec = UsageRecord(run_id=self.run_id, role=role, model=model, model_sha256=sha, **fields)
        self.ledger.record(rec)
        return rec

    def _emit(
        self,
        role: AgentRole,
        purpose: str | None,
        messages: list[dict[str, Any]],
        response: str,
        schema: type[BaseModel] | None,
        usage: UsageRecord,
    ) -> None:
        if not self._call_hooks:
            return
        call = LLMCall(
            role=role,
            purpose=purpose,
            messages=messages,
            response=response,
            schema_name=schema.__name__ if schema else None,
            usage=usage,
        )
        for hook in self._call_hooks:
            hook(call)

    def close(self) -> None:
        self.cache.close()


__all__ = [
    "CacheMode",
    "LLMCall",
    "LLMClient",
    "LocalLLMClient",
    "OpenAITransport",
    "RoleBoundClient",
    "StructuredOutputError",
    "TransientError",
    "Transport",
]
