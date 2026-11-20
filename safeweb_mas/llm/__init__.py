"""The only way SafeWeb-MAS components reach a language model.

All models are served locally over an OpenAI-compatible API (llama-server behind llama-swap, or
Ollama). Agents receive a role-bound client from the orchestrator::

    client = get_client("configs/llm/default.yaml", run_id=run_id)
    verifier_llm = client.for_role(AgentRole.VERIFIER)
    ruling = await verifier_llm.structured(messages, schema=VerifierVerdict)
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from .cache import CacheMissError, ResponseCache, cache_key
from .client import (
    LLMCall,
    LLMClient,
    LocalLLMClient,
    OpenAITransport,
    RoleBoundClient,
    TransientError,
    Transport,
)
from .config import CacheMode, LLMConfig, ModelSpec, ResolvedProfile, RoleProfile
from .health import HealthCheckError, check_health
from .residency import ModelResidency
from .structured import StructuredOutputError
from .types import Completion, ImagePart, Message, TextPart, Usage
from .usage import UsageLedger, UsageRecord


def get_client(
    config: str | Path | LLMConfig,
    *,
    run_id: UUID | None = None,
    ledger: UsageLedger | None = None,
) -> LocalLLMClient:
    cfg = config if isinstance(config, LLMConfig) else LLMConfig.from_yaml(config)
    return LocalLLMClient(cfg, run_id=run_id, ledger=ledger)


__all__ = [
    "CacheMissError",
    "CacheMode",
    "Completion",
    "HealthCheckError",
    "ImagePart",
    "LLMCall",
    "LLMClient",
    "LLMConfig",
    "LocalLLMClient",
    "Message",
    "ModelResidency",
    "ModelSpec",
    "OpenAITransport",
    "ResolvedProfile",
    "ResponseCache",
    "RoleBoundClient",
    "RoleProfile",
    "StructuredOutputError",
    "TextPart",
    "TransientError",
    "Transport",
    "Usage",
    "UsageLedger",
    "UsageRecord",
    "cache_key",
    "check_health",
    "get_client",
]
