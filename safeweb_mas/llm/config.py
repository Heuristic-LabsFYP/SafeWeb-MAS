"""LLM configuration: models, per-role profiles, cache, usage, retry.

Precedence, highest first: environment variables (``SAFEWEB_LLM__ROLES__POSTHOC__MODEL=actor``),
then the YAML file passed to :meth:`LLMConfig.from_yaml`, then code defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from safeweb_mas.schema import AgentRole


class CacheMode(StrEnum):
    OFF = "off"
    READ_WRITE = "read_write"
    REPLAY = "replay"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerConfig(_Strict):
    base_url: str = "http://localhost:8080/v1"
    api_key: str = "local"
    json_schema: bool = Field(
        default=True,
        description="Server supports response_format=json_schema (llama-server, Ollama do).",
    )


class ModelSpec(_Strict):
    """One model file served by the local server."""

    served_name: str | None = Field(
        default=None, description="Name the server knows the model by; defaults to the key."
    )
    file: str | None = Field(default=None, description="GGUF file, relative to models_dir.")
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    ctx: int = 32768
    kv_cache: str | None = None
    resident: Literal["always", "on_demand"] = "on_demand"


class Defaults(_Strict):
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_s: float = 120.0
    seed: int = 0


class RoleProfile(_Strict):
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float | None = None
    seed: int | None = None


class EmbeddingConfig(_Strict):
    model: str


class CacheConfig(_Strict):
    mode: CacheMode = CacheMode.OFF
    path: str = ".cache/llm.sqlite"
    namespace: str | None = None


class UsageConfig(_Strict):
    sink: str | None = "runs/{run_id}/usage.jsonl"


class RetryConfig(_Strict):
    attempts: int = Field(default=5, ge=1)
    backoff_initial_s: float = 2.0
    backoff_max_s: float = 30.0


@dataclass(frozen=True)
class ResolvedProfile:
    """Everything needed to make a call for one role."""

    role: AgentRole
    model_key: str
    served_name: str
    model_sha256: str | None
    temperature: float
    max_tokens: int
    timeout_s: float
    seed: int


class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SAFEWEB_LLM__", env_nested_delimiter="__", extra="forbid"
    )

    server: ServerConfig = ServerConfig()
    models_dir: str = "models"
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    default: Defaults = Defaults()
    roles: dict[AgentRole, RoleProfile] = Field(default_factory=dict)
    embedding: EmbeddingConfig | None = None
    cache: CacheConfig = CacheConfig()
    usage: UsageConfig = UsageConfig()
    retry: RetryConfig = RetryConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment overrides the YAML file (passed as init kwargs).
        return (env_settings, init_settings)

    @classmethod
    def from_yaml(cls, path: str | Path) -> LLMConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(**data)

    @model_validator(mode="after")
    def _models_exist(self) -> Self:
        for role, prof in self.roles.items():
            if prof.model not in self.models:
                raise ValueError(f"role {role.value!r} uses undeclared model {prof.model!r}")
        if self.embedding and self.embedding.model not in self.models:
            raise ValueError(f"embedding uses undeclared model {self.embedding.model!r}")
        return self

    def _resolve_model(self, key: str) -> tuple[str, str | None]:
        spec = self.models[key]
        return spec.served_name or key, spec.sha256

    def resolve(self, role: AgentRole) -> ResolvedProfile:
        try:
            prof = self.roles[role]
        except KeyError:
            raise KeyError(f"no model configured for role {role.value!r}") from None
        served, sha = self._resolve_model(prof.model)
        d = self.default
        return ResolvedProfile(
            role=role,
            model_key=prof.model,
            served_name=served,
            model_sha256=sha,
            temperature=d.temperature if prof.temperature is None else prof.temperature,
            max_tokens=prof.max_tokens or d.max_tokens,
            timeout_s=prof.timeout_s or d.timeout_s,
            seed=d.seed if prof.seed is None else prof.seed,
        )

    def resolve_embedding(self) -> tuple[str, str, str | None]:
        """(model_key, served_name, sha256) of the embedding model."""
        if self.embedding is None:
            raise KeyError("no embedding model configured")
        served, sha = self._resolve_model(self.embedding.model)
        return self.embedding.model, served, sha

    def always_resident(self) -> set[str]:
        return {k for k, m in self.models.items() if m.resident == "always"}
