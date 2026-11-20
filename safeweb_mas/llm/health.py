"""Start-up health check for the local model server."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .client import Transport
from .config import LLMConfig


class HealthCheckError(RuntimeError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("LLM health check failed:\n- " + "\n- ".join(problems))


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


async def check_health(
    config: LLMConfig, transport: Transport, *, verify_hashes: bool = True
) -> None:
    """Raise :class:`HealthCheckError` listing every problem found; return quietly if healthy.

    Checks that the server is reachable, that it serves every model a role or the embedder uses,
    that it supports JSON-schema output, and (if the GGUF file is on this machine) that each model
    file matches its configured SHA-256.
    """
    problems: list[str] = []
    try:
        served = set(await transport.list_models())
    except Exception as exc:  # noqa: BLE001 - report any failure as unreachable
        raise HealthCheckError([f"server {config.server.base_url} unreachable: {exc}"]) from exc

    used = {p.model for p in config.roles.values()}
    if config.embedding:
        used.add(config.embedding.model)
    for key in sorted(used):
        spec = config.models[key]
        name = spec.served_name or key
        if name not in served:
            problems.append(f"model {key!r} (served as {name!r}) is not served")
        if verify_hashes and spec.sha256 and spec.file:
            path = Path(config.models_dir) / spec.file
            if path.exists():
                actual = file_sha256(path)
                if actual != spec.sha256:
                    problems.append(
                        f"model {key!r}: file {path} has sha256 {actual}, "
                        f"config expects {spec.sha256}"
                    )
    if not config.server.json_schema:
        problems.append(
            "server does not support response_format=json_schema; verdict-producing "
            "roles require constrained structured output"
        )
    if problems:
        raise HealthCheckError(problems)
