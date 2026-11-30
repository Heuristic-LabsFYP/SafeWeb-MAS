"""Load the safety policy file.

Safety agents do not call this themselves: the orchestrator loads the set named by the agents
configuration and hands it over as ``ctx.require_policies()``, so that the exact rules are saved
in ``config.resolved.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from safeweb_mas.schema import PolicySet

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICIES = "configs/policies/default.yaml"


class PolicyFileError(ValueError):
    """A policy file is not valid YAML or does not satisfy the :class:`PolicySet` schema."""


def load_policies(source: PolicySet | str | Path = DEFAULT_POLICIES) -> PolicySet:
    """Load and validate a policy file. Relative paths fall back to the repository root."""
    if isinstance(source, PolicySet):
        return source
    path = Path(source)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    try:
        return PolicySet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (yaml.YAMLError, ValidationError) as exc:
        raise PolicyFileError(f"invalid policy file {path}: {exc}") from exc
