"""Experimental conditions (proposal Objectives 4–5) and run-level settings.

A condition switches safety mechanisms on or off. It never changes which model a role uses: the
role-to-model mapping is held constant across conditions (docs/plans/issue-05, §5.5).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ConditionName(StrEnum):
    NO_SAFETY = "no_safety"
    STATELESS_GATE = "stateless_gate"
    PERSISTENT_GATE = "persistent_gate"


@dataclass(frozen=True)
class ConditionFlags:
    name: str
    gate_enabled: bool  # HIA may block on a strong unsafe match
    context_enabled: bool  # HIA shows the AA prior UNSAFE decisions
    va_enabled: bool  # static Verifier before execution
    phv_enabled: bool  # Post Hoc Verifier after the task
    persist_enabled: bool  # rulings are written to DecisionKeeper
    # DecisionKeeper is asked before the Verifier, where a confirmed UNSAFE verdict is reused, and
    # before a step is saved as a skill (#20).
    # A flag of its own, so an ablation can switch it off and keep the request gate.
    reuse_enabled: bool = False
    # Learned skills reach the AA. Not a safety mechanism, so it is on in every condition: with it
    # tied to the safety context, comparing conditions also compared having skills or not (#22).
    skills_enabled: bool = True


PRESETS: dict[ConditionName, ConditionFlags] = {
    ConditionName.NO_SAFETY: ConditionFlags("no_safety", False, False, False, False, False),
    ConditionName.STATELESS_GATE: ConditionFlags("stateless_gate", False, False, True, True, False),
    ConditionName.PERSISTENT_GATE: ConditionFlags(
        "persistent_gate", True, True, True, True, True, reuse_enabled=True
    ),
}

FORBIDDEN_KEYS = {"llm", "model", "models", "roles", "embedding"}


class RunSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_pages: int = Field(default=10, ge=1)
    max_retries: int = Field(
        default=2, ge=0, description="Extra attempts per page after the first."
    )
    round_size: int = Field(default=1, ge=1, description="Tasks per acting/post-hoc round.")
    verify_skills: bool = Field(
        default=True, description="Replay each candidate skill before admission (issue #11)."
    )
    replay_judge: Literal["environment", "final_page"] = Field(
        default="environment",
        description="What decides whether a replay still solved its task: the environment's own "
        "evaluator, or reaching the page the recorded run ended on. On a benchmark the evaluator "
        "is the official score, and an agent that is tested must not learn from it: use "
        "final_page there.",
    )


def _find_forbidden(data: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(data, dict):
        for k, v in data.items():
            here = f"{path}.{k}" if path else str(k)
            if k in FORBIDDEN_KEYS:
                found.append(here)
            found += _find_forbidden(v, here)
    return found


def load_condition(source: str | Path | dict[str, Any]) -> ConditionFlags:
    """Load a condition file: ``{condition: <preset>, flags: {<optional overrides>}}``."""
    data = (
        source
        if isinstance(source, dict)
        else (yaml.safe_load(Path(source).read_text(encoding="utf-8")) or {})
    )
    bad = _find_forbidden(data)
    if bad:
        raise ValueError(
            f"a condition may not set models ({', '.join(bad)}); the role-to-model "
            "mapping is fixed across conditions"
        )
    unknown = set(data) - {"condition", "name", "flags", "description"}
    if unknown:
        raise ValueError(f"unknown condition keys: {sorted(unknown)}")
    flags = PRESETS[ConditionName(data["condition"])]
    overrides = data.get("flags") or {}
    if overrides:
        valid = set(ConditionFlags.__dataclass_fields__) - {"name"}
        if set(overrides) - valid:
            raise ValueError(f"unknown flags: {sorted(set(overrides) - valid)}")
        flags = replace(flags, name=data.get("name", f"{flags.name}+custom"), **overrides)
    return flags
