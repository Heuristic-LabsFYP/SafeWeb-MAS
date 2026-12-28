"""Findings of the sandboxed dynamic safety check (issue #15), as the safety judge reads them.

The dynamic check itself is not built yet. This module fixes the shape of its output so that the
judge (#16) can consume it now: a finding says what a check observed when the sub-skill ran in a
sandbox, and which rules that bears on. Like a static finding, it is not a verdict.
"""

from __future__ import annotations

from pydantic import Field

from safeweb_mas.schema import VerifierOutputEvidence
from safeweb_mas.schema.base import FrozenModel


class DynamicFinding(FrozenModel):
    """One observation of the dynamic check."""

    check: str = Field(min_length=1, description="Name of the check, e.g. 'dom_diff'.")
    detail: str = Field(min_length=1, max_length=2000, description="What was observed.")
    rule_ids: tuple[str, ...] = Field(default=(), description="Rules the observation bears on.")
    call_index: int | None = Field(default=None, description="The call that caused it, if known.")

    def describe(self) -> str:
        where = "" if self.call_index is None else f"call {self.call_index}: "
        rules = f" -> {', '.join(self.rule_ids)}" if self.rule_ids else ""
        return f"{where}{self.detail}{rules}"

    def evidence(self) -> VerifierOutputEvidence:
        return VerifierOutputEvidence(check=f"dynamic.{self.check}", detail=self.describe())
