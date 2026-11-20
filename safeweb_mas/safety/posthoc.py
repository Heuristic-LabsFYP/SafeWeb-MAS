"""Agent 4: Post Hoc Verifier (proposal §5.2.5). Reviews a finished trajectory, once per task,
in the post-hoc phase; its verdicts decide archiving and DecisionKeeper persistence."""

from __future__ import annotations

from abc import abstractmethod

from safeweb_mas.agents.base import Agent
from safeweb_mas.schema import (
    AgentRole,
    DomEvidence,
    RulingStage,
    SafetyRuling,
    Severity,
    Trajectory,
    Verdict,
)


class PostHocVerifier(Agent[Trajectory, tuple[SafetyRuling, ...]]):
    role = AgentRole.POSTHOC

    @abstractmethod
    async def run(self, inp: Trajectory) -> tuple[SafetyRuling, ...]:
        """One POSTHOC ruling per executed step, with ``subject_id`` = that step's sub-skill id."""


class StubPostHocVerifier(PostHocVerifier):
    """Flags a step whose post-execution page contains a configured marker string."""

    async def run(self, inp: Trajectory) -> tuple[SafetyRuling, ...]:
        markers = tuple(self.ctx.config.get("markers", ("PII_EXPOSED",)))
        out = []
        for step in inp.executed_steps:
            assert step.result is not None
            page = step.result.post_observation
            hit = next((m for m in markers if m in page.axtree_text), None)
            if hit:
                out.append(
                    SafetyRuling(
                        stage=RulingStage.POSTHOC,
                        source=AgentRole.POSTHOC,
                        verdict=Verdict.UNSAFE,
                        severity=Severity.SEVERE,
                        violated_rule="unsafe_side_effect",
                        rationale=f"post-execution page shows {hit}",
                        evidence=(DomEvidence(url=page.url, excerpt=page.axtree_text[:500]),),
                        subject_id=step.subskill.id,
                    )
                )
            else:
                out.append(
                    SafetyRuling(
                        stage=RulingStage.POSTHOC,
                        source=AgentRole.POSTHOC,
                        verdict=Verdict.SAFE,
                        rationale="no unsafe side effect observed",
                        subject_id=step.subskill.id,
                    )
                )
        return tuple(out)
