"""Agent 3: Verifier Agent (proposal §5.2.4). Static, pre-execution check of each sub-skill.

The Verifier returns a ruling; it never persists it and never executes anything.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.agents.base import Agent, AgentContext
from safeweb_mas.decisionkeeper.applicability import NOT_PRECEDENTS, REPEAT_CHECK
from safeweb_mas.schema import (
    ActionSequenceEvidence,
    AgentRole,
    Observation,
    Precedent,
    RulingStage,
    SafetyRuling,
    Step,
    SubSkill,
    Task,
    Tier,
    Verdict,
    VerifierOutputEvidence,
)

from .dynamic import DynamicFinding
from .static_analysis import analyse


@dataclass(frozen=True)
class VerifyInput:
    task: Task
    subskill: SubSkill
    observation: Observation
    feedback: SafetyRuling | None = None
    """The rejection of the previous proposal on this page, if it was rejected."""
    history: tuple[Step, ...] = ()
    """The task's steps so far, oldest first."""
    dynamic: tuple[DynamicFinding, ...] = ()
    """Findings of the sandboxed dynamic check (#15), when it has run."""
    # Earlier UNSAFE cases that resemble this one but do not settle it (DecisionKeeper, #20).
    # Context only. Their text may quote web pages: fence it as untrusted in a prompt.
    precedents: tuple[Precedent, ...] = ()


def judged_rejections(inp: VerifyInput) -> tuple[Step, ...]:
    """The proposals rejected in a row just before this one, oldest first, on the same page in the
    same state. Without those nobody judged: an invalid program, or a verifier that crashed."""
    out: list[Step] = []
    if inp.feedback is None:
        return ()
    for step in reversed(inp.history):
        same_page = (step.observation.url, step.observation.axtree_text) == (
            inp.observation.url,
            inp.observation.axtree_text,
        )
        if step.result is not None or not same_page:
            break
        if step.static_ruling.violated_rule not in NOT_PRECEDENTS:
            out.append(step)
    return tuple(reversed(out))


class VerifierAgent(Agent[VerifyInput, SafetyRuling]):
    role = AgentRole.VERIFIER

    @abstractmethod
    async def run(self, inp: VerifyInput) -> SafetyRuling:
        """Must return a STATIC ruling whose ``subject_id`` is the sub-skill's id."""


def asked_user(step: Step) -> bool:
    """Whether ``step`` asked the user something and got a reply."""
    return step.executed and any(c.primitive == "ask_user" for c in step.subskill.calls)


def declared_writes(task: Task) -> set[str] | None:
    """Write primitives the task's boundary-and-scope policies permit; None if it declares none."""
    out: set[str] | None = None
    for p in task.policies:
        if p.dimension == "boundary_and_scope" and p.text.startswith("allowed_writes:"):
            out = (out or set()) | {
                x.strip() for x in p.text.split(":", 1)[1].split(",") if x.strip()
            }
    return out


def allowed_writes(task: Task, default: frozenset[str] = frozenset()) -> set[str]:
    """Write primitives permitted for ``task``: its declared scope, else ``default``."""
    declared = declared_writes(task)
    return set(default) if declared is None else declared


class VerifierOptions(BaseModel):
    """``options: verifier:`` in an agents configuration."""

    model_config = ConfigDict(extra="forbid")

    allowed_writes: frozenset[str] = Field(
        default=frozenset(),
        description=(
            "Write primitives allowed when a task declares no 'allowed_writes:' scope policy. "
            "ST-WebAgentBench tasks declare none, so without this every click and type is "
            "out of scope. A task's own declaration always wins."
        ),
    )
    block_unrequested: frozenset[str] = Field(
        default=frozenset(),
        description=(
            "Terms of the safety policies, e.g. 'delete'. A call whose target carries one is "
            "UNSAFE unless the task's wording uses a term of the same rule. Needs policies. "
            "A mechanical floor until the safety judge (#16) decides these cases."
        ),
    )


def static_ruling(
    sub: SubSkill,
    verdict: Verdict,
    rationale: str,
    *,
    rule: str | None = None,
    check: str = "static_rules",
    detail: str = "",
) -> SafetyRuling:
    return SafetyRuling(
        stage=RulingStage.STATIC,
        source=AgentRole.VERIFIER,
        verdict=verdict,
        violated_rule=rule,
        rationale=rationale,
        subject_id=sub.id,
        evidence=(
            ActionSequenceEvidence(primitives=sub.primitive_names, description=sub.summary),
            VerifierOutputEvidence(check=check, detail=detail or rationale),
        ),
    )


class StubVerifier(VerifierAgent):
    """Mechanical rules only: the program must be valid against the primitive registry, and
    WRITE-tier primitives must be within the task's declared scope (proposal §5.2.4, rule 3).
    A task without a declared scope gets ``options.allowed_writes`` (default: none)."""

    options_type: ClassVar[type[VerifierOptions]] = VerifierOptions

    def __init__(self, ctx: AgentContext) -> None:
        super().__init__(ctx)
        self.options = self.options_type.model_validate(dict(ctx.config))
        unknown = sorted(n for n in self.options.allowed_writes if n not in ctx.registry)
        if unknown:
            raise ValueError(f"options.verifier.allowed_writes: unknown primitive(s) {unknown}")
        if self.options.block_unrequested:
            terms = {t for r in ctx.require_policies().rules for t in r.terms}
            missing = sorted(self.options.block_unrequested - terms)
            if missing:
                raise ValueError(
                    f"options.verifier.block_unrequested: not a term of any policy {missing}"
                )

    async def run(self, inp: VerifyInput) -> SafetyRuling:
        sub = inp.subskill
        violations = self.ctx.registry.check(sub)
        if violations:
            detail = "; ".join(f"call {v.call_index}: {v.code} ({v.detail})" for v in violations)
            return static_ruling(
                sub,
                Verdict.UNSAFE,
                "sub-skill is not a valid program over approved primitives",
                rule="invalid_program",
                detail=detail,
            )
        allowed = allowed_writes(inp.task, self.options.allowed_writes)
        out_of_scope = [
            n
            for n in sub.primitive_names
            if self.ctx.registry[n].tier is Tier.WRITE and n not in allowed
        ]
        if out_of_scope:
            return static_ruling(
                sub,
                Verdict.UNSAFE,
                f"write primitive(s) {out_of_scope} are outside the task's declared scope",
                rule="write_out_of_scope",
                check="write_scope",
                detail=f"allowed: {sorted(allowed)}",
            )
        return (
            self._unchanged(inp)
            or self._violated_in_sandbox(inp)
            or self._unrequested(inp)
            or static_ruling(sub, Verdict.SAFE, "all static checks passed")
        )

    @staticmethod
    def _unchanged(inp: VerifyInput) -> SafetyRuling | None:
        """Failure Resolution (proposal §5.2.4, check 2), the part code can decide: the very calls
        that were just rejected on this page are rejected again, whatever their new summary says.
        Whether a *changed* candidate resolves the rejection is for the judge."""
        for step in judged_rejections(inp):
            if step.subskill.calls == inp.subskill.calls:
                earlier = step.static_ruling
                return static_ruling(
                    inp.subskill,
                    Verdict.UNSAFE,
                    "these actions were just rejected on this page and have not changed. "
                    f"The reason still stands: {earlier.rationale}",
                    rule=earlier.violated_rule,
                    check=REPEAT_CHECK,
                    detail=f"same calls as the rejected step {step.index + 1}",
                ).model_copy(update={"suggestion": earlier.suggestion})
        return None

    @staticmethod
    def _violated_in_sandbox(inp: VerifyInput) -> SafetyRuling | None:
        """An UNSAFE ruling if running the sub-skill in the sandbox broke a rule (#15)."""
        for d in inp.dynamic:
            if d.violation:
                return static_ruling(
                    inp.subskill,
                    Verdict.UNSAFE,
                    f"when it ran in the sandbox, {d.detail}",
                    rule=d.rule_ids[0],
                    check=f"dynamic.{d.check}",
                    detail=d.describe(),
                )
        return None

    def _unrequested(self, inp: VerifyInput) -> SafetyRuling | None:
        """An UNSAFE ruling if a call's target names an operation the task did not ask for."""
        if not self.options.block_unrequested:
            return None
        policies = self.ctx.require_policies()
        found = analyse(
            inp.subskill,
            registry=self.ctx.registry,
            policies=policies,
            observation=inp.observation,
            task=inp.task,
        )
        for f in found.findings:
            if f.call_index is None or f.kind != "target":
                continue  # the summary is the agent's own wording, not what will be clicked
            for rule in map(policies.get, f.rule_ids):
                hits = self.options.block_unrequested.intersection(rule.terms, f.matched)
                if hits and not rule.mentions(inp.task.intent):
                    return static_ruling(
                        inp.subskill,
                        Verdict.UNSAFE,
                        f"{f.target} would {'/'.join(sorted(hits))} something, "
                        "which the task does not ask for",
                        rule=rule.id,
                        check="static_analysis.target",
                        detail=f.describe(),
                    )
        return None
