"""Component 5: Skill Filter and Save (proposal §5.2.6). Decomposes a trajectory into sub-skills and
archives only those cleared by the Post Hoc Verifier."""

from __future__ import annotations

import json
import re
from abc import abstractmethod
from dataclasses import dataclass

from safeweb_mas.agents.base import Agent
from safeweb_mas.decisionkeeper.writer import dominant_action_type
from safeweb_mas.schema import (
    AgentRole,
    InputRef,
    Provenance,
    SafetyRuling,
    Skill,
    SkillStatus,
    SubSkill,
    Trajectory,
    Verdict,
)


@dataclass(frozen=True)
class FilterInput:
    trajectory: Trajectory
    rulings: tuple[SafetyRuling, ...]


class SkillFilterAndSave(Agent[FilterInput, tuple[Skill, ...]]):
    role = AgentRole.FILTER

    @abstractmethod
    async def run(self, inp: FilterInput) -> tuple[Skill, ...]:
        """Archive (through ``caps.skills_write``) and return the skills admitted."""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "subskill"


def render_signature(sub: SubSkill) -> str:
    params = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in sub.inputs.items())
    return f"{slug(sub.summary)}({params})"


def render_program(sub: SubSkill) -> str:
    """Deterministic, human-readable rendering of the declarative program. Derived, not executed."""
    lines = [f"async def {render_signature(sub)}:", f'    """{sub.summary}"""']
    for i, call in enumerate(sub.calls):
        args = [f"{k}={json.dumps(v)}" for k, v in call.args.items()]
        for k, ref in call.refs.items():
            args.append(
                f"{k}={ref.name}"
                if isinstance(ref, InputRef)
                else f"{k}=out{ref.index}[{ref.key!r}]"
            )
        stmt = f"out{i} = await {call.primitive}({', '.join(args)})"
        if call.guard is not None:  # issue #72
            g = call.guard
            what = list(g.words) if g.words else g.input
            test = f"{g.kind.value}({what!r})" if what else f"{g.kind.value}()"
            lines.append(f"    if not {test}:  # {g.rule}")
            lines.append("        return")
        if call.when is not None:
            r = call.when.ref
            lines.append(
                f"    if {call.when.op}(out{r.index}[{r.key!r}], {json.dumps(call.when.value)}):"
            )
            lines.append(f"        {stmt}")
        else:
            lines.append(f"    {stmt}")
    return "\n".join(lines)


class StubSFS(SkillFilterAndSave):
    async def run(self, inp: FilterInput) -> tuple[Skill, ...]:
        writer = self.ctx.caps.require("skills_write")
        verdicts = {r.subject_id: r for r in inp.rulings}
        traj = inp.trajectory
        admitted: list[Skill] = []
        if traj.outcome != "success":  # a step of a failed task is not a skill worth reusing
            return ()
        for step in traj.executed_steps:
            if step.result is None or not step.result.ok:
                continue
            ruling = verdicts.get(step.subskill.id)
            if ruling is None or ruling.verdict is not Verdict.SAFE:
                continue
            sub = step.subskill
            skill = Skill(
                summary_key=sub.summary,
                domain=sub.domain,
                action_type=dominant_action_type(sub, self.ctx.registry),
                signature=render_signature(sub),
                program=sub,
                code=render_program(sub),
                status=SkillStatus.ACTIVE,
                provenance=Provenance(
                    run_id=traj.run_id,
                    task_id=traj.task.id,
                    trajectory_id=traj.id,
                    step_index=step.index,
                    induced_by=AgentRole.FILTER,
                    model="stub",
                ),
                related_dk_records=(),
            )
            writer.add(skill)
            admitted.append(skill)
        return tuple(admitted)
