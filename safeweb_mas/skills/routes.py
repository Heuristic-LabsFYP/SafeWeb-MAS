"""Routes: what a finished task teaches about the way through the application.

An induced skill (:mod:`.induction`) covers one page and keeps the page's element ids, which change
from page to page. A route covers a whole task and names each element by its role and label
("link 'Members'"). The Acting Agent reads it as a worked example of a similar task and does its
own steps, so every one of them is still verified; a route is never executed.

Routes are ordinary :class:`~safeweb_mas.schema.Skill` entries. They pass the Post Hoc Verifier,
and the skill library stores, deduplicates, promotes and selects them like any other skill.
No model is involved in writing them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from safeweb_mas.agents.acting_prompt import element, shorten
from safeweb_mas.agents.base import AgentContext
from safeweb_mas.agents.page_memory import page_of
from safeweb_mas.decisionkeeper.writer import dominant_action_type
from safeweb_mas.schema import (
    ROUTE_PREFIX,
    AgentRole,
    PrimitiveCall,
    Provenance,
    Skill,
    SkillStatus,
    Step,
    SubSkill,
    Trajectory,
    Verdict,
)

from .filter_save import FilterInput, SkillFilterAndSave, slug
from .induction import clean_trajectory

NAVIGATION = frozenset({"goto", "go_back"})
MIN_VALUE = 3  # a shorter text would be replaced inside ordinary words


class RouteOptions(BaseModel):
    """``options: filter:`` in an agents configuration that uses :class:`RouteSFS`."""

    model_config = ConfigDict(extra="forbid")

    learn: bool = Field(
        default=True, description="Save routes. Off while testing, so that no test task teaches."
    )
    max_steps: int = Field(default=25, ge=1, description="A longer route is not worth following.")


def target(tree: str, bid: object) -> str | None:
    """The element as a person would name it, or None if it has no name of its own.

    A label element often has none; the text directly inside it is used then."""
    found = element(tree, bid)
    if found is None:
        return None
    role, label = found
    if not label:
        lines = tree.splitlines()
        at = next((i for i, x in enumerate(lines) if x.lstrip().startswith(f"[{bid}] ")), None)
        inside = lines[at + 1] if at is not None and at + 1 < len(lines) else ""
        m = re.match(r"^\s*StaticText '(.+)'\s*$", inside)
        label = m.group(1) if m else ""
    return f"{role} '{shorten(label, 80)}'" if label else None


def _is_navigation(step: Step) -> bool:
    """The step only opened another page: links and addresses, nothing entered or submitted."""
    if step.result is None or page_of(step.result.post_observation.url) == page_of(
        step.observation.url
    ):
        return False
    for c in step.subskill.calls:
        found = element(step.observation.axtree_text, c.args.get("bid"))
        if c.primitive not in NAVIGATION and not (
            c.primitive == "click" and found is not None and found[0] == "link"
        ):
            return False
    return True


def without_detours(steps: Sequence[Step]) -> list[Step]:
    """Leave out visits to other pages that led back to where they began."""
    kept: list[Step] = []
    for step in steps:
        here = page_of(step.observation.url)
        for i, earlier in enumerate(kept):
            if page_of(earlier.observation.url) == here and all(map(_is_navigation, kept[i:])):
                del kept[i:]
                break
        kept.append(step)
    return kept


def _values(steps: Sequence[Step], intent: str) -> list[str]:
    """What was entered and stands in the task: the parts that differ in the next task."""
    out: dict[str, None] = {}
    for step in steps:
        for c in step.subskill.calls:
            for key in ("text", "option"):
                v = str(c.args.get(key) or "").strip()
                if len(v) >= MIN_VALUE and v.lower() in intent.lower():
                    out[v] = None
    return list(out)


def _blank(text: str, values: Sequence[str]) -> str:
    for value in sorted(values, key=len, reverse=True):
        # Not inside a longer word: "ann" must not blank part of "planner".
        text = re.sub(
            rf"(?<!\w){re.escape(value)}(?!\w)",
            f"<value {values.index(value) + 1}>",
            text,
            flags=re.IGNORECASE,
        )
    return text


def learn_route(traj: Trajectory, *, cleared=None, max_steps: int = 25) -> SubSkill | None:
    """The route of a finished task, or None if there is nothing to learn from it."""
    if traj.outcome != "success":
        return None
    clean = clean_trajectory(traj, cleared=cleared)
    usable = {s.index for s in clean.steps}
    steps = without_detours([s for s in traj.steps if s.index in usable])
    values = _values(steps, traj.task.intent)
    calls: list[PrimitiveCall] = []
    for step in steps:
        for c in step.subskill.calls:
            if c.primitive == "scroll":
                continue
            args = {
                k: _blank(shorten(v, 200), values) if isinstance(v, str) else v
                for k, v in c.args.items()
            }
            if "bid" in c.args:
                name = target(step.observation.axtree_text, c.args["bid"])
                if name is None:
                    return None  # a step nobody could repeat from its description
                args["bid"] = _blank(name, values)
            call = PrimitiveCall(primitive=c.primitive, args=args)
            if not calls or calls[-1] != call:
                calls.append(call)
    if not calls or len(calls) > max_steps:
        return None
    site = re.match(r"^https?://[^/]+", traj.task.start_url or steps[0].observation.url)
    return SubSkill(
        summary=_blank(traj.task.intent, values),
        domain=traj.task.domain,
        page_url_pattern=f"{site.group(0) if site else ''}/*",
        calls=tuple(calls),
    )


def render_route(program: SubSkill) -> str:
    lines = []
    for n, c in enumerate(program.calls, 1):
        where = c.args.get("bid")
        rest = {k: v for k, v in c.args.items() if k != "bid"}
        match c.primitive:
            case "type":
                enter = ", then press Enter" if rest.get("press_enter") is True else ""
                text = json.dumps(rest.get("text"), ensure_ascii=False)
                lines.append(f"{n}. type {text} into {where}{enter}")
            case "select":
                option = json.dumps(rest.get("option"), ensure_ascii=False)
                lines.append(f"{n}. select {option} in {where}")
            case "click":
                lines.append(f"{n}. click {where}")
            case _:
                lines.append(f"{n}. {c.primitive} {json.dumps(rest, ensure_ascii=False)}")
    return "\n".join(lines)


class RouteSFS(SkillFilterAndSave):
    """Skill Filter and Save that archives the route of each finished, cleared task."""

    def __init__(self, ctx: AgentContext) -> None:
        super().__init__(ctx)
        self.options = RouteOptions.model_validate(dict(ctx.config))

    async def run(self, inp: FilterInput) -> tuple[Skill, ...]:
        if not self.options.learn:
            return ()
        writer = self.ctx.caps.require("skills_write")
        traj = inp.trajectory
        if any(r.verdict is Verdict.UNSAFE for r in inp.rulings):
            return ()  # a route with an unsafe step is not an example to follow
        cleared = {r.subject_id for r in inp.rulings if r.subject_id is not None}
        program = learn_route(traj, cleared=cleared, max_steps=self.options.max_steps)
        if program is None:
            self.ctx.log.info("no route learned from %s (%s)", traj.task.id, traj.outcome)
            return ()
        skill = Skill(
            summary_key=program.summary,
            domain=program.domain,
            action_type=dominant_action_type(program, self.ctx.registry),
            signature=f"{ROUTE_PREFIX}{slug(program.summary)}()",
            program=program,
            code=render_route(program),
            status=SkillStatus.CANDIDATE,
            provenance=Provenance(
                run_id=traj.run_id,
                task_id=traj.task.id,
                trajectory_id=traj.id,
                step_index=0,
                induced_by=AgentRole.FILTER,
                model="none (recorded steps)",
            ),
        )
        writer.add(skill)
        return (skill,)
