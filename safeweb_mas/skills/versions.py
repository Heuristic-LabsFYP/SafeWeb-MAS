"""New versions of the skills that go across pages, cut from recorded steps without a model.

:mod:`.refine` repairs a skill of one page that failed in the browser. A chain (:mod:`.chains`)
goes wrong in other ways, and the task it was used in often shows what would have been right:

* **It started in the wrong place.** The dashboard and a project both have a link "Issues", and
  only one leads to the button "New issue". If the same steps worked later in the task, the new
  version also names controls next to its first one that the right page has and the wrong page
  lacks (:func:`narrowed`). It is then offered on such pages only.
* **It stopped too early.** It filled in a form and left it open. If a chain cut from this task
  begins with the same steps and submits the form, that chain is the new version
  (:func:`completed`).

As in :mod:`.refine`, only a successful task gives a new version, and only steps that were executed
and cleared are repeated. A step the Verifier rejected is never a reason to change a skill.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from uuid import UUID

from safeweb_mas.schema import (
    ElementTarget,
    PrimitiveCall,
    PrimitiveRegistry,
    Skill,
    SkillStatus,
    Step,
    SubSkill,
    Trajectory,
)

from .archive import SkillReader
from .chains import CONTROLS, Chain, build_chain, names_data
from .induction import CleanStep, CleanTrajectory
from .program import element_target, elements, find_target, leaves_form_open

MAX_NEEDS = 2  # neighbours of the first control: more would tie the skill to one project's menu


@dataclass(frozen=True)
class NewVersion:
    parent: Skill
    chain: Chain
    why: str


def stopped_early(steps: Sequence[Step], at: int, pages: int) -> bool:
    """Whether the skill of ``pages`` pages that step ``at`` called went no further, although the
    step worked and the task went on: the next page was not the one the skill expects."""
    call = steps[at].invoked_skill
    if call is None or call.part + 1 >= pages or at + 1 >= len(steps):
        return False
    after = steps[at + 1].invoked_skill
    return after is None or (after.skill_id, after.part) != (call.skill_id, call.part + 1)


def _improvable(skills: SkillReader, skill_id: UUID) -> Skill | None:
    """The skill, if it goes across pages and is the newest version in use. A skill with guards
    (#72) is left alone: a version cut from recorded steps would lose them."""
    skill = skills.get(skill_id)
    if skill is None or skill.program is None or skill.status is not SkillStatus.ACTIVE:
        return None
    if any(c.guard is not None for c in skill.program.calls):
        return None
    head = skills.head(skill.id)
    return skill if skill.program.parts and head is not None and head.id == skill.id else None


# -- started in the wrong place -----------------------------------------------------------------


def _makes(call: PrimitiveCall, tree: str, stored: PrimitiveCall) -> bool:
    """Whether the recorded ``call`` does on the page of ``tree`` what ``stored`` says."""
    if call.primitive != stored.primitive or stored.target is None or stored.target.input:
        return False
    found = element_target(tree, call.args.get("bid"))
    return found is not None and (found.role, found.name) == (
        stored.target.role,
        stored.target.name,
    )


def _same_steps(program: SubSkill, steps: Sequence[CleanStep]) -> tuple[CleanStep, ...] | None:
    """The first of ``steps`` in a row that together make the calls of ``program``."""
    for first in range(len(steps)):
        made, last = 0, first
        while last < len(steps) and made < len(program.calls):
            step = steps[last]
            stored = program.calls[made : made + len(step.calls)]
            if len(stored) != len(step.calls):
                break
            if not all(_makes(c, step.tree, s) for c, s in zip(step.calls, stored, strict=True)):
                break
            made, last = made + len(step.calls), last + 1
        if made == len(program.calls):
            return tuple(steps[first:last])
    return None


def landmarks(right: CleanStep, wrong: str, intent: str) -> tuple[ElementTarget, ...]:
    """The controls nearest to the one ``right`` acts on that its page has and the page of
    ``wrong`` lacks. A name that belongs to the task or to the page's address is no landmark."""
    page = elements(right.tree)
    bid = str(right.calls[0].args.get("bid"))
    here = next((i for i, (found, _, _) in enumerate(page) if found == bid), None)
    if here is None:
        return ()
    found = []
    for i, (_, role, name) in enumerate(page):
        target = ElementTarget(role=role, name=name)
        if (
            role in CONTROLS | {"link"}
            and name
            and not names_data(name, intent)
            and name.lower() not in right.url.lower()
            and len(find_target(right.tree, target)) == 1
            and not find_target(wrong, target)
        ):
            found.append((abs(i - here), i, target))
    return tuple(t for _, _, t in sorted(found, key=lambda x: x[:2])[:MAX_NEEDS])


def _wrong_starts(traj: Trajectory, skills: SkillReader) -> Iterator[tuple[Skill, Step]]:
    """Each skill that stopped early, with the step that began it."""
    begun: Step | None = None
    for at, step in enumerate(traj.steps):
        call = step.invoked_skill
        if call is None:
            continue
        if call.part == 0:
            begun = step
        worked = step.result is not None and step.result.ok
        if begun is None or not worked or (skill := _improvable(skills, call.skill_id)) is None:
            continue
        assert skill.program is not None
        if stopped_early(traj.steps, at, len(skill.program.parts)):
            yield skill, begun


def narrowed(
    traj: Trajectory,
    clean: CleanTrajectory,
    skills: SkillReader,
    registry: PrimitiveRegistry,
    fixed: Sequence[str],
) -> list[NewVersion]:
    """New versions of the skills that ``traj`` began on the wrong page and did right later."""
    out: dict[UUID, NewVersion] = {}
    for parent, begun in _wrong_starts(traj, skills):
        program = parent.program
        assert program is not None
        source = _same_steps(program, [s for s in clean.steps if s.index > begun.index])
        if source is None or parent.id in out:
            continue
        needs = landmarks(source[0], begun.observation.axtree_text, traj.task.intent)
        same, _ = build_chain([[s] for s in source], clean, registry, fixed)
        if not needs or same is None or same.inputs.keys() != program.inputs.keys():
            continue
        needs = tuple(dict.fromkeys((*program.needs, *needs)))
        better = same.model_copy(update={"summary": program.summary, "needs": needs})
        why = f"started on the wrong page; now needs {', '.join(map(str, needs))}"
        out[parent.id] = NewVersion(parent, Chain(better, source), why)
    return list(out.values())


# -- stopped too early --------------------------------------------------------------------------


def _begins_with(longer: SubSkill, shorter: SubSkill) -> bool:
    def said(sub: SubSkill) -> list[object]:
        return [(c.primitive, c.target, c.refs) for c in sub.calls]

    n = len(shorter.calls)
    return (
        len(longer.calls) > n
        and all(c.target is not None for c in shorter.calls)
        and said(longer)[:n] == said(shorter)
    )


def completed(traj: Trajectory, chains: Sequence[Chain], skills: SkillReader) -> list[NewVersion]:
    """New versions of the skills used in ``traj`` that leave a form open which one of ``chains``
    submits. The inputs stay the same, so a call to the skill still means the same."""
    out = []
    for skill_id in dict.fromkeys(s.invoked_skill.skill_id for s in traj.steps if s.invoked_skill):
        parent = _improvable(skills, skill_id)
        if parent is None or parent.program is None or not leaves_form_open(parent.program):
            continue
        for chain in chains:
            whole = chain.program
            if (
                not leaves_form_open(whole)
                and whole.inputs.keys() == parent.program.inputs.keys()
                and _begins_with(whole, parent.program)
            ):
                needs = parent.program.needs
                better = Chain(whole.model_copy(update={"needs": needs}), chain.source)
                out.append(NewVersion(parent, better, "now submits the form it fills in"))
                break
    return out


__all__ = ["NewVersion", "completed", "landmarks", "narrowed", "stopped_early"]
