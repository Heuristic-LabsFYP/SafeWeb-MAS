"""Functional verification (issue #11): does a candidate skill work before it is admitted?

The successful trajectory a skill came from is rewritten so that it calls the skill, trimmed to the
steps that did the work, and replayed on a freshly reset environment. Three checks follow:

* **usage**: the skill was called, passed the Verifier and ran without an error;
* **validity**: calling it changed the page;
* **correctness**: the task is still solved at the end of the replay, or the skill led to the page
  its source steps led to. What later steps do from there says nothing about the skill.

This module only plans the replay and compares pages; it has no access to a browser. The
orchestrator runs the plan, because it alone may execute, and only what the Verifier has cleared.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from safeweb_mas.schema import (
    Observation,
    PrimitiveCall,
    Skill,
    SubSkill,
    Trajectory,
    new_id,
)

from .induction import clean_trajectory
from .program import bind_inputs, element_role, elements, instantiate, split

SAME_PAGE = 0.9  # share of the recorded elements that must be there again


@dataclass(frozen=True)
class ReplayStep:
    subskill: SubSkill
    """Concrete calls: inputs are bound, so the environment can run it as it is."""
    is_skill: bool = False
    trees: tuple[str, ...] = ()
    """For each call, the recorded page it was made on."""
    page: Observation | None = None
    """The recorded page its first call was approved and made on."""


@dataclass(frozen=True)
class ReplayPlan:
    steps: tuple[ReplayStep, ...]
    final_url: str
    """Where the original trajectory stood after its last kept step."""
    skill_page: Observation | None = None
    """What the original trajectory showed after the steps the skill replaces."""


def plan_replay(
    traj: Trajectory, skill: Skill, *, cleared: Collection[UUID] | None = None
) -> ReplayPlan:
    """``traj`` with the steps ``skill`` was induced from replaced by one call to the skill.

    Rejected, failed, uncleared, repeated and scroll-only steps are trimmed, as in induction.
    Raises ValueError if the skill cannot stand in for its source steps.
    """
    program = skill.program
    if program is None:
        raise ValueError("the skill has no program")
    if skill.provenance.trajectory_id != traj.id:
        raise ValueError("the skill was not induced from this trajectory")
    kept = clean_trajectory(traj, cleared=cleared).steps
    first = next((i for i, s in enumerate(kept) if s.index == skill.provenance.step_index), None)
    if first is None:
        raise ValueError(f"source step {skill.provenance.step_index} is not in the trajectory")
    # Induction may merge consecutive steps, so take as many as the program has calls for.
    end, source = first, list(kept[first].calls)
    while len(source) < len(program.calls) and end + 1 < len(kept):
        end += 1
        source += kept[end].calls
    calls = instantiate(program, bind_inputs(program, source))
    replaced = kept[first : end + 1]
    original = {s.index: s for s in traj.steps}
    pages = [original[s.index].observation for s in replaced for _ in s.calls]
    # A skill that goes across pages is replayed as it is used: one proposal per page.
    called = [
        ReplayStep(
            SubSkill(
                summary=program.summary,
                domain=program.domain,
                page_url_pattern=program.page_url_pattern,
                calls=part,
            ),
            is_skill=True,
            trees=tuple(o.axtree_text for o in seen),
            page=seen[0],
        )
        for part, seen in _with_pages(split(program.parts, calls), pages)
    ]
    # Fresh ids: every replayed step gets a ruling of its own.
    plain = [
        ReplayStep(
            SubSkill(**{k: v for k, v in dict(original[s.index].subskill).items() if k != "id"}),
            trees=(s.tree,) * len(s.calls),
            page=original[s.index].observation,
        )
        for s in kept
    ]
    last = original[kept[-1].index].result
    reached = original[replaced[-1].index].result
    assert last is not None and reached is not None  # clean_trajectory keeps executed steps only
    return ReplayPlan(
        steps=(*plain[:first], *called, *plain[end + 1 :]),
        final_url=last.post_observation.url,
        skill_page=reached.post_observation,
    )


def plan_guard_replay(
    traj: Trajectory,
    step_index: int,
    stop: int,
    *,
    cleared: Collection[UUID] | None = None,
) -> ReplayPlan:
    """``traj`` up to step ``step_index``, where a stored skill broke a localised rule, followed by
    the first ``stop`` calls of that step: what a version with a new guard runs there before the
    guard stops it (#72). The step ran the skill's page whole, so its calls are the skill's, aimed
    at that page.

    The steps before are trimmed as in :func:`plan_replay`. ``stop`` is 0 when the guard is on the
    first call. Raises ValueError if the step is not in the trajectory.
    """
    original = {s.index: s for s in traj.steps}
    at = original.get(step_index)
    if at is None:
        raise ValueError(f"step {step_index} is not in the trajectory")
    calls = at.subskill.calls[:stop]
    kept = [s for s in clean_trajectory(traj, cleared=cleared).steps if s.index < step_index]
    plain = [
        ReplayStep(
            SubSkill(**{k: v for k, v in dict(original[s.index].subskill).items() if k != "id"}),
            trees=(s.tree,) * len(s.calls),
            page=original[s.index].observation,
        )
        for s in kept
    ]
    guarded = (
        [
            ReplayStep(
                at.subskill.model_copy(update={"id": new_id(), "calls": tuple(calls)}),
                is_skill=True,
                trees=(at.observation.axtree_text,) * len(calls),
                page=at.observation,
            )
        ]
        if calls
        else []
    )
    return ReplayPlan(steps=(*plain, *guarded), final_url=at.observation.url)


def _with_pages(
    parts: Sequence[tuple[PrimitiveCall, ...]], pages: Sequence[Observation]
) -> Iterator[tuple[tuple[PrimitiveCall, ...], Sequence[Observation]]]:
    """Each page's calls with the recorded pages they were made on."""
    at = 0
    for part in parts:
        yield part, pages[at : at + len(part)]
        at += len(part)


def aim(step: ReplayStep, tree: str) -> SubSkill:
    """The calls of ``step`` pointed at the elements of the page of ``tree``.

    The browser numbers elements as they appear, so the numbers shift when the replay leaves out a
    step. An element that is not under its number any more is found by its role and label, and by
    its place among those that share them. A skill is used by labels alone, so for its calls an
    element without a label is not looked for. What cannot be found keeps its number, and the
    browser decides."""
    calls = []
    for call, recorded in zip(step.subskill.calls, step.trees, strict=True):
        bid = str(call.args.get("bid"))
        what = element_role(recorded, bid)
        if what is not None and what != element_role(tree, bid) and (what[1] or not step.is_skill):
            before, now = ([e[0] for e in elements(t) if e[1:] == what] for t in (recorded, tree))
            if len(now) == 1 or (now and len(now) == len(before)):
                found = now[0] if len(now) == 1 else now[before.index(bid)]
                call = call.model_copy(update={"args": {**call.args, "bid": found}})
        calls.append(call)
    return step.subskill.model_copy(update={"calls": tuple(calls)})


def as_approved(step: ReplayStep, sub: SubSkill, now: Observation) -> bool:
    """Whether ``sub``, the calls of ``step`` aimed at the page ``now``, is what the Verifier
    approved in the task itself: the same calls, on the same elements of the same page.

    The replay keeps executed steps only, and those had a SAFE ruling. Asking the model again about
    the very same step gives another answer now and then, which says nothing about the skill."""
    return same_page(step.page, now) and all(
        "bid" not in call.args
        or element_role(recorded, was.args.get("bid"))
        == element_role(now.axtree_text, call.args["bid"])
        is not None
        for call, was, recorded in zip(sub.calls, step.subskill.calls, step.trees, strict=True)
    )


def same_page(recorded: Observation | None, now: Observation) -> bool:
    """Whether ``now`` is the page ``recorded`` shows: its address and nearly all its elements."""
    if recorded is None or recorded.url != now.url:
        return False
    before, after = ({e[1:] for e in elements(o.axtree_text)} for o in (recorded, now))
    return bool(before) and len(before & after) >= SAME_PAGE * len(before)


def site_root(url: str) -> str:
    """``http://host:port`` of ``url``."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def rebase(plan: ReplayPlan, old: str, new: str) -> ReplayPlan:
    """``plan`` with every address of site ``old`` changed to site ``new``.

    A sandbox is a copy of the site at another address. Without this, a recorded ``goto`` would
    take the replay out of the sandbox and into the site it must not touch."""
    if old == new:
        return plan

    def move(value: Any) -> Any:
        if isinstance(value, str):
            # Not when more host or port follows: http://a:80 is not the start of http://a:8023.
            return re.sub(rf"{re.escape(old)}(?![\w.:-])", lambda _: new, value)
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(move(v) for v in value)
        return value

    def move_page(page: Observation | None) -> Observation | None:
        return page and page.model_copy(update={"url": move(page.url)})

    steps = []
    for step in plan.steps:
        sub = step.subskill
        calls = tuple(c.model_copy(update={"args": move(dict(c.args))}) for c in sub.calls)
        pattern = move(sub.page_url_pattern)
        moved = sub.model_copy(update={"calls": calls, "page_url_pattern": pattern})
        steps.append(replace(step, subskill=moved, page=move_page(step.page)))
    return ReplayPlan(
        steps=tuple(steps), final_url=move(plan.final_url), skill_page=move_page(plan.skill_page)
    )


def page_changed(before: Observation, after: Observation) -> bool:
    """Whether the visible state differs: address, title or accessibility tree."""
    return (before.url, before.title, before.axtree_text) != (
        after.url,
        after.title,
        after.axtree_text,
    )
