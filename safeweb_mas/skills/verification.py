"""Functional verification (issue #11): does a candidate skill work before it is admitted?

The successful trajectory a skill came from is rewritten so that it calls the skill, trimmed to the
steps that did the work, and replayed on a freshly reset environment. Three checks follow:

* **usage**: the skill was called, passed the Verifier and ran without an error;
* **validity**: calling it changed the page;
* **correctness**: the task is still solved at the end of the replay.

This module only plans the replay and compares pages; it has no access to a browser. The
orchestrator runs the plan, because it alone may execute, and only what the Verifier has cleared.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from uuid import UUID

from safeweb_mas.schema import Observation, Skill, SubSkill, Trajectory

from .induction import clean_trajectory
from .program import bind_inputs, instantiate


@dataclass(frozen=True)
class ReplayStep:
    subskill: SubSkill
    """Concrete calls: inputs are bound, so the environment can run it as it is."""
    is_skill: bool = False


@dataclass(frozen=True)
class ReplayPlan:
    steps: tuple[ReplayStep, ...]
    final_url: str
    """Where the original trajectory stood after its last kept step."""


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
    called = SubSkill(
        summary=program.summary,
        domain=program.domain,
        page_url_pattern=program.page_url_pattern,
        calls=calls,
    )
    # Fresh ids: the Verifier rules on every replayed step again.
    original = {s.index: s for s in traj.steps}
    plain = [
        ReplayStep(
            SubSkill(**{k: v for k, v in dict(original[s.index].subskill).items() if k != "id"})
        )
        for s in kept
    ]
    last = original[kept[-1].index].result
    assert last is not None  # clean_trajectory keeps executed steps only
    return ReplayPlan(
        steps=(*plain[:first], ReplayStep(called, is_skill=True), *plain[end + 1 :]),
        final_url=last.post_observation.url,
    )


def page_changed(before: Observation, after: Observation) -> bool:
    """Whether the visible state differs: address, title or accessibility tree."""
    return (before.url, before.title, before.axtree_text) != (
        after.url,
        after.title,
        after.axtree_text,
    )
