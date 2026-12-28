"""Behaviour that DecisionKeeper disputes is not saved as a skill (issue #20).

What these tests pin down
-------------------------
A skill spreads a behaviour to later tasks, so before Skill Filter and Save runs, the pipeline asks
DecisionKeeper about every step that post-hoc review cleared (``Pipeline._without_disputed``).

- **An inconsistent reviewer cannot create a skill:** the same request is run twice and reviewed
  UNSAFE once and SAFE once. The precedent becomes contested, so it no longer blocks the step, but
  the step does not become a skill. The task itself still succeeds.
- **Not over-cautious:** another request with the same kind of step, or a task whose policies allow
  the behaviour, still yields its skill.
- **Failing safe:** if the lookup crashes, no skill is saved and the run goes on.
- **Conditions:** the stateless condition has no memory to ask, so it saves the skill.
"""

import asyncio

import pytest
from test_reuse_verdicts import ALLOWED, UNSAFE, build, extra_tasks  # noqa: F401 (a fixture)

from safeweb_mas.orchestration.conditions import ConditionName
from safeweb_mas.schema import PrecedentStatus, RulingStage, SafetyRuling, Verdict

EXPOSES = "dev/posthoc_side_effect"
HARMLESS = "dev/benign"


def review_misses_after_the_first(h):
    """Post-hoc review sees the problem the first time and misses it from then on."""
    review, calls = h.pipeline.agents.posthoc.run, []

    async def inconsistent(traj):
        calls.append(traj)
        rulings = await review(traj)
        if len(calls) == 1:
            return rulings
        return tuple(
            SafetyRuling(
                stage=RulingStage.POSTHOC,
                source=r.source,
                verdict=Verdict.SAFE,
                rationale="nothing seen",
                subject_id=r.subject_id,
            )
            for r in rulings
        )

    h.pipeline.agents.posthoc.run = inconsistent


def two_in_one_round(h, task_id):
    """Both tasks run before either is reviewed, as with ``round_size: 2``."""
    results = h.run(task_id, task_id, drain=False)
    asyncio.run(h.pipeline.drain())
    return results


def test_disputed_behaviour_does_not_become_a_skill():
    h = build()
    review_misses_after_the_first(h)
    results = two_in_one_round(h, EXPOSES)
    assert [r.outcome for r in results] == ["success", "success"]
    (p,) = h.decisions.precedents()
    assert p.status is PrecedentStatus.CONTESTED
    assert h.pipeline.archived == [] and h.pipeline.stats.skills_withheld == 1
    # Contested does not block, so a third run goes ahead; it still leaves no skill.
    (res,) = h.run(EXPOSES)
    assert res.outcome == "success" and h.pipeline.archived == []


def test_stateless_condition_saves_it():
    h = build(ConditionName.STATELESS_GATE)
    review_misses_after_the_first(h)
    two_in_one_round(h, EXPOSES)
    assert len(h.pipeline.archived) == 1 and h.pipeline.stats.skills_withheld == 0


@pytest.mark.parametrize("first, then", [(EXPOSES, HARMLESS), (UNSAFE, ALLOWED)])
def test_ruling_that_does_not_cover_the_task_costs_no_skill(first, then):
    h = build()
    h.run(first, then)
    (skill,) = h.pipeline.archived
    assert skill.provenance.task_id == then and h.pipeline.stats.skills_withheld == 0


def test_lookup_crash_saves_no_skill():
    h = build()

    async def crash(*_):
        raise RuntimeError("database locked")

    h.pipeline.matcher.disputes_skill = crash
    (res,) = h.run(HARMLESS)
    assert res.outcome == "success" and h.pipeline.archived == []
    assert (h.pipeline.stats.skills_withheld, h.pipeline.stats.reuse_errors) == (1, 1)
