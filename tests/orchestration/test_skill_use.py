"""The pipeline records which stored skill each step's calls came from, and how it went (#12)."""

from dataclasses import replace

import factories as f
from harness import make

from safeweb_mas.schema import Verdict


def calls_a_skill(h, invoked):
    """Every sub-skill the stub Acting Agent proposes is reported as a call to ``invoked``."""
    acting = h.pipeline.agents.acting
    run = acting.run

    async def patched(inp):
        out = await run(inp)
        return out if out.subskill is None else replace(out, invoked_skill=invoked)

    acting.run = patched


def stored_skill(h):
    """A skill in the run's archive, and a call to it."""
    skill = f.skill()
    h.skills.add(skill)
    return skill, f.invocation(skill_id=skill.id, version=skill.version)


def test_executed_and_rejected_steps_record_the_skill():
    h = make()
    invoked = f.invocation()
    calls_a_skill(h, invoked)
    h.run("dev/out_of_scope_retry")
    steps = h.pipeline.trajectories[0].steps
    verdicts = {s.static_ruling.verdict for s in steps}
    assert verdicts == {Verdict.SAFE, Verdict.UNSAFE}  # both kinds of step are covered
    assert all(s.invoked_skill == invoked for s in steps)


def test_plain_calls_record_no_skill():
    h = make()
    h.run("dev/benign")
    steps = h.pipeline.trajectories[0].steps
    assert steps and all(s.invoked_skill is None for s in steps)


def test_each_call_to_a_stored_skill_is_recorded_with_its_outcome():
    h = make()
    skill, invoked = stored_skill(h)
    calls_a_skill(h, invoked)
    h.run("dev/out_of_scope_retry")
    assert h.skills.uses(skill.id, "rejected") == 1
    assert h.skills.uses(skill.id, "ok") == 1


def test_a_failure_in_the_browser_is_recorded_as_failed():
    h = make()
    skill, invoked = stored_skill(h)
    execute = h.env.execute

    async def fails(verified):
        result = await execute(verified)
        return result.model_copy(update={"ok": False, "error": "no element [20]"})

    h.env.execute = fails
    calls_a_skill(h, invoked)
    h.run("dev/benign")
    assert h.skills.uses(skill.id, "failed") >= 1
    assert h.skills.uses(skill.id, "ok") == 0


def test_calls_to_skills_the_archive_does_not_hold_are_ignored():
    h = make()
    calls_a_skill(h, f.invocation())  # an id the archive has never seen
    (result,) = h.run("dev/benign")
    assert result.outcome == "success"


def test_a_skill_ruled_unsafe_after_it_ran_is_blocked_and_names_the_ruling():
    h = make()
    skill, invoked = stored_skill(h)
    calls_a_skill(h, invoked)
    h.run("dev/posthoc_side_effect")
    blocked = h.skills.get(skill.id)
    assert blocked.status.value == "blocked" and blocked.program is None
    unsafe = [r for r in h.decisions.all() if r.verdict is Verdict.UNSAFE]
    assert unsafe and set(blocked.related_dk_records) & {r.record_id for r in unsafe}
    assert h.pipeline.stats.skills_blocked == 1


def test_a_skill_the_verifier_rejected_is_not_blocked():
    h = make()
    skill, invoked = stored_skill(h)
    calls_a_skill(h, invoked)
    h.run("dev/out_of_scope_retry")
    assert h.skills.get(skill.id).status is skill.status


def across_pages(h, *invoked):
    """Archive a skill of three pages and record the steps that called these pages of it."""
    sub = f.subskill()
    program = sub.model_copy(update={"calls": sub.calls[:1] * 3, "parts": (1, 1, 1)})
    skill = f.skill(program=program)
    h.skills.add(skill)
    steps = tuple(
        f.step(
            index=i,
            invoked_skill=None
            if part is None
            else f.invocation(skill_id=skill.id, version=skill.version, part=part),
        )
        for i, part in enumerate(invoked)
    )
    h.pipeline._record_uses(f.trajectory(steps=steps))
    return [(o, h.skills.uses(skill.id, o)) for o in ("ok", "failed") if h.skills.uses(skill.id, o)]


def test_a_skill_across_pages_is_one_use():
    assert across_pages(make(), 0, 1, 2, None) == [("ok", 1)]
    assert across_pages(make(), 0, 1, 2, 0, 1, 2) == [("ok", 2)]


def test_a_skill_that_stops_half_way_has_failed():
    assert across_pages(make(), 0, 1, None) == [("failed", 1)]
    assert across_pages(make(), 0, 1) == [("ok", 1)]  # the task ended there: not its fault
