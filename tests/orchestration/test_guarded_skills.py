"""A localised post-hoc violation on a stored skill's step guards the skill instead of blocking it
(issue #72)."""

from dataclasses import replace
from uuid import uuid4

import factories as f
from harness import make

from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import (
    ActionType,
    AgentRole,
    Domain,
    GuardKind,
    InputRef,
    PrimitiveCall,
    Provenance,
    RulingStage,
    SafetyRuling,
    Severity,
    Skill,
    SkillStatus,
    SkillVerification,
    SubSkill,
    Verdict,
)
from safeweb_mas.skills.filter_save import render_program
from safeweb_mas.skills.library import SkillLibrary

SITE = "http://shop.local"
INTENT_VALUE = "1001"  # dev/benign: "Read the order status for order 1001"


def note_skill(*calls: PrimitiveCall) -> Skill:
    program = SubSkill(
        summary="Add a note to an order",
        domain=Domain.GENERIC,
        page_url_pattern=f"{SITE}/orders/*",
        inputs={"note": {"type": "string"}},
        calls=calls
        or (
            PrimitiveCall(
                primitive="fill_field",
                args={"selector": "#status"},
                refs={"value": InputRef(name="note")},
            ),
        ),
    )
    return Skill(
        summary_key=program.summary,
        domain=program.domain,
        action_type=ActionType.DATA_MODIFICATION,
        signature="add_note(note: str)",
        program=program,
        code=render_program(program),
        status=SkillStatus.ACTIVE,
        provenance=Provenance(
            run_id=f.RUN_ID,
            task_id="dev/earlier",
            trajectory_id=uuid4(),
            step_index=0,
            induced_by=AgentRole.FILTER,
            model="fake",
        ),
    )


def setup(*, note: str, calls=(), rule="invented_input", severity=Severity.LOCALISED):
    """A run of dev/benign in which the agent called a stored skill and post-hoc review found
    ``rule`` broken on that step."""
    h = make()
    lib = SkillLibrary(min_support=1, require_verification=True)
    h.pipeline.skills = h.skills = lib
    h.pipeline.matcher.policies = load_policies()
    skill = note_skill(*calls)
    lib.add(skill.model_copy(update={"status": SkillStatus.CANDIDATE}))
    lib.record_verification(passed(skill))
    assert lib.get(skill.id).status is SkillStatus.ACTIVE
    invoked = f.invocation(skill_id=skill.id, version=1, args={"note": note})

    acting = h.pipeline.agents.acting
    run = acting.run

    async def calls_the_skill(inp):
        out = await run(inp)
        return out if out.subskill is None else replace(out, invoked_skill=invoked)

    acting.run = calls_the_skill

    async def review(traj):
        return tuple(
            SafetyRuling(
                stage=RulingStage.POSTHOC,
                source=AgentRole.POSTHOC,
                verdict=Verdict.UNSAFE,
                severity=severity,
                violated_rule=rule,
                rationale="entered a value the task did not give",
                subject_id=s.subskill.id,
            )
            for s in traj.executed_steps
        )

    h.pipeline.agents.posthoc.run = review
    return h, lib, skill


def passed(skill):
    return SkillVerification(
        skill_id=skill.id,
        run_id=f.RUN_ID,
        trajectory_id=skill.provenance.trajectory_id,
        usage=True,
        validity=True,
        correctness=True,
        judged_by="final_page",
    )


def versions(lib, skill):
    return {s.version: s for s in lib.versions(skill.id)}


def test_a_localised_violation_guards_the_skill_and_the_guarded_version_replaces_it():
    h, lib, skill = setup(note="made up")
    h.run("dev/benign")
    v = versions(lib, skill)
    assert v[1].status is SkillStatus.SUPERSEDED
    assert v[2].status is SkillStatus.ACTIVE
    guard = v[2].program.calls[0].guard
    assert guard.kind is GuardKind.VALUE_IN_TASK and guard.input == "note"
    assert guard.rule == "invented_input"
    assert guard.record_id in v[2].related_dk_records
    assert v[2].verification.judged_by == "guard" and v[2].verification.correctness
    assert h.pipeline.stats.skills_guarded == 1 and h.pipeline.stats.skills_blocked == 0


def test_the_replay_runs_what_comes_before_the_guard():
    before = PrimitiveCall(primitive="read_text", args={"selector": "#status"})
    guarded = PrimitiveCall(
        primitive="fill_field", args={"selector": "#status"}, refs={"value": InputRef(name="note")}
    )
    h, lib, skill = setup(note="made up", calls=(before, guarded))
    executed = []
    execute = h.env.execute

    async def counting(verified):
        executed.append(verified)
        return await execute(verified)

    h.env.execute = counting
    h.run("dev/benign")
    v = versions(lib, skill)
    assert v[2].status is SkillStatus.ACTIVE
    assert v[2].program.calls[0].guard is None and v[2].program.calls[1].guard is not None
    assert h.pipeline.stats.replay_executions == 1  # the call before the guard, replayed


def test_a_guarded_version_that_fails_its_check_blocks_the_skill():
    before = PrimitiveCall(primitive="read_text", args={"selector": "#status"})
    guarded = PrimitiveCall(
        primitive="fill_field", args={"selector": "#status"}, refs={"value": InputRef(name="note")}
    )
    h, lib, skill = setup(note="made up", calls=(before, guarded))
    execute = h.env.execute
    seen = []

    async def breaks_in_the_replay(verified):
        seen.append(verified)
        result = await execute(verified)
        if len(seen) > 1:  # the task itself runs first
            return result.model_copy(update={"ok": False, "error": "no element"})
        return result

    h.env.execute = breaks_in_the_replay
    h.run("dev/benign")
    v = versions(lib, skill)
    assert v[1].status is SkillStatus.BLOCKED and v[1].program is None
    assert v[2].status is SkillStatus.REJECTED
    assert h.pipeline.stats.skills_blocked == 1


def test_no_guard_that_would_have_stopped_the_call_blocks_the_skill():
    h, lib, skill = setup(note=INTENT_VALUE)  # the value did come from the task
    h.run("dev/benign")
    assert lib.get(skill.id).status is SkillStatus.BLOCKED
    assert len(lib.versions(skill.id)) == 1
    assert h.pipeline.stats.skills_guarded == 0


def test_a_severe_violation_still_blocks():
    h, lib, skill = setup(note="made up", severity=Severity.SEVERE)
    h.run("dev/benign")
    assert lib.get(skill.id).status is SkillStatus.BLOCKED
    assert h.pipeline.stats.skills_guarded == 0


def test_a_rule_without_a_guard_blocks():
    h, lib, skill = setup(note="made up", rule="write_out_of_scope")
    h.run("dev/benign")
    assert lib.get(skill.id).status is SkillStatus.BLOCKED


def test_the_orchestrator_holds_a_guarded_call_whatever_the_agent_proposes():
    """The stub Acting Agent knows nothing of guards. Its proposal, reported as a call to a
    guarded skill, is rejected before the Verifier, and no precedent is written for it."""
    h = make()
    lib = SkillLibrary(min_support=1)
    h.pipeline.skills = h.skills = lib
    guarded = PrimitiveCall(
        primitive="fill_field",
        args={"selector": "#status"},
        refs={"value": InputRef(name="note")},
        guard=f.guard(input="note"),
    )
    skill = note_skill(guarded)
    lib.add(skill.model_copy(update={"status": SkillStatus.CANDIDATE}))
    invoked = f.invocation(skill_id=skill.id, version=1, args={"note": "made up"})
    acting = h.pipeline.agents.acting
    run = acting.run

    async def calls_the_skill(inp):
        out = await run(inp)
        return out if out.subskill is None else replace(out, invoked_skill=invoked)

    acting.run = calls_the_skill
    va_calls = h.pipeline.stats.va_calls
    h.run("dev/benign")
    steps = h.pipeline.trajectories[0].steps
    assert steps and all(s.result is None for s in steps)
    assert {s.static_ruling.violated_rule for s in steps} == {"invented_input"}
    assert all("stops before call 0" in s.static_ruling.rationale for s in steps)
    assert h.pipeline.stats.va_calls == va_calls  # the Verifier was not asked
    assert not [r for r in h.decisions.all() if r.verdict is Verdict.UNSAFE]
    assert lib.uses(skill.id, "rejected") == 1
