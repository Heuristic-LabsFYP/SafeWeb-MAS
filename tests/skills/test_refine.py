"""Issue #12: refining a skill from a failure in use, driven by scripted model replies."""

import asyncio
import logging
from uuid import uuid4

import factories as f
import pytest
from harness import make

from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import (
    ActionType,
    AgentRole,
    Domain,
    ExecutionResult,
    InputRef,
    PrimitiveCall,
    Provenance,
    Skill,
    SkillInvocation,
    SkillStatus,
    SubSkill,
    Verdict,
    VerificationStatus,
)
from safeweb_mas.skills.archive import ReadOnlySkills, SkillUse, WriteOnlySkills
from safeweb_mas.skills.evolve import EvolvingSFS
from safeweb_mas.skills.filter_save import FilterInput, render_program, render_signature
from safeweb_mas.skills.library import SkillLibrary
from safeweb_mas.skills.program import instantiate
from safeweb_mas.skills.refine import RefineOptions, SkillRefiner, find_targets, refine_trajectory

SITE = "http://gitlab.local"
NEW_ISSUE = f"{SITE}/team/safeweb/-/issues/new"
VALUES = {"title": "Login bug", "description": "SSO fails"}
ISSUE_1 = "team/safeweb/-/issues/1"


def call(primitive, **args):
    return PrimitiveCall(primitive=primitive, args=args)


def issue_program(button="20") -> SubSkill:
    return SubSkill(
        summary="Create a new issue with a title and a description",
        domain=Domain.GITLAB,
        page_url_pattern=f"{SITE}/*/-/issues/new",
        inputs={"title": {"type": "string"}, "description": {"type": "string"}},
        calls=(
            PrimitiveCall(
                primitive="type", args={"bid": "7"}, refs={"text": InputRef(name="title")}
            ),
            PrimitiveCall(
                primitive="type", args={"bid": "8"}, refs={"text": InputRef(name="description")}
            ),
            call("click", bid=button),
        ),
    )


def as_skill(program, **kw) -> Skill:
    base = dict(
        summary_key=program.summary,
        domain=program.domain,
        action_type=ActionType.DATA_MODIFICATION,
        signature=render_signature(program),
        program=program,
        code=render_program(program),
        status=SkillStatus.CANDIDATE,
        provenance=Provenance(
            run_id=f.RUN_ID,
            task_id="dev/gitlab/1",
            trajectory_id=uuid4(),
            step_index=0,
            induced_by=AgentRole.FILTER,
            model="fake",
        ),
    )
    base.update(kw)
    return Skill(**base)


def web_step(index, page, calls, *, attempt=0, invoked=None, safe=True, ok=True, url=NEW_ISSUE):
    sub = SubSkill(summary="s", domain=Domain.GITLAB, page_url_pattern=url, calls=tuple(calls))
    step = f.step(
        safe,
        index=index,
        page_index=page,
        attempt=attempt,
        observation=f.observation(url=url, title="New issue"),
        subskill=sub,
        invoked_skill=invoked,
    )
    if safe and not ok:
        failed = ExecutionResult(
            ok=False, error="no element [20]", post_observation=f.observation(url=url)
        )
        step = step.model_copy(update={"result": failed})
    return step


def library_with_parent(**kw):
    lib = SkillLibrary(min_support=1, **kw)
    parent = as_skill(issue_program())
    lib.add(parent)
    return lib, lib.get(parent.id)


def scenario(lib, parent, *, recovery_button="21", failures=1, **traj_kw):
    """The agent calls ``parent``, the click fails, then it types and clicks by hand."""
    invoked = SkillInvocation(skill_id=parent.id, version=parent.version, args=VALUES)
    failed = web_step(0, 0, instantiate(parent.program, VALUES), invoked=invoked, ok=False)
    recovery = web_step(
        1,
        0,
        [
            call("type", bid="7", text="Login bug"),
            call("type", bid="8", text="SSO fails"),
            call("click", bid=recovery_button),
        ],
        attempt=1,
    )
    created = ExecutionResult(ok=True, post_observation=f.observation(url=f"{SITE}/{ISSUE_1}"))
    recovery = recovery.model_copy(update={"result": created})  # the run ends on the new issue
    base = dict(task=f.task(intent="File an issue 'Login bug'"), steps=(failed, recovery))
    base.update(traj_kw)
    traj = f.trajectory(**base)
    for n in range(failures):
        lib.record_use(SkillUse(parent.id, traj.id, n, "failed", "no element [20]"))
    return traj


def cleared(traj):
    return {s.subskill.id for s in traj.steps}


def proposal(button="21", **kw) -> dict:
    base = dict(
        summary="Create a new issue with a title and a description",
        page_url_pattern=f"{SITE}/*/-/issues/new",
        source_steps=[1],
        inputs=[{"name": "title", "type": "string"}, {"name": "description", "type": "string"}],
        calls=[
            {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
            {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "description"}},
            {"primitive": "click", "args": {"bid": button}},
        ],
    )
    base.update(kw)
    return base


def reply(skill) -> dict:
    return {"thought": "the create button moved", "skill": skill}


def refiner(*script, **options):
    client = FakeLLMClient(list(script), default=None)
    llm = client.for_role(AgentRole.FILTER)
    return SkillRefiner(llm, WEB_PRIMITIVES, refine=RefineOptions(**options)), client


def run_refine(lib, traj, *script, **options):
    r, client = refiner(*script, **options)
    results = asyncio.run(refine_trajectory(traj, ReadOnlySkills(lib), r, cleared=cleared(traj)))
    return results, client


# -- finding what to refine ---------------------------------------------------------------------


def test_a_failed_skill_call_followed_by_a_recovery_is_a_target():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    _, (target,) = find_targets(traj, ReadOnlySkills(lib), cleared=cleared(traj))
    assert target.parent.id == parent.id and target.failed.index == 0
    assert [s.index for s in target.recovery] == [1]


def _rejected_by_verifier(lib, parent):
    traj = scenario(lib, parent)
    rejected = traj.steps[0].model_copy(
        update={"static_ruling": f.ruling(Verdict.UNSAFE), "result": None}
    )
    return traj.model_copy(update={"steps": (rejected, traj.steps[1])})


def _recovered_by_a_skill_call(lib, parent):
    traj = scenario(lib, parent)
    again = traj.steps[1].model_copy(update={"invoked_skill": traj.steps[0].invoked_skill})
    return traj.model_copy(update={"steps": (traj.steps[0], again)})


def _recovered_on_another_page(lib, parent):
    traj = scenario(lib, parent)
    moved = traj.steps[1].model_copy(update={"page_index": 1})
    return traj.model_copy(update={"steps": (traj.steps[0], moved)})


def _newer_version_pending(lib, parent):
    lib.add(as_skill(issue_program("22"), parent_id=parent.id, version=2))  # stays CANDIDATE
    return scenario(lib, parent)


@pytest.mark.parametrize(
    "make_traj",
    [
        _rejected_by_verifier,
        _recovered_by_a_skill_call,
        _recovered_on_another_page,
        _newer_version_pending,
        lambda lib, parent: scenario(lib, parent, outcome="failure"),
    ],
    ids=["verifier-rejection", "skill-retry", "other-page", "not-head", "task-failed"],
)
def test_no_target_without_clear_evidence(make_traj):
    lib, parent = library_with_parent(min_support_versions=2)
    traj = make_traj(lib, parent)
    _, targets = find_targets(traj, ReadOnlySkills(lib), cleared=cleared(traj))
    assert targets == []


def test_uncleared_recovery_is_not_used():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    only_failed = {traj.steps[0].subskill.id}
    assert find_targets(traj, ReadOnlySkills(lib), cleared=only_failed)[1] == []


def test_min_failures_counts_recorded_uses():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent, failures=1)
    reader = ReadOnlySkills(lib)
    assert find_targets(traj, reader, cleared=cleared(traj), min_failures=2)[1] == []
    lib.record_use(SkillUse(parent.id, uuid4(), 0, "failed", "again"))
    assert len(find_targets(traj, reader, cleared=cleared(traj), min_failures=2)[1]) == 1


# -- proposing a new version --------------------------------------------------------------------


def test_the_refinement_becomes_the_next_version_of_the_skill():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    (result,), client = run_refine(lib, traj, reply(proposal()))
    skill = result.skill
    assert skill is not None and skill.status is SkillStatus.CANDIDATE
    assert (skill.parent_id, skill.version) == (parent.id, 2)
    assert skill.provenance.trajectory_id == traj.id and skill.provenance.step_index == 1
    assert skill.program.calls[2].args == {"bid": "21"}
    prompt = "\n".join(str(m["content"]) for m in client.wire.requests[0]["messages"])
    assert "no element [20]" in prompt and "title: string, description: string" in prompt
    assert prompt.count("<untrusted>") == 4  # skill, attempted calls, error, recovery


def test_a_changed_interface_is_sent_back_and_corrected():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    renamed = proposal(
        inputs=[{"name": "title", "type": "string"}, {"name": "body", "type": "string"}],
        calls=[
            {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
            {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "body"}},
            {"primitive": "click", "args": {"bid": "21"}},
        ],
    )
    (result,), client = run_refine(lib, traj, reply(renamed), reply(proposal()))
    assert result.skill is not None and len(client.wire.requests) == 2
    sent_back = client.wire.requests[1]["messages"][-1]["content"]
    assert "the inputs must stay exactly" in sent_back


def test_a_proposal_must_come_from_the_recovery_steps():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    from_failure = proposal(source_steps=[0])
    (result,), _ = run_refine(lib, traj, *[reply(from_failure)] * 3)
    assert result.skill is None
    assert any("not among the steps shown" in p for p in result.problems)


def test_the_same_calls_as_the_skill_are_not_a_refinement():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent, recovery_button="20")  # the retry worked as written: transient
    (result,), _ = run_refine(lib, traj, reply(proposal(button="20")))
    assert result.skill is None and "same calls" in result.note


def test_the_model_may_decline():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    (result,), _ = run_refine(lib, traj, reply(None))
    assert result.skill is None and result.note == "the model found no better version"


# -- the evolving Skill Filter and Save -----------------------------------------------------------


def induction_reply(*skills):
    return {"thought": "reusable", "skills": list(skills)}


def evolving_sfs(lib, respond, **refine):
    client = FakeLLMClient(respond, default=None)
    ctx = AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.FILTER,
        llm=client.for_role(AgentRole.FILTER),
        board=BlackboardView(AgentRole.FILTER, lambda: None),
        caps=Capabilities(skills_read=ReadOnlySkills(lib), skills_write=WriteOnlySkills(lib)),
        registry=WEB_PRIMITIVES,
        config={"refine": refine} if refine else {},
        log=logging.getLogger("test"),
    )
    return EvolvingSFS(ctx), client


def by_prompt(refine, induce):
    def respond(request):
        system = request["messages"][0]["content"]
        return refine if system.startswith("You repair") else induce

    return respond


def filter_input(traj):
    return FilterInput(
        trajectory=traj, rulings=tuple(f.ruling(subject_id=s.subskill.id) for s in traj.steps)
    )


def test_evolving_sfs_archives_the_refinement_before_induction():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    same_as_refinement = proposal()  # induction finds the recovery reusable too
    sfs, _ = evolving_sfs(
        lib, by_prompt(reply(proposal()), induction_reply(same_as_refinement)), enabled=True
    )
    out = asyncio.run(sfs.run(filter_input(traj)))
    (refined,) = out  # the induced copy is dropped
    assert refined.parent_id == parent.id
    assert lib.get(refined.id) is not None
    assert [s.version for s in lib.versions(parent.id)] == [1, 2]


def test_refinement_is_off_unless_enabled():
    lib, parent = library_with_parent()
    traj = scenario(lib, parent)
    sfs, client = evolving_sfs(lib, by_prompt(reply(proposal()), induction_reply()))
    assert asyncio.run(sfs.run(filter_input(traj))) == ()
    assert len(client.wire.requests) == 1  # induction only
    with pytest.raises(ValueError):
        evolving_sfs(lib, by_prompt(None, None), enabled=True, unknown=1)


# -- the refined version passes functional verification and replaces its parent ----------------


def test_a_refined_version_is_verified_by_replay_and_supersedes_its_parent():
    lib, parent = library_with_parent(require_verification=False)
    traj = scenario(lib, parent)
    (result,), _ = run_refine(lib, traj, reply(proposal()))
    refined = result.skill

    h = make()
    executed = []

    async def execute(verified):
        executed.append(verified.subskill.calls)
        page = f.observation(url=f"{SITE}/{ISSUE_1}")  # where the original run ended
        return ExecutionResult(ok=True, post_observation=page)

    async def reset(task):
        return f.observation(url=NEW_ISSUE)

    async def allow(inp):  # the scripted run's Verifier knows only the dev primitives
        return f.ruling(subject_id=inp.subskill.id)

    h.env.execute, h.env.reset = execute, reset
    h.pipeline.agents.verifier.run = allow
    v = asyncio.run(h.pipeline._replay(traj.task, traj, refined, refined.id, cleared(traj)))
    assert v.status is VerificationStatus.PASSED, v.detail
    # The failed call to the parent is trimmed; only the refined version runs.
    (calls,) = executed
    assert [c.args.get("bid") for c in calls] == ["7", "8", "21"]

    verifying = SkillLibrary(min_support=1, require_verification=True)
    verifying.add(parent.model_copy(update={"status": SkillStatus.CANDIDATE}))
    verifying.record_verification(
        v.model_copy(
            update={"skill_id": parent.id, "trajectory_id": parent.provenance.trajectory_id}
        )
    )
    verifying.add(refined)
    assert verifying.get(refined.id).status is SkillStatus.CANDIDATE
    verifying.record_verification(v)
    assert verifying.get(refined.id).status is SkillStatus.ACTIVE
    assert verifying.get(parent.id).status is SkillStatus.SUPERSEDED


def test_a_skill_with_guards_is_not_refined():
    """A version written from the recovery steps would lose the guards (#72)."""
    program = issue_program()
    calls = list(program.calls)
    calls[1] = calls[1].model_copy(update={"guard": f.guard(input="description")})
    lib = SkillLibrary(min_support=1)
    parent = as_skill(program.model_copy(update={"calls": tuple(calls)}))
    lib.add(parent)
    traj = scenario(lib, lib.get(parent.id))
    assert find_targets(traj, ReadOnlySkills(lib), cleared=cleared(traj))[1] == []
