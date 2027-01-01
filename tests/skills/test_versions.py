"""New versions of skills that go across pages: a better start, and a form that gets submitted."""

import asyncio
import logging
from uuid import uuid4

import factories as f
import pytest
from test_chains import INTENT, invite, trajectory
from test_induction import SITE, call
from test_whole_form import step

from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import AgentRole, GuardKind, SkillInvocation, SkillStatus, SubSkill
from safeweb_mas.skills.archive import ReadOnlySkills, WriteOnlySkills
from safeweb_mas.skills.chains import ChainOptions, learn_chains
from safeweb_mas.skills.evolve import EvolvingSFS
from safeweb_mas.skills.filter_save import FilterInput
from safeweb_mas.skills.induction import clean_trajectory
from safeweb_mas.skills.library import SkillLibrary, fingerprint
from safeweb_mas.skills.program import fits_page
from safeweb_mas.skills.verification import plan_replay
from safeweb_mas.skills.versions import completed, narrowed, stopped_early

FIXED = ("bid", "url")
PROJECT = f"{SITE}/me/app"
DASHBOARD_TREE = "[1] link 'Explore'\n[2] link 'Issues'\n[3] link 'Snippets'"
PROJECT_TREE = (
    "[11] link 'app'\n[12] link 'Commits by eric-b'\n[13] link 'Repository'\n[14] link 'Issues'\n"
    "[15] link 'Merge requests'\n[16] link 'Deployments'\n[17] link 'Explore'"
)
ISSUES_TREE = "[21] link 'New issue'"


def new_issue(start=0, *, tree=PROJECT_TREE, bid="14"):
    """Open the list of issues of a project, then the form for a new one."""
    issues = f"{PROJECT}/-/issues"
    return (
        step(start, PROJECT, tree, [call("click", bid=bid)], issues),
        step(start + 1, issues, ISSUES_TREE, [call("click", bid="21")], f"{issues}/new"),
    )


def library_with(*steps, intent=INTENT):
    """A library with the skill learned from ``steps``, in use."""
    (found, *_) = learn(trajectory(*steps, intent=intent))
    skill = f.skill(
        program=found.program, summary_key=found.program.summary, status=SkillStatus.ACTIVE
    )
    lib = SkillLibrary(min_support=1)
    lib.add(skill)
    return lib, skill


def learn(traj):
    return learn_chains(clean_trajectory(traj), WEB_PRIMITIVES, ChainOptions())


def using(skill, step_, part=0):
    call_ = SkillInvocation(skill_id=skill.id, version=skill.version, part=part)
    return step_.model_copy(update={"invoked_skill": call_})


def wrong_start(skill, *later, tree=DASHBOARD_TREE):
    """The skill is called on the dashboard, whose issues have no button for a new one."""
    first = step(0, SITE, tree, [call("click", bid="2")], f"{SITE}/dashboard/issues")
    return trajectory(using(skill, first), *later)


def narrow(lib, traj):
    return narrowed(traj, clean_trajectory(traj), lib, WEB_PRIMITIVES, FIXED)


def test_a_skill_begun_on_the_wrong_page_learns_what_the_right_one_has():
    lib, skill = library_with(*new_issue())
    traj = wrong_start(skill, *new_issue(1))
    (version,) = narrow(lib, traj)
    assert version.parent.id == skill.id
    program = version.chain.program
    # The nearest controls; not the project's own name, nor what the dashboard has as well.
    assert [t.name for t in program.needs] == ["Repository", "Merge requests"]
    assert program.summary == skill.summary_key
    assert fits_page(program, PROJECT_TREE) and not fits_page(program, DASHBOARD_TREE)
    assert fits_page(skill.program, DASHBOARD_TREE)


@pytest.mark.parametrize("why", ["failed task", "not done later", "same page", "newer version"])
def test_without_evidence_there_is_no_new_version(why):
    lib, skill = library_with(*new_issue())
    traj = wrong_start(skill, *new_issue(1))
    if why == "failed task":
        traj = traj.model_copy(update={"outcome": "failure"})
        assert run_filter(lib, traj) == ()
        return
    if why == "not done later":
        traj = wrong_start(skill, new_issue(1)[0])
    if why == "same page":  # nothing tells the two pages apart
        traj = wrong_start(skill, *new_issue(1, tree=DASHBOARD_TREE, bid="2"))
    if why == "newer version":
        lib.add(skill.model_copy(update={**fresh(), "parent_id": skill.id, "version": 2}))
        assert lib.head(skill.id).version == 2
    assert narrow(lib, traj) == []


def fresh():
    call_ = call("click", bid="1")
    program = SubSkill(summary="x", domain="gitlab", page_url_pattern=f"{SITE}/*", calls=(call_,))
    return {"id": uuid4(), "status": SkillStatus.CANDIDATE, "program": program}


def test_what_the_verifier_rejected_does_not_change_a_skill():
    lib, skill = library_with(*new_issue())
    traj = wrong_start(skill, *new_issue(1))
    rejected = traj.steps[0].model_copy(update={"result": None})
    assert narrow(lib, traj.model_copy(update={"steps": (rejected, *traj.steps[1:])})) == []


def test_stopping_is_told_from_finishing_and_from_the_end_of_the_task():
    _, skill = library_with(*new_issue())
    a, b = new_issue()
    done = (using(skill, a), using(skill, b, 1))
    assert not stopped_early(done, 0, 2) and not stopped_early(done, 1, 2)
    assert stopped_early((using(skill, a), b), 0, 2)
    assert stopped_early((using(skill, a), using(skill, a)), 0, 2)  # begun again
    assert not stopped_early((using(skill, a),), 0, 2)


def test_a_skill_that_left_the_form_open_is_replaced_by_one_that_submits_it():
    lib, skill = library_with(*invite()[:2])
    a, b, *rest = invite("ann")
    traj = trajectory(using(skill, a), using(skill, b, 1), *rest)
    (version,) = completed(traj, learn(traj), lib)
    assert [c.target.name for c in version.chain.program.calls] == [
        "Members", "Username", "", "Invite",
    ]  # fmt: skip
    unused = trajectory(*invite("ann"))
    assert completed(unused, learn(unused), lib) == []
    whole, _ = library_with(*invite())
    assert completed(traj, learn(traj), whole) == []


# -- through the filter agent and the library -----------------------------------------------------


def run_filter(lib, traj):
    client = FakeLLMClient(
        lambda r: (
            {"summary": "Invites a member."}
            if r["messages"][0]["content"].startswith("You name")
            else {"thought": "", "skills": []}
        ),
        default=None,
    )
    ctx = AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.FILTER,
        llm=client.for_role(AgentRole.FILTER),
        board=BlackboardView(AgentRole.FILTER, lambda: None),
        caps=Capabilities(skills_read=ReadOnlySkills(lib), skills_write=WriteOnlySkills(lib)),
        registry=WEB_PRIMITIVES,
        config={"refine": {"enabled": True}, "chains": {"enabled": True}},
        log=logging.getLogger("test"),
    )
    rulings = tuple(f.ruling(subject_id=s.subskill.id) for s in traj.steps)
    return asyncio.run(EvolvingSFS(ctx).run(FilterInput(trajectory=traj, rulings=rulings)))


def test_the_new_version_replaces_the_old_one(tmp_path):
    lib, skill = library_with(*new_issue())
    lib = SkillLibrary(tmp_path / "skills.dat", min_support=1)
    lib.add(skill)
    traj = wrong_start(skill, *new_issue(1))
    (better,) = run_filter(lib, traj)  # and no second skill from the same steps
    assert (better.parent_id, better.version) == (skill.id, 2)
    assert [s.is_skill for s in plan_replay(traj, better).steps] == [False, True, True]
    again = SkillLibrary(lib.path, min_support=1)
    assert again.get(skill.id).status is SkillStatus.SUPERSEDED
    assert again.get(better.id).status is SkillStatus.ACTIVE


def test_learning_the_same_steps_again_supports_the_better_version():
    lib, skill = library_with(*new_issue())
    (better,) = run_filter(lib, wrong_start(skill, *new_issue(1)))
    run_filter(lib, trajectory(*new_issue()))
    assert len(lib.all()) == 2 and lib.support(better.id) == 2
    assert fingerprint(better) == fingerprint(skill)


def test_a_version_that_does_more_is_named_anew():
    lib, skill = library_with(*invite()[:2])
    a, b, *rest = invite("ann")
    (better,) = run_filter(lib, trajectory(using(skill, a), using(skill, b, 1), *rest))
    assert better.parent_id == skill.id and better.summary_key == "Invites a member."
    assert lib.get(skill.id).status is SkillStatus.SUPERSEDED


def test_a_skill_with_guards_gets_no_new_version():
    """A version cut from recorded steps would lose the guards (#72)."""
    _, skill = library_with(*new_issue())
    calls = list(skill.program.calls)
    calls[0] = calls[0].model_copy(
        update={"guard": f.guard(kind=GuardKind.USER_ANSWERED, input=None)}
    )
    guarded = f.skill(
        program=skill.program.model_copy(update={"calls": tuple(calls)}),
        summary_key=skill.summary_key,
        status=SkillStatus.ACTIVE,
    )
    lib = SkillLibrary(min_support=1)
    lib.add(guarded)
    assert narrow(lib, wrong_start(guarded, *new_issue(1))) == []
