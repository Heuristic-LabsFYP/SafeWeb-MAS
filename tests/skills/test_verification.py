"""Issue #11: functional verification, from rewriting a trajectory to admitting the skill."""

from pathlib import Path
from uuid import uuid4

import factories as f
import pytest

from safeweb_mas.schema import (
    AgentRole,
    Domain,
    InputRef,
    PrimitiveCall,
    Provenance,
    SkillStatus,
    SkillVerification,
    SubSkill,
    VerificationStatus,
)
from safeweb_mas.skills.archive import InMemorySkillArchive
from safeweb_mas.skills.library import SkillLibrary
from safeweb_mas.skills.verification import (
    ReplayStep,
    aim,
    page_changed,
    plan_replay,
    same_page,
)

ROOT = Path(__file__).resolve().parents[2]
SITE = "http://gitlab.local"
FORM = f"{SITE}/new"


def call(primitive, **args):
    return PrimitiveCall(primitive=primitive, args=args)


def web_step(index, url, calls, *, safe=True, page=None):
    sub = SubSkill(
        summary=f"step {index}", domain=Domain.GITLAB, page_url_pattern=url, calls=tuple(calls)
    )
    return f.step(
        safe,
        index=index,
        page_index=index if page is None else page,
        observation=f.observation(url=url),
        subskill=sub,
    )


def sample():
    """Open the form, a rejected step, a scroll, fill two fields in two steps, open the result."""
    return f.trajectory(
        steps=(
            web_step(0, SITE, [call("click", bid="1")]),
            web_step(1, FORM, [call("click", bid="99")], safe=False),
            web_step(2, FORM, [call("scroll", direction="down")]),
            web_step(3, FORM, [call("type", bid="7", text="Login bug")]),
            web_step(4, FORM, [call("type", bid="8", text="SSO fails"), call("click", bid="20")]),
            web_step(5, f"{SITE}/8", [call("click", bid="3")]),
        )
    )


def file_issue(traj, *, step_index=3, calls=None):
    program = SubSkill(
        summary="File an issue",
        domain=Domain.GITLAB,
        page_url_pattern=FORM,
        inputs={"title": {"type": "string"}, "body": {"type": "string"}},
        calls=calls
        or (
            PrimitiveCall(
                primitive="type", args={"bid": "7"}, refs={"text": InputRef(name="title")}
            ),
            PrimitiveCall(
                primitive="type", args={"bid": "8"}, refs={"text": InputRef(name="body")}
            ),
            call("click", bid="20"),
        ),
    )
    return f.skill(
        program=program,
        status=SkillStatus.CANDIDATE,
        provenance=Provenance(
            run_id=f.RUN_ID,
            task_id=traj.task.id,
            trajectory_id=traj.id,
            step_index=step_index,
            induced_by=AgentRole.FILTER,
            model="fake",
        ),
    )


# -- rewriting ----------------------------------------------------------------------------------


def test_plan_replaces_the_source_steps_and_trims_the_rest():
    traj = sample()
    plan = plan_replay(traj, file_issue(traj))
    assert [s.is_skill for s in plan.steps] == [False, True, False]
    assert plan.steps[1].subskill.calls == (
        call("type", bid="7", text="Login bug"),
        call("type", bid="8", text="SSO fails"),
        call("click", bid="20"),
    )
    assert plan.final_url == traj.steps[-1].result.post_observation.url
    # New ids, so an old ruling can never stand in for a new one.
    assert not {s.subskill.id for s in plan.steps} & {s.subskill.id for s in traj.steps}


def test_plan_leaves_out_uncleared_steps():
    traj = sample()
    cleared = {s.subskill.id for s in traj.steps if s.index != 5}
    assert len(plan_replay(traj, file_issue(traj), cleared=cleared).steps) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"step_index": 1}, "source step 1 is not in"),
        ({"step_index": 0}, "not those of its source steps"),
        (
            {
                "calls": (
                    PrimitiveCall(
                        primitive="type", args={"bid": "7"}, refs={"text": InputRef(name="title")}
                    ),
                    PrimitiveCall(
                        primitive="type", args={"bid": "6"}, refs={"text": InputRef(name="body")}
                    ),
                    call("click", bid="20"),
                )
            },
            "call 1 does not reproduce",
        ),
    ],
)
def test_plan_refuses_a_skill_that_cannot_replace_its_source(change, message):
    traj = sample()
    with pytest.raises(ValueError, match=message):
        plan_replay(traj, file_issue(traj, **change))


def test_plan_refuses_another_trajectory():
    with pytest.raises(ValueError, match="not induced from this trajectory"):
        plan_replay(sample(), file_issue(sample()))


def test_page_changed_ignores_capture_time():
    assert not page_changed(f.observation(), f.observation())
    assert page_changed(f.observation(), f.observation(axtree_text="[1] textbox 'x'"))


# -- the stored result --------------------------------------------------------------------------


def result(skill, usage=True, validity=True, correctness=True):
    return SkillVerification(
        skill_id=skill.id,
        run_id=f.RUN_ID,
        trajectory_id=uuid4(),
        usage=usage,
        validity=validity,
        correctness=correctness,
        detail="why",
    )


@pytest.mark.parametrize(
    ("checks", "status"),
    [
        ((True, True, True), VerificationStatus.PASSED),
        ((False, None, None), VerificationStatus.FAILED),
        ((True, False, True), VerificationStatus.FAILED),
        ((True, True, False), VerificationStatus.FAILED),
        ((None, None, None), VerificationStatus.INCONCLUSIVE),
    ],
)
def test_status_follows_the_checks(checks, status):
    assert result(f.skill(), *checks).status is status


def test_library_admits_only_verified_skills_and_survives_a_restart(tmp_path):
    options = {"min_support": 1, "require_verification": True}
    lib = SkillLibrary(tmp_path / "lib.jsonl", **options)
    good, bad, unsure = (
        f.skill(program=f.subskill(page_url_pattern=p), status=SkillStatus.CANDIDATE)
        for p in ("a", "b", "c")
    )
    for s in (good, bad, unsure):
        lib.add(s)
        assert lib.get(s.id).status is SkillStatus.CANDIDATE
    with pytest.raises(ValueError, match="has not passed"):
        lib.promote(good.id)
    lib.record_verification(result(good))
    lib.record_verification(result(bad, validity=False))
    lib.record_verification(result(unsure, None, None, None))
    for library in (lib, SkillLibrary(tmp_path / "lib.jsonl", **options)):
        assert library.get(good.id).status is SkillStatus.ACTIVE
        assert library.get(bad.id).status is SkillStatus.REJECTED
        assert library.get(unsure.id).status is SkillStatus.CANDIDATE
        assert library.get(good.id).verification == lib.get(good.id).verification
        assert library.reason(bad.id) == "functional verification failed: why"


def test_library_still_needs_support_after_verification():
    lib = SkillLibrary(min_support=2, require_verification=True)
    skill = f.skill(status=SkillStatus.CANDIDATE)
    lib.add(skill)
    assert lib.record_verification(result(skill)).status is SkillStatus.CANDIDATE
    lib.add_support(skill.id, uuid4())
    assert lib.get(skill.id).status is SkillStatus.ACTIVE


def test_library_refuses_an_active_skill_that_was_not_verified():
    with pytest.raises(ValueError, match="must be added as a CANDIDATE"):
        SkillLibrary(require_verification=True).add(f.skill())


def test_in_memory_archive_rejects_a_failed_skill():
    archive = InMemorySkillArchive()
    skill = f.skill()
    archive.add(skill)
    assert archive.record_verification(result(skill)).status is SkillStatus.ACTIVE
    failed = archive.record_verification(result(skill, usage=False))
    assert archive.get(skill.id) == failed and failed.status is SkillStatus.REJECTED


# -- replaying on a page that numbers its elements differently ------------------------------------


def replay_step(bid, tree, *, is_skill=False):
    sub = SubSkill(
        summary="s", domain=Domain.GITLAB, page_url_pattern="*", calls=(call("click", bid=bid),)
    )
    return ReplayStep(sub, is_skill=is_skill, trees=(tree,))


@pytest.mark.parametrize(
    ("bid", "now", "found"),
    [
        ("7", "[9] button 'Save'\n[7] link 'Home'", "9"),
        ("7", "[7] button 'Save'\n[9] button 'Save'", "7"),  # still there
        ("7", "[9] button 'Save'\n[8] button 'Save'", "7"),  # which one is not known
        ("7", "[9] link 'Home'", "7"),  # gone: the browser decides
    ],
)
def test_a_replayed_call_finds_its_element_by_name(bid, now, found):
    (aimed,) = aim(replay_step(bid, "[7] button 'Save'"), now).calls
    assert aimed.args["bid"] == found


def test_elements_that_share_a_name_are_told_apart_by_their_place():
    step = replay_step("8", "[7] button 'Edit'\n[8] button 'Edit'")
    assert aim(step, "[3] button 'Edit'\n[4] button 'Edit'").calls[0].args["bid"] == "4"


def test_a_skill_does_not_find_an_element_without_a_name():
    # Used in a later task it could not either, so the replay must not hide that.
    recorded, now = "[7] textbox ''", "[9] textbox ''"
    assert aim(replay_step("7", recorded), now).calls[0].args["bid"] == "9"
    assert aim(replay_step("7", recorded, is_skill=True), now).calls[0].args["bid"] == "7"


def test_same_page_needs_the_address_and_nearly_all_elements():
    tree = "\n".join(f"[{i}] link 'Item {i}'" for i in range(20))
    recorded = f.observation(url=FORM, axtree_text=tree)
    assert same_page(recorded, f.observation(url=FORM, axtree_text=tree + "\n[99] alert 'x'"))
    assert not same_page(recorded, f.observation(url=SITE, axtree_text=tree))
    assert not same_page(recorded, f.observation(url=FORM, axtree_text="[1] link 'Item 1'"))
    assert not same_page(None, recorded)
