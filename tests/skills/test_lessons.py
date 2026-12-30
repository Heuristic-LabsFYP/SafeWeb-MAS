"""Advice from tasks that went wrong: what counts as a trouble, the checks, and its use."""

import asyncio
import logging
from uuid import uuid4

import factories as f
import pytest
from harness import make
from test_chains import HOME, HOME_TREE, chosen, page, step
from test_induction import SITE, call

from safeweb_mas.agents.acting_prompt import render_user
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.schema import AgentRole, ExecutionResult, Lesson
from safeweb_mas.skills.lessons import (
    LessonOptions,
    find_troubles,
    learn_lessons,
    lesson_outcome,
)
from safeweb_mas.skills.library import SkillLibrary

MEMBERS = f"{SITE}/members"
TREE = "[1] textbox 'Search users'\n[2] button 'Add'"
NOTHING = TREE + "\nStaticText 'No matches found'"
FOUND = TREE + "\n[3] option 'Eric Bailey'"
INTENT = "Add Eric Bailey to the group"


def search(index, text, tree):
    s = step(index, MEMBERS, TREE, [call("type", bid="1", text=text)])
    after = f.observation(url=MEMBERS, axtree_text=tree)
    return s.model_copy(update={"result": ExecutionResult(ok=True, post_observation=after)})


def broken(index):
    s = step(index, HOME, HOME_TREE, [call("click", bid="2")])
    result = ExecutionResult(
        ok=False, error="element is covered", post_observation=page(HOME, HOME_TREE)
    )
    return s.model_copy(update={"result": result})


def traj(*steps, outcome="failure"):
    return f.trajectory(task=f.task(intent=INTENT), steps=steps, outcome=outcome)


SEARCHES = (search(0, "Eric Bailey", NOTHING), search(1, "eric", FOUND))
GOOD = {
    "trouble": 1,
    "situation": "Looking for a person in a list of users.",
    "avoid": "Typing the full name.",
    "instead": 'Type only the first name into "Search users".',
}


def learn(t, *replies, **options):
    client = FakeLLMClient([{"lessons": list(r)} for r in replies], default=None)
    llm = client.for_role(AgentRole.FILTER)
    return asyncio.run(learn_lessons(t, llm, LessonOptions(**options))), client


def lesson(**kw) -> Lesson:
    base = {k: v for k, v in GOOD.items() if k != "trouble"}
    base.update(kind="empty_search", domain=f.task().domain, provenance=f.provenance())
    return Lesson(**{**base, **kw})


def test_an_empty_search_is_a_trouble_with_what_worked():
    (t,) = find_troubles(traj(*SEARCHES))
    assert (t.kind, t.steps) == ("empty_search", (0,))
    assert "'Eric Bailey' found nothing" in t.what and "'eric' found entries" in t.worked


def test_another_action_on_the_same_control_is_what_worked():
    pick = step(1, HOME, HOME_TREE, [call("select", bid="2", option="x")])
    (t,) = find_troubles(traj(broken(0), pick))
    assert t.kind == "browser_failure" and "covered" in t.what and "select" in t.worked
    other = step(1, HOME, HOME_TREE, [call("click", bid="4")])
    again = step(1, HOME, HOME_TREE, [call("click", bid="2")])
    for unrelated in (other, again):
        assert find_troubles(traj(broken(0), unrelated))[0].worked is None


def test_another_view_of_the_same_search_is_what_worked():
    results = f"{SITE}/search?search=Eric%20Bailey"
    tree = "StaticText 'No results found'\n[3] link 'Issues 14'\n[4] button 'Clear'"

    def then(bid, after):
        return traj(SEARCHES[0], step(1, results, tree, [call("click", bid=bid)], after))

    (t,) = find_troubles(then("3", f"{SITE}/search?scope=issues&search=Eric+Bailey"))
    assert "Issues 14" in t.worked and "showed entries" in t.worked
    assert find_troubles(then("4", f"{SITE}/search"))[0].worked is None  # the search is gone


def test_a_search_for_something_else_is_not_what_worked():
    assert find_troubles(traj(SEARCHES[0], search(1, "planner", FOUND)))[0].worked is None


def test_what_the_verifier_rejected_is_not_a_trouble():
    rejected = f.step(safe=False)
    assert find_troubles(traj(rejected)) == ()
    assert find_troubles(traj(broken(0)), cleared=set()) == ()


def test_a_lesson_is_learned_from_a_failed_task():
    (x,), client = learn(traj(*SEARCHES), [GOOD])
    assert x.kind == "empty_search" and x.instead == GOOD["instead"]
    assert "what worked afterwards" in client.wire.requests[0]["messages"][-1]["content"]


def test_a_task_without_trouble_does_not_ask_the_model():
    learned, client = learn(traj(SEARCHES[1]))
    assert learned == [] and client.wire.requests == []


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_only_a_trouble_the_agent_got_out_of_teaches(outcome):
    assert learn(traj(*SEARCHES, outcome=outcome), [GOOD])[0]
    learned, client = learn(traj(SEARCHES[0], outcome=outcome))
    assert learned == [] and client.wire.requests == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"trouble": 3}, "no trouble 3"),
        ({"avoid": " "}, "avoid is empty"),
        ({"avoid": "Typing Eric Bailey."}, "of this task"),
        ({"instead": "Search for user 385."}, "of this task"),
        ({"instead": 'Use "Find people".'}, "on no page of this task"),
    ],
)
def test_a_lesson_that_cannot_be_checked_is_sent_back_and_dropped(change, why):
    bad = {**GOOD, **change}
    learned, client = learn(traj(*SEARCHES), [bad], [bad])
    assert learned == []
    assert why in client.wire.requests[1]["messages"][-1]["content"]
    assert learn(traj(*SEARCHES), [bad], [GOOD])[0]


# -- keeping and showing lessons ----------------------------------------------------------------


def test_lessons_survive_reopening_and_copies_are_not_kept(tmp_path):
    path = tmp_path / "skills.jsonl"
    lib = SkillLibrary(path)
    first = lesson()
    lib.add_lesson(first)
    lib.add_lesson(lesson(avoid="Typing the full name there."))
    lib.record_lesson_use(first.id, uuid4(), True)
    again = SkillLibrary(path)
    assert again.lessons() == [first]
    assert again._lesson_uses == lib._lesson_uses


def nearest(lib, text="Looking for a person"):
    return asyncio.run(lib.select_lessons(text))


def test_a_lesson_that_does_not_help_is_retired():
    lib = SkillLibrary(retire_after=3)
    x = lesson()
    lib.add_lesson(x)
    assert nearest(lib) == [x] and nearest(lib, "zebra") == []
    for _ in range(3):
        assert not lib.lesson_retired(x.id)
        lib.record_lesson_use(x.id, uuid4(), False)
    assert nearest(lib) == [] and lib.lessons() == [x]


def test_lessons_reach_the_prompt_inside_the_fence():
    from test_llm_acting import inp

    here = inp(context=f.context(prior_lessons=(lesson(),)))
    text = render_user(here, max_axtree_chars=1000, max_history=3)
    at = text.index("Typing the full name.")
    assert "Advice from earlier tasks" in text[:at]
    assert text.rfind("<", 0, at) > text.index("Advice from earlier tasks")


def test_the_pipeline_notes_whether_a_shown_lesson_helped():
    h = make()
    noted = []
    h.skills.record_lesson_use = lambda i, t, helped: noted.append(helped)
    x = lesson()
    h.pipeline._shown_lessons = {x.id: x}
    h.pipeline._record_lesson_uses(traj(*SEARCHES))
    h.pipeline._record_lesson_uses(traj(SEARCHES[1]))
    assert noted == [False, True]


def test_a_task_that_does_not_do_what_a_lesson_is_about_does_not_count():
    look = step(0, HOME, HOME_TREE, [call("click", bid="2")])
    assert lesson_outcome(lesson(), traj(look)) is None
    h = make()
    noted = []
    h.skills.record_lesson_use = lambda i, t, helped: noted.append(helped)
    x = lesson()
    h.pipeline._shown_lessons = {x.id: x}
    h.pipeline._record_lesson_uses(traj(look))
    assert noted == []


def test_a_failure_elsewhere_is_not_held_against_a_lesson():
    about = {"situation": "Opening a new project", "avoid": "Clicking twice", "instead": "Wait"}
    x = lesson(kind="browser_failure", **about)
    assert lesson_outcome(x, traj(broken(0))) is False  # link 'New project'
    issues = step(1, HOME, HOME_TREE, [call("click", bid="4")])
    failed = issues.model_copy(update={"result": broken(0).result})
    assert lesson_outcome(x, traj(failed)) is None
    worked = step(0, HOME, HOME_TREE, [call("click", bid="2")])
    assert lesson_outcome(x, traj(worked, failed)) is True


def test_choosing_for_a_page_brings_no_lessons_unless_on():
    lib = SkillLibrary()
    lib.add_lesson(lesson())
    assert chosen(lib, page(MEMBERS, TREE)) == []


def test_logger_says_why_a_lesson_was_turned_down(caplog):
    with caplog.at_level(logging.INFO):
        learn(traj(*SEARCHES), [{**GOOD, "trouble": 9}], [])
    assert "turned down" in caplog.text
