"""The review of a finish: it judges the screens, not the agent's word."""

from __future__ import annotations

from test_llm_acting import FINISH, act, agent, done_step, go, inp

from safeweb_mas.agents.llm_acting import MAX_REVIEWS
from safeweb_mas.agents.review import Part, Review, obvious, review_messages, search_note
from safeweb_mas.schema import Observation

ISSUES = "http://gitlab.local/a/b/-/issues"
CLICK = act(("click", {"bid": "9"}))


def verdict(met: bool) -> dict:
    return {
        "parts": [{"part": "primer is assigned", "shown": "Assignee: none", "met": met}],
        "todo": "" if met else "Assign primer",
    }


def page(url=ISSUES, tree="[1] RootWebArea 'Issues'\n\t[9] button 'Edit'"):
    return Observation(url=url, title="Issues", axtree_text=tree)


def searched_for(text, url, tree="[1] RootWebArea 'Issues'\n\t[9] link 'Some issue'"):
    step = done_step(0, ("type", {"bid": "7", "text": text, "press_enter": True}))
    return inp(observation=page(url, tree), history=(step,))


def test_a_confirmed_finish_is_accepted():
    a, client = agent(FINISH, verdict(True), review_finish=True)
    assert go(a, inp(observation=page())).finish
    assert len(client.wire.requests) == 2


def test_a_finish_the_screens_do_not_confirm_becomes_the_missing_action():
    a, client = agent(FINISH, verdict(False), CLICK, CLICK, review_finish=True)
    assert go(a, inp(observation=page())).subskill.primitive_names == ("click",)
    note = client.wire.requests[2]["messages"][-1]["content"]
    assert "Assignee: none" in note and "Still to do: Assign primer" in note
    # The finding is still shown on the next turn.
    go(a, inp(observation=page(), history=(done_step(0, ("click", {"bid": "9"})),)))
    assert "Assign primer" in client.wire.requests[3]["messages"][-1]["content"]


def test_a_finish_that_is_never_confirmed_does_not_count_as_done():
    # One review: the screen does not change while the agent insists.
    replies = [FINISH, verdict(False), *[FINISH] * MAX_REVIEWS]
    a, client = agent(*replies, review_finish=True)
    out = go(a, inp(observation=page()))
    assert out.give_up and not out.finish
    assert out.final_answer == FINISH.get("answer")
    assert len(client.wire.requests) == len(replies)


def test_a_new_task_starts_without_the_last_finding():
    a, client = agent(FINISH, verdict(False), CLICK, CLICK, review_finish=True)
    go(a, inp(observation=page()))
    go(a, inp(observation=page()))
    assert "Assign primer" not in str(client.wire.requests[3]["messages"])


def test_the_reviewer_does_not_see_the_agents_reasoning():
    a, client = agent(FINISH | {"thought": "SECRET REASON"}, verdict(True), review_finish=True)
    go(a, inp(observation=page()))
    assert "SECRET REASON" not in str(client.wire.requests[1]["messages"])


def test_results_of_a_text_search_are_named_as_such():
    found = searched_for("Help", ISSUES + "/?search=help&state=opened")
    assert 'text search for "help"' in search_note(found)
    assert "Recorded by the system" in review_messages(found, "done")[1].content
    assert search_note(searched_for("help", ISSUES + "?label_name[]=help+wanted")) is None
    assert obvious(found) is None


def test_an_empty_search_is_turned_down_without_asking_the_model():
    empty = (
        "[1] RootWebArea 'Search'\n\t[9] link 'Commits'\n"
        '\t[3] heading "We couldn\'t find any commits matching x"'
    )
    where = searched_for("2023-01-03", "http://gitlab.local/search?search=2023-01-03", empty)
    a, client = agent(FINISH, CLICK, review_finish=True)
    assert go(a, where).subskill is not None
    assert len(client.wire.requests) == 2


def test_every_part_has_to_be_met():
    yes, no = Part(part="a", shown="x", met=True), Part(part="b", shown="", met=False)
    assert Review(parts=[yes]).done and not Review(parts=[yes, no]).done


def saved(tree):
    """The agent typed a value and pressed the button; the page kept its address."""
    calls = ("type", {"bid": "7", "text": "Resting"}), ("click", {"bid": "9"})
    return inp(observation=page(tree=tree), history=(done_step(0, *calls, url=ISSUES),))


def test_the_review_and_not_the_checklist_decides_on_a_finish():
    plan = {"items": ["The settings page is open", "The status is saved"], "only_asks": False}
    a, client = agent(plan, FINISH, verdict(True), checklist=True, review_finish=True)
    assert go(a, saved("[1] link 'Byte Blaze Resting'")).finish
    assert len(client.wire.requests) == 3  # the plan, one finish, one review
    told = client.wire.requests[1]["messages"][0]["content"]
    assert 'reply "finish" at once' in told and "while an item is open" not in told


def test_the_reviewer_is_told_what_the_last_screen_does_not_show():
    a, client = agent(FINISH, verdict(False), CLICK, review_finish=True)
    assert go(a, saved("[9] link 'Byte Blaze'")).subskill is not None
    assert 'does not show them: "Resting"' in client.wire.requests[1]["messages"][1]["content"]


def test_a_form_that_still_holds_the_text_is_not_reviewed_yet():
    a, client = agent(FINISH, CLICK, review_finish=True)
    out = go(a, saved("[7] textbox 'Status' value='Resting'\n[9] button 'Save'"))
    assert out.subskill.primitive_names == ("click",)
    assert "may not have been submitted" in client.wire.requests[1]["messages"][-1]["content"]
