"""What the agent is told about screens and searches it has already been through."""

import asyncio

import factories as f
from test_llm_acting import act, agent, go, inp, prompt

from safeweb_mas.agents.page_memory import (
    circling,
    empty_searches,
    finds_nothing,
    reading_note,
    render_seen,
    screens_to_unread,
    scrolled_past,
    seen_elsewhere,
)
from safeweb_mas.schema import ExecutionResult, Observation, PrimitiveCall, ScrollPosition

URL = "http://gitlab.local/projects/new"
TOP = "[1] textbox 'Search labels'\n[2] LabelText ''\n\tStaticText 'Use template'"
LOW = "[7] strong ''\n\tStaticText 'Android'\n[8] LabelText ''\n\tStaticText 'Use template'"
DOWN = ("scroll", {"direction": "down"})
UP = ("scroll", {"direction": "up"})


def screen(tree=TOP, top=0, url=URL, page=9600) -> Observation:
    pos = ScrollPosition(top=top, height=800, page_height=page)
    return Observation(url=url, title="New", axtree_text=tree, scroll=pos)


def did(index, call, before, after):
    calls = (PrimitiveCall(primitive=call[0], args=call[1]),)
    return f.step(
        index=index,
        observation=before,
        subskill=f.subskill(calls=calls, inputs={}, outputs={}),
        result=ExecutionResult(ok=True, outputs={}, post_observation=after),
    )


def up_and_down(times, page=9600):
    top, low, out = screen(page=page), screen(LOW, 800, page=page), []
    for _ in range(times):
        out.append(did(len(out), DOWN, top, low))
        out.append(did(len(out), UP, low, top))
    return tuple(out)


def test_scrolling_in_circles_is_stopped():
    a, client = agent(act(DOWN), act(("click", {"bid": "2"})))
    # The whole page has been read: there is nothing further down to go to.
    out = go(a, inp(history=up_and_down(2, 1600), observation=screen(page=1600)))
    assert out.subskill.primitive_names == ("click",)
    reason = client.wire.requests[1]["messages"][-1]["content"]
    assert "round in circles" in reason and "steps 1, 3" in reason
    assert "[1] textbox 'Search labels'" in reason  # a way on


def test_circles_are_found_however_long_they_are():
    screens = [screen(f"[{i}] link 'Row {i}'", i * 800) for i in range(8)]
    steps = []
    for _ in range(2):
        for i in range(7):
            steps.append(did(len(steps), DOWN, screens[i], screens[i + 1]))
        for i in range(7, 0, -1):
            steps.append(did(len(steps), UP, screens[i], screens[i - 1]))
    assert circling(tuple(steps), screens[0], "down", 2)
    assert circling(tuple(steps[:14]), screens[0], "down", 2) is None  # coming back once is fine


def test_reading_a_long_page_is_not_a_circle():
    screens = [screen(f"[{i}] link 'Row {i}'", i * 800) for i in range(12)]
    steps = tuple(did(i, DOWN, screens[i], screens[i + 1]) for i in range(11))
    a, _ = agent(act(DOWN))
    assert go(a, inp(history=steps, observation=screens[-1])).subskill is not None


def test_what_was_seen_on_another_screen_is_remembered():
    task = f.task(intent="Create a private Android repository using the right template")
    history = up_and_down(1)
    assert seen_elsewhere(history, screen(), task.intent) == [("Android", 800)]
    a, client = agent(act(("click", {"bid": "2"})))
    asyncio.run(a.run(inp(task=task, history=history, observation=screen())))
    text = prompt(client)
    assert '- "Android": about 800px further down, scroll down' in text
    assert render_seen([("X", -400)]) == '- "X": about 400px further up, scroll up'


def test_nothing_is_remembered_from_another_page_or_an_earlier_visit():
    away = screen("[9] link 'Android docs'", 0, "http://gitlab.local/help")
    history = (*up_and_down(1), did(2, ("click", {"bid": "9"}), away, screen()))
    assert seen_elsewhere(history, screen(), "Android template") == []


def test_a_word_in_every_label_does_not_count():
    many = "\n".join(f"[{i}] link 'Template {i}'" for i in range(9))
    history = (did(0, UP, screen(many, 800), screen()),)
    assert seen_elsewhere(history, screen(), "the right template") == []


EMPTY = "[3] searchbox 'Search branches'\n\tStaticText 'No matching results'"
FULL = "[3] searchbox 'Search branches'\n[4] link 'feature/debug'"


def search(index, text, after=EMPTY):
    return did(index, ("type", {"bid": "3", "text": text}), screen(FULL), screen(after))


def test_an_empty_search_is_noted_and_refused_after_a_second_try():
    assert finds_nothing(screen(EMPTY)) and not finds_nothing(screen(FULL))
    again = act(("type", {"bid": "3", "text": "Build time  debug"}))
    a, client = agent(again)
    out = go(a, inp(history=(search(0, "build time debug"),), observation=screen(EMPTY)))
    assert out.subskill is not None  # a slow list deserves a second look
    assert 'found nothing: "build time debug"' in prompt(client)
    assert "The list is empty now" in prompt(client)

    twice = tuple(search(i, "build time debug") for i in range(2))
    a, client = agent(again, act(("type", {"bid": "3", "text": "debug"})))
    out = go(a, inp(history=twice, observation=screen(EMPTY)))
    assert out.subskill.calls[0].args["text"] == "debug"
    assert "already found nothing" in client.wire.requests[1]["messages"][-1]["content"]


def test_a_person_already_added_is_not_reported_as_missing():
    history = (search(0, "ann", FULL), search(1, "ann"), search(2, "ann"))
    assert empty_searches(history) == []


def test_a_label_that_only_mentions_results_is_not_an_empty_search():
    assert not finds_nothing(screen("[5] link 'Search results'"))


def ways(*directions, height=9600):
    """The steps of scrolling a page in these directions, and the screen it ends on."""
    here, steps = 0, []
    for d in directions:
        there = here + (800 if d == "down" else -800)
        a, b = (screen(f"[{y}] link 'Row {y}'", y, page=height) for y in (here, there))
        steps.append(did(len(steps), ("scroll", {"direction": d}), a, b))
        here = there
    return tuple(steps), screen(f"[{here}] link 'Row {here}'", here, page=height)


def test_going_back_up_a_second_time_reads_on_instead():
    history, here = ways("down", "down", "up", "down")
    assert screens_to_unread(history, here, "up", 2) == 1
    a, client = agent(act(UP))
    out = go(a, inp(history=history, observation=here))
    assert [c.args for c in out.subskill.calls] == [{"direction": "down"}]
    assert len(client.wire.requests) == 1 and out.subskill.summary.startswith("Read on")


def test_reading_on_skips_the_screens_already_seen():
    # Read to 3200, then back to 800, and scrolled down from there twice.
    history, here = ways("down", "down", "down", "up", "up", "down", "up")
    assert here.scroll.top == 800
    assert screens_to_unread(history, here, "down", 2) == 3


def test_turning_back_once_is_allowed():
    history, here = ways("down", "down")
    assert screens_to_unread(history, here, "up", 2) is None
    history, here = ways("down", "down", "up")
    assert screens_to_unread(history, here, "up", 2) is None  # still the same way
    assert screens_to_unread(history, here, "down", 2) is None


def test_a_page_read_to_the_end_may_be_scrolled_back():
    history, here = ways("down", "up", "down", height=1600)
    assert screens_to_unread(history, here, "up", 2) is None
    assert "whole page" in reading_note(history, here)


def test_a_page_that_does_not_move_is_not_scrolled_for_ever():
    here = screen()
    history = tuple(did(i, DOWN, here, here) for i in range(2))
    assert screens_to_unread(history, here, "down", 2) is None


def test_the_agent_is_told_how_far_it_has_read():
    history, here = ways("down", "down", "up")
    assert "down to 2400px of 9600px" in reading_note(history, here)
    assert reading_note((), here) is None
    a, client = agent(act(DOWN))
    go(a, inp(history=history, observation=here))
    assert "down to 2400px of 9600px" in prompt(client)
    # Doing something else on the page may change it, so reading starts again.
    click = did(9, ("click", {"bid": "1"}), here, here)
    assert reading_note((*history, click), here) is None


FIRST = (
    "[1] heading 'Contributors'\nStaticText 'Ann, 85 commits'\nStaticText '12'\nStaticText 'Oct 3'"
)
SECOND = "[1] heading 'Contributors'\nStaticText 'Bob, 8 commits'"


def test_the_screens_scrolled_past_are_part_of_the_answer():
    first, second = screen(FIRST, 0), screen(SECOND, 720)
    history = (did(0, DOWN, first, second),)
    past = scrolled_past(history, second)
    assert past == "Screen at 0px: Ann, 85 commits | Oct 3"  # no axis ticks, nothing shown now
    a, client = agent(act(("click", {"bid": "1"})))
    go(a, inp(history=history, observation=second))
    assert "that you scrolled past" in prompt(client) and "Ann, 85 commits" in prompt(client)


def test_nothing_was_scrolled_past_on_the_first_screen_and_long_pages_are_cut():
    assert scrolled_past((), screen(FIRST)) is None
    long = [
        screen("\n".join(f"StaticText 'entry {i} of screen {n}'" for i in range(200)), 720 * n)
        for n in range(4)
    ]
    history = tuple(did(n, DOWN, long[n], long[n + 1]) for n in range(3))
    past = scrolled_past(history, long[3], limit=900)
    assert len(past) < 1000 and all(f"Screen at {720 * n}px" in past for n in range(3))
