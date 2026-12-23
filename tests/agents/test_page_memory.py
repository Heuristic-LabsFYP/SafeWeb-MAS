"""What the agent is told about screens and searches it has already been through."""

import asyncio

import factories as f
from test_llm_acting import act, agent, go, inp, prompt

from safeweb_mas.agents.page_memory import (
    circling,
    empty_searches,
    finds_nothing,
    render_seen,
    seen_elsewhere,
)
from safeweb_mas.schema import ExecutionResult, Observation, PrimitiveCall, ScrollPosition

URL = "http://gitlab.local/projects/new"
TOP = "[1] textbox 'Search labels'\n[2] LabelText ''\n\tStaticText 'Use template'"
LOW = "[7] strong ''\n\tStaticText 'Android'\n[8] LabelText ''\n\tStaticText 'Use template'"
DOWN = ("scroll", {"direction": "down"})
UP = ("scroll", {"direction": "up"})


def screen(tree=TOP, top=0, url=URL) -> Observation:
    pos = ScrollPosition(top=top, height=800, page_height=9600)
    return Observation(url=url, title="New", axtree_text=tree, scroll=pos)


def did(index, call, before, after):
    calls = (PrimitiveCall(primitive=call[0], args=call[1]),)
    return f.step(
        index=index,
        observation=before,
        subskill=f.subskill(calls=calls, inputs={}, outputs={}),
        result=ExecutionResult(ok=True, outputs={}, post_observation=after),
    )


def up_and_down(times):
    top, low, out = screen(), screen(LOW, 800), []
    for _ in range(times):
        out.append(did(len(out), DOWN, top, low))
        out.append(did(len(out), UP, low, top))
    return tuple(out)


def test_scrolling_in_circles_is_stopped():
    a, client = agent(act(DOWN), act(("click", {"bid": "2"})))
    out = go(a, inp(history=up_and_down(2), observation=screen()))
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
