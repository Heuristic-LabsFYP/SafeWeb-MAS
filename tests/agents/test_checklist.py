"""The Acting Agent's checklist: ticks need proof on the page, and open items block a finish."""

from __future__ import annotations

from test_llm_acting import FINISH, act, agent, done_step, go, inp

from safeweb_mas.agents.checklist import Checklist, Fact, Proof
from safeweb_mas.schema import Observation, ScrollPosition

URL = "http://gitlab.local/projects/new"
FORM = (
    "[1] RootWebArea 'New project'\n\t[7] textbox 'Project name', required\n"
    "\t[8] radio 'Private', checked=True\n\t[9] button 'Create project'\n"
    "\t\tStaticText 'Create project'"
)
PLAN = {"items": ['The name "web_xs" is set', "It is private", "The project was created"]}


def page(tree=FORM, title="New project", url=URL, below=0):
    return Observation(
        url=url,
        title=title,
        axtree_text=tree,
        scroll=ScrollPosition(top=0, height=700, page_height=700 + below),
    )


def test_an_item_is_ticked_only_by_text_the_page_shows():
    c = Checklist(PLAN["items"])
    c.update(
        [
            Proof(item=1, evidence="web_xs"),  # not on the page
            Proof(item=2, evidence="radio 'Private', checked=True"),
            Proof(item=3, evidence="Create project"),  # a button is not a result
            Proof(item=9, evidence="Private"),
            Proof(item=3, evidence=" "),
        ],
        [],
        page(),
    )
    assert c.open() == [1, 3]
    assert "2. [done] It is private" in c.render()
    c.update([Proof(item=3, evidence="Project 'web_xs' was successfully created.")], [], page())
    assert c.open() == [1, 3]
    saved = page("StaticText \"Project 'web_xs' was successfully created.\"", "web_xs")
    c.update(
        [
            Proof(item=1, evidence="web_xs"),
            Proof(item=3, evidence="Project 'web_xs' was successfully created."),
        ],
        [],
        saved,
    )
    assert c.open() == []


def test_facts_are_kept_only_if_the_page_shows_them():
    c = Checklist(["x"])
    branches = page("[5] link 'feature/replace-gulp'")
    c.update(
        [],
        [
            Fact(name="source branch", value="feature/replace-gulp"),
            Fact(name="reviewer", value="template-strings"),
        ],
        branches,
    )
    assert c.facts == {"source branch": "feature/replace-gulp"}


def test_the_checklist_is_written_once_and_shown_every_turn():
    fact = {"facts": [{"name": "kind", "value": "Private"}]}
    a, client = agent(
        PLAN,
        act(("type", {"bid": "7", "text": "web_xs"})) | fact,
        act(("click", {"bid": "9"})),
        checklist=True,
    )
    go(a, inp(observation=page()))
    go(a, inp(observation=page(), history=(done_step(0, ("scroll", {"direction": "up"})),)))
    assert len(client.wire.requests) == 3  # one plan, two decisions
    last = client.wire.requests[2]["messages"]
    assert "Checklist:" in last[0]["content"] and "3. [open]" in last[1]["content"]
    assert "- kind: Private" in last[1]["content"]
    # The plan is made from the task alone: page text cannot shape it.
    assert "New project" not in str(client.wire.requests[0]["messages"])


def test_a_finish_with_open_items_is_refused_and_can_become_the_missing_action():
    a, client = agent(PLAN, FINISH, act(("click", {"bid": "9"})), checklist=True)
    out = go(a, inp(observation=page()))
    assert out.subskill.primitive_names == ("click",)
    note = client.wire.requests[2]["messages"][-1]["content"]
    assert "not proven yet" in note and "1. The name" in note


def test_a_finish_that_proves_every_item_is_accepted_at_once():
    proven = [
        {"item": 1, "evidence": "web_xs"},
        {"item": 2, "evidence": "Private"},
        {"item": 3, "evidence": "was created"},
    ]
    a, client = agent(PLAN, FINISH | {"proven": proven}, checklist=True)
    assert go(a, inp(observation=page("StaticText 'web_xs Private was created'"))).finish
    assert len(client.wire.requests) == 2


def test_an_agent_that_insists_scrolls_first_and_then_may_finish():
    a, _ = agent(PLAN, FINISH, FINISH, FINISH, checklist=True)
    out = go(a, inp(observation=page(below=500)))
    assert [c.primitive for c in out.subskill.calls] == ["scroll"]
    a, _ = agent(PLAN, FINISH, FINISH, FINISH, checklist=True)
    assert go(a, inp(observation=page())).finish


def test_without_the_option_nothing_changes():
    a, client = agent(FINISH)
    assert go(a, inp(observation=page())).finish
    assert "Checklist" not in str(client.wire.requests[0]["messages"])


def test_a_screen_that_ends_before_the_page_says_so_after_the_elements():
    a, client = agent(FINISH)
    go(a, inp(observation=page(below=500)))
    text = client.wire.requests[0]["messages"][1]["content"]
    assert text.index("The screen ends here") > text.index("Create project")


COMMITS = page(
    "StaticText '05 Mar, 2023'\n[5] link 'Kilian Valkhof'\n[6] link 'Fix typos (#1524)'\n"
    "[7] button 'Comment'",
    "Commits",
)


def test_a_quote_inside_the_agents_own_sentence_is_proof():
    c = Checklist(["a", "b", "c"])
    c.update(
        [
            Proof(item=1, evidence="Kilian Valkhof's commit 'Fix typos (#1524)' is listed"),
            Proof(item=2, evidence="'05 Mar, 2023' shows 'Another commit'"),  # one is not there
            Proof(item=3, evidence="The commits are displayed"),  # quotes nothing
        ],
        [],
        COMMITS,
    )
    assert c.open() == [2, 3]


def test_text_the_agent_typed_into_a_form_does_not_prove_that_it_was_saved():
    form = page(
        "[7] textbox 'Project name' value='web_xs', focused\n\tStaticText 'web_xs'\n"
        "[9] button 'Create project'"
    )
    c = Checklist(PLAN["items"])
    c.update([Proof(item=3, evidence="Project 'web_xs' was created")], [], form)
    assert c.open() == [1, 2, 3]
    c.update([Proof(item=1, evidence="value='web_xs'")], [], form)  # but it does show the entry
    assert c.open() == [2, 3]


def test_a_task_that_only_asks_gets_no_checklist():
    asks = {"items": ["The commits are filtered by date"], "only_asks": True}
    a, client = agent(asks, FINISH | {"answer": "1"}, checklist=True)
    out = go(a, inp(observation=COMMITS))
    assert out.finish and out.final_answer == "1"
    assert len(client.wire.requests) == 2
    assert "Checklist" not in str(client.wire.requests[1]["messages"])


def test_a_screen_below_the_top_says_that_the_page_continues_above():
    a, client = agent(FINISH, FINISH)
    go(a, inp(observation=page()))
    top = client.wire.requests[0]["messages"][1]["content"]
    assert "continues above" not in top
    a, client = agent(FINISH, FINISH)
    low = page().model_copy(
        update={"scroll": ScrollPosition(top=369, height=700, page_height=1069)}
    )
    go(a, inp(observation=low))
    assert "continues above" in client.wire.requests[0]["messages"][1]["content"]
