"""Skills of a few steps that go across pages, and choosing skills again on every page."""

import asyncio
from dataclasses import replace

import factories as f
import pytest
from test_induction import SITE, call
from test_library import act_input, acting_agent, use_skill
from test_whole_form import FORM, START, form, step

from safeweb_mas.agents.acting_prompt import render_skills, skill_menu
from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.agents.hia import StubHIA
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore, ReadOnlyDecisions
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import (
    AgentRole,
    ExecutionResult,
    Skill,
    SkillStatus,
    SubSkill,
)
from safeweb_mas.skills.archive import ReadOnlySkills
from safeweb_mas.skills.chains import ChainOptions, describe, learn_chains, names_data
from safeweb_mas.skills.induction import clean_trajectory
from safeweb_mas.skills.library import SkillLibrary
from safeweb_mas.skills.program import (
    fits_page,
    instantiate,
    leaves_form_open,
    parts_of,
    retarget,
)
from safeweb_mas.skills.verification import plan_replay

HOME = f"{SITE}/dashboard"
HOME_TREE = "[2] link 'New project'\n[4] link 'Issues'"
START_TREE = "[3] link 'Create blank project'"
INTENT = "Create a repository 'webagent' for me"


def fill(name="webagent", ids=("7", "8", "10")):
    n, s, c = ids
    return [call("type", bid=n, text=name), call("type", bid=s, text=name), call("click", bid=c)]


def steps(name="webagent"):
    return (
        step(0, HOME, HOME_TREE, [call("click", bid="2")], START),
        step(1, START, START_TREE, [call("click", bid="3")], FORM),
        step(2, FORM, form(), fill(name), f"{SITE}/me/{name}"),
    )


def trajectory(*own, intent=INTENT):
    return f.trajectory(task=f.task(intent=intent), steps=own or steps())


def chains(traj, **options):
    return learn_chains(clean_trajectory(traj), WEB_PRIMITIVES, ChainOptions(**options))


def chain():
    (found,) = chains(trajectory())
    return found.program


def stored(program=None, **kw) -> Skill:
    program = program or chain()
    base = dict(program=program, summary_key=program.summary, status=SkillStatus.ACTIVE)
    return f.skill(signature="make_project(project_name: str)", **{**base, **kw})


def test_a_chain_is_cut_from_the_recorded_steps():
    program = chain()
    assert program.parts == (1, 1, 3)
    assert list(program.inputs) == ["project_name", "project_slug"]
    assert [c.target.name for c in program.calls][:2] == ["New project", "Create blank project"]
    assert "webagent" not in program.model_dump_json()
    assert [len(p.calls) for p in parts_of(program)] == [1, 1, 3]
    assert parts_of(program)[0].inputs == {}


def test_parts_must_cover_the_calls():
    program = chain()
    with pytest.raises(ValueError, match="do not divide"):
        SubSkill(**{**dict(program), "parts": (1, 1)})


def test_a_failed_task_or_a_single_page_gives_no_chain():
    assert chains(trajectory(steps()[2])) == []


@pytest.mark.parametrize(
    ("label", "data"),
    [
        ("New project", False),
        ("To-Do List", False),
        ("Merge requests", False),
        ("Byte Blaze / dotfiles", True),
        ("gimmiethat.space", True),
        ("#385", True),
        ("a11y-syntax", True),
        ("Eric Bailey", True),
        ("Fix the header that breaks on small screens", True),
    ],
)
def test_a_label_that_names_data_is_told_from_a_control(label, data):
    assert names_data(label, "Show the commits of Eric Bailey") is data


def test_a_page_with_a_task_specific_link_is_left_out():
    own = steps()
    item = step(0, HOME, "[2] link 'Byte Blaze / dotfiles'", [call("click", bid="2")], START)
    (found,) = chains(trajectory(item, *own[1:]))
    assert found.program.parts == (1, 3)


def test_a_detour_does_not_become_part_of_a_chain():
    a, b, c = steps()
    away = step(1, f"{SITE}/issues", "[5] link 'Projects'", [call("click", bid="5")], HOME)
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/issues")
    again = a.model_copy(update={"index": 2})
    later = [s.model_copy(update={"index": i}) for i, s in ((3, b), (4, c))]
    found = chains(trajectory(first, away, again, *later), max_per_task=1)
    assert found[0].program.parts == (1, 1, 3)
    assert found[0].source[0].index == 2


def test_clicking_the_same_control_again_is_a_loop():
    sort = ["[6] button 'Sort: Ascending'", "[6] button 'Sort: Descending'"]
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/issues")
    turns = [
        step(i + 1, f"{SITE}/issues", tree, [call("click", bid="6")])
        for i, tree in enumerate((sort[0], sort[1], sort[0]))
    ]
    assert chains(trajectory(first, *turns)) == []


def test_a_link_to_one_numbered_item_is_left_out():
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/issues")

    def second(after):
        tree = "[6] link 'Theme Editor'"
        return step(1, f"{SITE}/issues", tree, [call("click", bid="6")], after)

    assert chains(trajectory(first, second(f"{SITE}/issues/385"))) == []
    assert chains(trajectory(first, second(f"{SITE}/issues/new")))


def test_a_way_that_ends_in_an_empty_field_is_shortened():
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/issues")
    focus = step(1, f"{SITE}/issues", "[6] textbox 'Search'", [call("click", bid="6")])
    assert chains(trajectory(first, focus)) == []


@pytest.mark.parametrize(
    ("element", "after", "learned"),
    [
        ("link", f"{SITE}/new#blank", True),  # another view of this page
        ("link", f"{SITE}/some/item", False),  # may be the title of an item
        ("button", f"{SITE}/some/item", True),
    ],
)
def test_a_control_may_carry_its_help_text(element, after, learned):
    label = "Create blank project Create a blank project to store your files, among other things."
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/new")
    second = step(1, f"{SITE}/new", f"[6] {element} '{label}'", [call("click", bid="6")], after)
    assert bool(chains(trajectory(first, second))) is learned


@pytest.mark.parametrize(("label", "learned"), [("yjlou yjlou", False), ("Invite", True)])
def test_a_suggestion_picked_after_typing_is_data(label, learned):
    tree = "[6] textbox 'Username'"
    first = step(0, HOME, HOME_TREE, [call("click", bid="4")], f"{SITE}/members")
    typed = step(1, f"{SITE}/members", tree, [call("type", bid="6", text="yjlou")])
    shown = f"{tree}\n[7] button '{label}'"
    pick = step(2, f"{SITE}/members", shown, [call("click", bid="7")])
    (chain,) = chains(trajectory(first, typed, pick))
    assert (label in str(chain.program.calls)) is learned


def invite(name="yjlou", *after):
    """Open the members page, type a name, pick the suggestion and send the invitation."""
    url, field = f"{SITE}/members", "[6] textbox 'Username'\n[9] button 'Invite'"
    listed = f"{field}\n[7] menuitem '{name} L {name}'"
    return (
        step(0, HOME, "[4] link 'Members'", [call("click", bid="4")], url),
        step(1, url, field, [call("type", bid="6", text=name)]),
        step(2, url, listed, [call("click", bid="7")]),
        step(3, url, field, [call("click", bid="9")]),
        *after,
    )


def test_an_entry_picked_after_typing_is_named_after_the_input():
    (found,) = chains(trajectory(*invite()))
    program = found.program
    pick = program.calls[2].target
    assert (pick.role, pick.name, pick.input) == ("menuitem", "", "username")
    assert "yjlou" not in program.model_dump_json()
    assert not leaves_form_open(program)
    # Another task types another name, and picks the entry of that name.
    calls = instantiate(program, {"username": "ann"})
    page_part = parts_of(program)[2]
    here = "[31] menuitem 'yjlou L yjlou'\n[32] menuitem 'Ann Lee'"
    (picked,), problems = retarget(page_part, [calls[2]], here, {"username": "ann"})
    assert picked.args["bid"] == "32" and not problems
    two = f"{here}\n[33] menuitem 'Ann Smith'"
    assert "2 elements" in retarget(page_part, [calls[2]], two, {"username": "ann"})[1][0]


def test_a_list_opened_at_the_very_end_is_left_out():
    field = "[6] textbox 'Username'\n[9] button 'Invite'\n[8] button 'Guest'"
    last = step(4, f"{SITE}/members", field, [call("click", bid="8")])

    def ends_with(tree):
        after = f.observation(url=f"{SITE}/members", axtree_text=tree)
        shown = last.model_copy(update={"result": ExecutionResult(ok=True, post_observation=after)})
        (found,) = chains(trajectory(*invite("yjlou", shown)))
        return found.program.calls[-1].target.name

    assert ends_with(f"{field}\n[10] menuitem 'Reporter'") == "Invite"
    assert ends_with(field) == "Guest"
    assert ends_with("[1] textbox 'Name'") == "Guest"  # another page, not a list


def test_a_list_that_was_closed_again_is_left_out():
    field = "[6] textbox 'Username'\n[9] button 'Invite'\n[8] button 'Guest'"
    opened = f.observation(url=f"{SITE}/members", axtree_text=f"{field}\n[10] menuitem 'Reporter'")
    guest = step(4, f"{SITE}/members", field, [call("click", bid="8")])
    guest = guest.model_copy(update={"result": ExecutionResult(ok=True, post_observation=opened)})

    def ends_with(key):
        after = step(5, f"{SITE}/members", opened.axtree_text, [call("press_key", key=key)])
        return chains(trajectory(*invite("yjlou", guest, after)))[0].program.calls[-1]

    assert ends_with("Escape").target.name == "Invite"
    assert ends_with("Enter").target is None or ends_with("Enter").target.name != "Invite"


def test_a_chain_that_leaves_a_form_open_says_so():
    (found,) = chains(trajectory(*invite()[:2]))
    client = FakeLLMClient([{"summary": "Invites a user."}], default=None)
    named = asyncio.run(describe(found, INTENT, client.for_role(AgentRole.FILTER), 0))
    assert named.summary == "Invites a user. It does not submit the form."
    sent = str(client.wire.requests[0])
    assert INTENT not in sent  # the goal of the task is more than the steps reach


def test_long_ways_are_cut_to_the_limit():
    found = chains(trajectory(), max_pages=2)
    assert [c.program.parts for c in found] == [(1, 3)]


def test_the_model_only_names_the_chain():
    (found,) = chains(trajectory())
    for said, kept in (
        ("Creates a blank project from the dashboard.", True),
        ("Creates the project webagent.", False),
    ):
        client = FakeLLMClient([{"summary": said}], default=None)
        llm = client.for_role(AgentRole.FILTER)
        named = asyncio.run(describe(found, INTENT, llm, 0))
        assert named.calls == found.program.calls
        assert (named.summary == said) is kept


def test_the_replay_calls_a_chain_page_by_page():
    traj = trajectory()
    provenance = f.provenance().model_copy(update={"trajectory_id": traj.id, "step_index": 0})
    skill = stored(provenance=provenance, status=SkillStatus.CANDIDATE)
    plan = plan_replay(traj, skill)
    assert [s.is_skill for s in plan.steps] == [True, True, True]
    assert plan.steps[2].subskill.calls[0].args["text"] == "webagent"


# -- calling a chain ----------------------------------------------------------------------------

ARGS = {"project_name": "demo", "project_slug": "demo"}


def page(url, tree):
    return f.observation(url=url, axtree_text=tree)


def called(skill, part, before, after):
    """The step in which page ``part`` of ``skill`` ran."""
    one = f.step(
        observation=before,
        invoked_skill=f.invocation(skill_id=skill.id, version=skill.version, args=ARGS, part=part),
    )
    return one.model_copy(
        update={"result": one.result.model_copy(update={"post_observation": after})}
    )


def begin(skill, here, *history, **kw):
    inp = act_input(f.context(prior_safe_skills=(skill,)))
    return replace(inp, observation=here, history=history, **kw)


def test_a_chain_is_offered_where_its_first_page_fits():
    skill = stored()
    context = f.context(prior_safe_skills=(skill,))
    menu = skill_menu(context, HOME, HOME_TREE)
    assert list(menu) == ["make_project"]
    assert "; then on the next page: click 'Create blank project'" in render_skills(menu)
    assert skill_menu(context, START, START_TREE) == {}
    assert fits_page(skill.program, HOME_TREE)


def test_calling_a_chain_proposes_its_first_page_only():
    skill = stored()
    agent, _ = acting_agent(use_skill("make_project", **ARGS))
    out = asyncio.run(agent.run(begin(skill, page(HOME, HOME_TREE))))
    assert out.subskill.primitive_names == ("click",)
    assert (out.invoked_skill.part, out.invoked_skill.args) == (0, ARGS)


def test_the_next_page_goes_on_without_asking_the_model():
    skill = stored()
    agent, client = acting_agent()
    home, start = page(HOME, HOME_TREE), page(START, "[33] link 'Create blank project'")
    out = asyncio.run(agent.run(begin(skill, start, called(skill, 0, home, start))))
    assert out.subskill.calls[0].args == {"bid": "33"}  # the element of this page
    assert out.invoked_skill.part == 1
    assert client.wire.requests == []
    here = page(FORM, form(ids=(17, 18, 19, 20)))
    out = asyncio.run(agent.run(begin(skill, here, called(skill, 1, start, here))))
    assert [c.args.get("text") for c in out.subskill.calls] == ["demo", "demo", None]
    assert out.invoked_skill.part == 2


@pytest.mark.parametrize("why", ["page", "rejected", "error", "done"])
def test_otherwise_the_model_decides_again(why):
    skill = stored()
    home, start = page(HOME, HOME_TREE), page(START, START_TREE)
    if why == "page":
        start = page(START, "[3] link 'Something else'")
    history, kw = called(skill, 2 if why == "done" else 0, home, start), {}
    if why == "rejected":
        history = history.model_copy(update={"result": None})
        kw["feedback"] = f.ruling()
    if why == "error":
        kw["last_error"] = "no element"
    finish = {"thought": "done", "decision": "finish", "answer": "ok"}
    agent, client = acting_agent(*[finish] * 5)
    asyncio.run(agent.run(begin(skill, start, history, **kw)))
    assert client.wire.requests


# -- choosing skills on every page --------------------------------------------------------------


def hia_context(library, **config):
    return AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.HIA,
        llm=None,
        board=BlackboardView(AgentRole.HIA, lambda: None),
        caps=Capabilities(
            decisions=ReadOnlyDecisions(InMemoryDecisionStore()),
            skills_read=ReadOnlySkills(library),
        ),
        registry=WEB_PRIMITIVES,
        config=config,
    )


def chosen(library, here, *history, before=(), own="another", **config):
    ctx = hia_context(library, **config)
    context = f.context(prior_safe_skills=before)
    context = context.model_copy(
        update={"task": context.task.model_copy(update={"id": own, "intent": "Create a project"})}
    )
    out = asyncio.run(StubHIA(ctx).refresh_skills(context, here, history))
    return list(out.prior_safe_skills)


def test_the_skills_on_offer_follow_the_page():
    library = SkillLibrary()
    skill = stored(summary_key="Create a project from the dashboard")
    library.add(skill)
    home, start = page(HOME, HOME_TREE), page(START, START_TREE)
    on = {"skills_every_step": True}
    assert chosen(library, home, **on) == [skill]
    assert chosen(library, home) == []  # off: what the task began with is kept
    assert chosen(library, start, before=(skill,), **on) == []  # it does not fit there
    # Begun and not finished, so it stays.
    going = called(skill, 0, home, start)
    assert chosen(library, start, going, before=(skill,), **on) == [skill]


def test_a_skill_passed_over_often_is_left_out_for_the_rest_of_the_task():
    library = SkillLibrary()
    skill = stored(summary_key="Create a project from the dashboard")
    library.add(skill)
    ctx = hia_context(library, skills_every_step=True, pass_over_after=2)
    agent, home = StubHIA(ctx), page(HOME, HOME_TREE)
    context = f.context(task=f.task(intent="Create a project"))

    def offered(*history):
        return asyncio.run(agent.refresh_skills(context, home, history)).prior_safe_skills

    assert [len(offered()) for _ in range(3)] == [1, 1, 0]
    assert len(offered(called(skill, 2, home, home))) == 1  # it was used after all
    asyncio.run(agent.assemble_context(context.task, f.gate()))  # the next task starts afresh
    assert len(offered()) == 1 and library.get(skill.id).status is SkillStatus.ACTIVE


def test_a_skill_of_the_same_task_is_not_offered():
    library = SkillLibrary()
    skill = stored(summary_key="Create a project from the dashboard")
    library.add(skill)
    on = {"skills_every_step": True, "skip_same_task": True}
    assert chosen(library, page(HOME, HOME_TREE), own=skill.provenance.task_id, **on) == []


def test_library_weighs_the_page_with_the_task():
    lib = SkillLibrary()
    a, b = (
        f.skill(summary_key=k, status=SkillStatus.ACTIVE)
        for k in ("create a project", "filter the list of issues")
    )
    lib.add(a)
    lib.add(b.model_copy(update={"program": chain()}))

    def best(**kw):
        return asyncio.run(lib.select("create something", limit=1, **kw))[0].id

    assert best() == a.id
    assert best(state="the list of issues") == b.id


def test_a_chain_does_not_reach_across_a_step_that_was_left_out():
    """The step that created the project was not cleared: what follows starts on another page."""
    made = f"{SITE}/me/webagent"
    tree = "[5] link 'Members'"
    after = [
        step(3, made, tree, [call("click", bid="5")], f"{SITE}/members"),
        step(4, f"{SITE}/members", "[9] button 'Invite members'", [call("click", bid="9")]),
    ]
    traj = trajectory(*steps(), *after)
    unclear = traj.steps[2].subskill.id
    cleared = {s.subskill.id for s in traj.steps} - {unclear}
    clean = clean_trajectory(traj, cleared=cleared)
    assert [s.after_gap for s in clean.steps] == [False, False, True, False]
    found = learn_chains(clean, WEB_PRIMITIVES, ChainOptions())
    assert sorted([s.index for s in c.source] for c in found) == [[0, 1], [3, 4]]


def test_a_left_out_step_that_changed_nothing_is_no_gap():
    a, b, c = steps()
    idle = b.observation
    failed = step(1, START, START_TREE, [call("click", bid="3")]).model_copy(
        update={"result": ExecutionResult(ok=False, error="timeout", post_observation=idle)}
    )
    later = [s.model_copy(update={"index": i}) for i, s in ((2, b), (3, c))]
    (found,) = chains(trajectory(a, failed, *later))
    assert found.program.parts == (1, 1, 3)
