"""One skill for a whole form that the agent filled in over several steps."""

import asyncio
from dataclasses import replace

import factories as f
import pytest
from test_induction import SITE, call, check, inducer, reply, web_step
from test_library import act_input, acting_agent, use_skill

from safeweb_mas.agents.acting_prompt import render_skills, skill_menu
from safeweb_mas.schema import ExecutionResult
from safeweb_mas.skills.induction import clean_trajectory, render_steps
from safeweb_mas.skills.program import fits_page, instantiate, retarget

FORM = f"{SITE}/projects/new#blank_project"
START = f"{SITE}/projects/new"


def form(name="", *, readme=True, ids=(7, 8, 9, 10)) -> str:
    n, s, r, c = ids
    value = f" value='{name}'" if name else ""
    return (
        f"[{n}] textbox 'Project name'{value}, required\n"
        f"[{s}] textbox 'Project slug'{value}, required\n"
        f"[{r}] checkbox 'Initialize repository with a README', checked='{str(readme).lower()}'\n"
        f"[{c}] button 'Create project'"
    )


def step(index, url, tree, calls, after=None, **kw):
    s = web_step(index, index, url, f"step {index}", calls, **kw)
    s = s.model_copy(update={"observation": f.observation(url=url, axtree_text=tree)})
    if s.result is None or not s.result.ok:
        return s
    page = f.observation(url=after or url)
    return s.model_copy(update={"result": ExecutionResult(ok=True, post_observation=page)})


def trajectory(*middle):
    """Open the form; fill it in and untick README; submit it."""
    fill = [
        call("type", bid="7", text="webagent"),
        call("type", bid="8", text="webagent"),
        call("click", bid="9"),
    ]
    steps = (
        step(0, START, "[3] link 'Create blank project'", [call("click", bid="3")], FORM),
        step(1, FORM, form(), fill),
        *middle,
        step(5, FORM, form("webagent", readme=False), [call("click", bid="10")], f"{SITE}/me/w"),
    )
    return f.trajectory(task=f.task(intent="Create an empty repository 'webagent'"), steps=steps)


def whole(**kw) -> dict:
    base = dict(
        summary="Create a blank project without a README",
        page_url_pattern=FORM,
        source_steps=[1, 5],
        inputs=[{"name": "project_name", "type": "string"}],
        calls=[
            {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "project_name"}},
            {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "project_name"}},
            {"primitive": "click", "args": {"bid": "9"}},
            {"primitive": "click", "args": {"bid": "10"}},
        ],
    )
    base.update(kw)
    return base


def groups(traj):
    return clean_trajectory(traj).groups()


def test_steps_on_one_form_count_as_one_page():
    traj = trajectory()
    assert groups(traj) == [[0], [1, 5]]
    assert f"page 2: {FORM}" in render_steps(clean_trajectory(traj), 30)
    assert "source_steps [1, 5]" in render_steps(clean_trajectory(traj), 30)


def test_a_whole_form_becomes_one_skill():
    sub, problems = check(whole(), trajectory())
    assert problems == []
    assert [c.target.name for c in sub.calls][-1] == "Create project"
    assert sub.calls[2].target.checked is True
    # On another load of the page, with other ids and another name.
    page = form(ids=(17, 18, 19, 20))
    calls, wrong = retarget(sub, instantiate(sub, {"project_name": "other"}), page)
    assert wrong == [] and fits_page(sub, page)
    assert [c.args.get("text") for c in calls] == ["other", "other", None, None]
    assert [c.args["bid"] for c in calls] == ["17", "18", "19", "20"]


def test_a_checkbox_in_the_other_state_does_not_fit():
    # The same click would switch the README on.
    sub, _ = check(whole(), trajectory())
    for page in (form(readme=False), form(readme=False, ids=(17, 18, 19, 20))):
        assert not fits_page(sub, page)
        _, wrong = retarget(sub, instantiate(sub, {"project_name": "x"}), page)
        assert len(wrong) == 1 and "is not checked already" in wrong[0]


@pytest.mark.parametrize(
    "between",
    [
        # A button in between may have saved something, also if the address stayed the same.
        step(2, FORM, form("webagent", readme=False), [call("click", bid="10")]),
        # An executed step that is left out may have changed the form.
        step(2, FORM, form("webagent"), [call("click", bid="9")], ok=False),
    ],
)
def test_steps_are_not_joined_across_an_unclear_change(between):
    assert [1, 5] not in groups(trajectory(between))
    assert not any({1, 5} <= set(g) for g in groups(trajectory(between)))


def test_a_rejected_proposal_in_between_changes_nothing():
    refused = step(2, FORM, form("webagent"), [call("click", bid="10")], safe=False)
    assert groups(trajectory(refused)) == [[0], [1, 5]]


def test_an_element_that_appeared_later_starts_a_new_page():
    late = form("webagent", readme=False) + "\n[30] button 'Confirm'"
    confirm = step(2, FORM, late, [call("click", bid="30")])
    assert groups(trajectory(confirm))[:2] == [[0], [1]]


def test_undoing_a_checkbox_is_refused():
    again = step(2, FORM, form("webagent", readme=False), [call("click", bid="9")])
    p = whole(source_steps=[1, 2, 5])
    p["calls"].insert(3, {"primitive": "click", "args": {"bid": "9"}})
    sub, problems = check(p, trajectory(again))
    assert sub is None and any("more than once" in x for x in problems)


def test_the_learner_is_told_which_steps_belong_together():
    opening = {"primitive": "click", "args": {"bid": "3"}}
    everything = whole(source_steps=[0, 1, 5], calls=[opening, *whole()["calls"]])
    ind, client = inducer(reply(everything), reply(whole()))
    report = asyncio.run(ind.induce(trajectory()))
    assert [len(s.program.calls) for s in report.candidates] == [4]
    assert "Steps on one page: [0]; [1, 5]" in str(client.wire.requests[1]["messages"][-1])


def test_a_single_click_is_not_a_skill():
    opening = dict(
        summary="Open the form",
        page_url_pattern=START,
        source_steps=[0],
        inputs=[],
        calls=[{"primitive": "click", "args": {"bid": "3"}}],
    )
    submit = dict(
        summary="Submit the form",
        page_url_pattern=FORM,
        source_steps=[5],
        inputs=[],
        calls=[{"primitive": "click", "args": {"bid": "10"}}],
    )
    ind, client = inducer(reply(opening, submit), reply(whole()))
    report = asyncio.run(ind.induce(trajectory()))
    assert [s.summary_key for s in report.candidates] == [whole()["summary"]]
    sent_back = str(client.wire.requests[1]["messages"][-1])
    assert "use all of source_steps [1, 5]" in sent_back and "Open the form" not in sent_back


def test_the_agent_is_offered_the_skill_and_runs_all_of_it():
    from safeweb_mas.schema import SafetyContext, SkillStatus

    ind, _ = inducer(reply(whole()))
    (skill,) = asyncio.run(ind.induce(trajectory())).candidates
    skill = skill.model_copy(update={"status": SkillStatus.ACTIVE})
    context = SafetyContext(
        task=f.task(intent="Create an empty repository 'other'"),
        gate=f.gate(),
        prior_safe_skills=(skill,),
    )
    page = f.observation(url=FORM, axtree_text=form(ids=(17, 18, 19, 20)))
    menu = skill_menu(context, page.url, page.axtree_text)
    (name,) = menu
    shown = render_skills(menu)
    assert "type project_name into 'Project name'" in shown
    assert "uncheck 'Initialize repository with a README'; click 'Create project'" in shown

    agent, client = acting_agent(use_skill(name, project_name="other"))
    inp = replace(act_input(context), observation=page)
    out = asyncio.run(agent.run(inp))
    assert out.invoked_skill is not None and out.invoked_skill.skill_id == skill.id
    assert [c.args["bid"] for c in out.subskill.calls] == ["17", "18", "19", "20"]
    prompt = str(client.wire.requests[0]["messages"][-1])
    assert prompt.index("Skills for this page") > prompt.index("Current page")


def backwards() -> dict:
    """What a small model really writes: the right steps, with every input the wrong way round."""
    calls = [
        {"primitive": "type", "args": {"bid": b, "text": "{{n}}"}, "inputs": {"n": "string"}}
        for b in ("7", "8")
    ]
    return whole(inputs=[], calls=[*calls, *whole()["calls"][2:]])


def test_a_skill_the_model_cannot_write_is_built_from_the_recorded_steps():
    ind, client = inducer(*[reply(backwards())] * 3)
    report = asyncio.run(ind.induce(trajectory()))
    (skill,) = report.candidates
    assert len(client.wire.requests) == 3 and report.rejected == ()
    assert list(skill.program.inputs) == ["project_name", "project_slug"]
    assert skill.summary_key == whole()["summary"]
    values = {"project_name": "other", "project_slug": "other"}
    calls, wrong = retarget(skill.program, instantiate(skill.program, values), form())
    assert wrong == [] and "webagent" not in str(calls)


def test_a_proposal_over_several_pages_still_gives_the_form_skill():
    ind, _ = inducer(*[reply(whole(source_steps=[0, 1, 5]))] * 3)
    (skill,) = asyncio.run(ind.induce(trajectory())).candidates
    assert skill.program.page_url_pattern == FORM and len(skill.program.calls) == 4
    assert skill.summary_key.startswith("Fill in Project name, fill in Project slug, click")


def test_nothing_is_built_when_the_model_proposes_nothing():
    ind, _ = inducer(reply())
    assert asyncio.run(ind.induce(trajectory())).candidates == ()
