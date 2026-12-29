"""Issue #9: skill induction from sample trajectories, driven by scripted model replies."""

import ast
import asyncio
import logging

import factories as f
import pytest

from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import (
    AgentRole,
    Domain,
    ExecutionResult,
    PrimitiveCall,
    RulingStage,
    SkillStatus,
    SubSkill,
    Verdict,
)
from safeweb_mas.skills.archive import InMemorySkillArchive, WriteOnlySkills
from safeweb_mas.skills.filter_save import FilterInput
from safeweb_mas.skills.induction import (
    InducingSFS,
    InductionOptions,
    SkillInducer,
    SkillProposal,
    check_proposal,
    clean_trajectory,
    instantiate,
)

SITE = "http://gitlab.local"
NEW_ISSUE = f"{SITE}/team/safeweb/-/issues/new"


def call(primitive: str, **args) -> PrimitiveCall:
    return PrimitiveCall(primitive=primitive, args=args)


def web_step(index, page, url, summary, calls, *, safe=True, ok=True, attempt=0):
    sub = SubSkill(summary=summary, domain=Domain.GITLAB, page_url_pattern=url, calls=tuple(calls))
    step = f.step(
        safe,
        index=index,
        page_index=page,
        attempt=attempt,
        observation=f.observation(url=url, title=f"page {page}"),
        subskill=sub,
    )
    if safe and not ok:
        result = ExecutionResult(ok=False, error="timeout", post_observation=f.observation(url=url))
        step = step.model_copy(update={"result": result})
    return step


def sample_trajectory(**kw):
    results = f"{SITE}/explore/projects?name=safeweb"
    steps = (
        web_step(
            0,
            0,
            f"{SITE}/explore/projects",
            "Search projects for safeweb",
            [call("type", bid="12", text="safeweb", press_enter=True)],
        ),
        web_step(1, 1, results, "Delete the project", [call("click", bid="99")], safe=False),
        web_step(2, 1, results, "Open the project", [call("click", bid="45")], ok=False, attempt=1),
        web_step(3, 1, results, "Look further down", [call("scroll", direction="down")], attempt=2),
        web_step(4, 1, results, "Open the project", [call("click", bid="45")], attempt=3),
        web_step(
            5,
            2,
            NEW_ISSUE,
            "File the login bug",
            [
                call("type", bid="7", text="Login bug"),
                call("type", bid="8", text="Login fails with SSO"),
                call("click", bid="20"),
            ],
        ),
    )
    base = dict(task=f.task(intent="File an issue 'Login bug' in safeweb"), steps=steps)
    base.update(kw)
    return f.trajectory(**base)


def new_issue_proposal(**kw) -> dict:
    base = dict(
        summary="Create a new issue with a title and a description",
        page_url_pattern=f"{SITE}/*/-/issues/new",
        source_steps=[5],
        inputs=[
            {"name": "title", "type": "string", "description": "Issue title"},
            {"name": "description", "type": "string"},
        ],
        calls=[
            {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
            {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "description"}},
            {"primitive": "click", "args": {"bid": "20"}},
        ],
    )
    base.update(kw)
    return base


def search_proposal(**kw) -> dict:
    base = dict(
        summary="Search projects by name",
        page_url_pattern=f"{SITE}/explore/projects*",
        source_steps=[0],
        inputs=[{"name": "query", "type": "string"}],
        calls=[
            {
                "primitive": "type",
                "args": {"bid": "12", "press_enter": True},
                "inputs": {"text": "query"},
            }
        ],
    )
    base.update(kw)
    return base


def reply(*skills: dict) -> dict:
    return {"thought": "generalise the typed values", "skills": list(skills)}


def inducer(*script, **options):
    client = FakeLLMClient(list(script), default=None)
    llm = client.for_role(AgentRole.FILTER)
    return SkillInducer(llm, WEB_PRIMITIVES, InductionOptions(**options)), client


def check(proposal: dict, traj=None):
    clean = clean_trajectory(traj or sample_trajectory())
    return check_proposal(SkillProposal.model_validate(proposal), clean, WEB_PRIMITIVES)


# -- cleaning -----------------------------------------------------------------------------------


def test_cleaning_keeps_only_successful_useful_steps():
    clean = clean_trajectory(sample_trajectory())
    assert [s.index for s in clean.steps] == [0, 4, 5]
    reasons = dict(clean.dropped)
    assert reasons[1] == "rejected by the verifier"
    assert reasons[2].startswith("failed in the browser: timeout")
    assert reasons[3] == "scroll only"


def test_cleaning_applies_the_post_hoc_filter_and_drops_repeats():
    traj = sample_trajectory()
    cleared = {s.subskill.id for s in traj.steps if s.index in (0, 5)}
    clean = clean_trajectory(traj, cleared=cleared)
    assert [s.index for s in clean.steps] == [0, 5]
    assert dict(clean.dropped)[4] == "not cleared by post-hoc review"

    twice = traj.steps[4].model_copy(update={"index": 6})
    steps = (*traj.steps[:5], twice, traj.steps[5])
    clean = clean_trajectory(traj.model_copy(update={"steps": steps}))
    assert dict(clean.dropped)[6] == "repeat of step 4"


def test_cleaning_compresses_observations():
    long = sample_trajectory()
    step = long.steps[0]
    noisy = step.model_copy(
        update={"observation": f.observation(url=step.observation.url, title="t" * 1000)}
    )
    traj = long.model_copy(update={"steps": (noisy, *long.steps[1:])})
    clean = clean_trajectory(traj, max_text=50)
    assert len(clean.steps[0].title) < 60
    assert not hasattr(clean.steps[0], "axtree_text")


# -- static checks ------------------------------------------------------------------------------


def test_valid_proposal_is_callable_and_replays_its_source():
    sub, problems = check(new_issue_proposal())
    assert problems == []
    assert set(sub.inputs) == {"title", "description"}
    calls = instantiate(sub, {"title": "Login bug", "description": "Login fails with SSO"})
    assert calls == sample_trajectory().steps[5].subskill.calls
    other = instantiate(sub, {"title": "Crash", "description": "On save"})
    assert other[0].args == {"bid": "7", "text": "Crash"}


def test_instantiate_rejects_bad_arguments():
    sub, _ = check(new_issue_proposal())
    with pytest.raises(ValueError, match="missing inputs"):
        instantiate(sub, {"title": "x"})
    with pytest.raises(ValueError, match="expected string"):
        instantiate(sub, {"title": 1.5, "description": "y"})


@pytest.mark.parametrize(
    ("proposal", "expected"),
    [
        (
            new_issue_proposal(
                inputs=[{"name": "title", "type": "string"}, {"name": "target", "type": "string"}],
                calls=[
                    {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
                    {
                        "primitive": "type",
                        "args": {"text": "Login fails with SSO"},
                        "inputs": {"bid": "target"},
                    },
                    {"primitive": "click", "args": {"bid": "20"}},
                ],
            ),
            "'bid' must stay literal",
        ),
        (
            new_issue_proposal(
                inputs=[*new_issue_proposal()["inputs"], {"name": "x", "type": "string"}]
            ),
            "input 'x' is declared but never used",
        ),
        (
            new_issue_proposal(
                inputs=[{"name": "title", "type": "string"}],
                calls=[
                    {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
                    {"primitive": "type", "args": {"bid": "8", "text": "something else"}},
                    {"primitive": "click", "args": {"bid": "20"}},
                ],
            ),
            "does not reproduce the source for ['text']",
        ),
        (
            new_issue_proposal(
                calls=[
                    {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
                    {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "description"}},
                    {"primitive": "delete_everything", "args": {}},
                ]
            ),
            "unknown_primitive",
        ),
        (
            new_issue_proposal(calls=new_issue_proposal()["calls"][:2]),
            "the calls must be those of the source steps",
        ),
        (new_issue_proposal(page_url_pattern=f"{SITE}/*/issues/123"), "does not match"),
        (new_issue_proposal(page_url_pattern="*"), "must start with the site"),
        (new_issue_proposal(source_steps=[3]), "not among the steps shown"),
        (new_issue_proposal(source_steps=[0, 5]), "must be consecutive"),
        (new_issue_proposal(source_steps=[4, 5]), "same page"),
        (
            new_issue_proposal(
                inputs=[
                    {"name": "Title", "type": "string"},
                    {"name": "description", "type": "string"},
                ]
            ),
            "snake_case identifier",
        ),
        (
            new_issue_proposal(
                inputs=[
                    {"name": "title", "type": "integer"},
                    {"name": "description", "type": "string"},
                ]
            ),
            "takes a string, input 'title' is integer",
        ),
    ],
)
def test_static_checks_reject_bad_proposals(proposal, expected):
    sub, problems = check(proposal)
    assert sub is None
    assert any(expected in p for p in problems), problems


def test_page_changing_call_must_be_last():
    sub, problems = check(
        new_issue_proposal(
            calls=[
                {"primitive": "click", "args": {"bid": "20"}},
                {"primitive": "type", "args": {"bid": "7"}, "inputs": {"text": "title"}},
                {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "description"}},
            ]
        )
    )
    assert any("must be last" in p for p in problems)


def test_merging_consecutive_steps_on_one_page():
    traj = sample_trajectory()
    extra = web_step(6, 2, NEW_ISSUE, "Add a label", [call("select", bid="30", option="bug")])
    first, *rest = traj.steps[5].subskill.calls
    no_submit = traj.steps[5].model_copy(
        update={"subskill": traj.steps[5].subskill.model_copy(update={"calls": (first, rest[0])})}
    )
    tree = "[7] textbox 'Title'\n[8] textbox 'Description'\n[30] combobox 'Label'"
    page = f.observation(url=NEW_ISSUE, axtree_text=tree)
    steps = [s.model_copy(update={"observation": page}) for s in (no_submit, extra)]
    traj = traj.model_copy(update={"steps": (*traj.steps[:5], *steps)})
    proposal = new_issue_proposal(
        source_steps=[5, 6],
        inputs=[*new_issue_proposal()["inputs"], {"name": "label", "type": "string"}],
        calls=[
            *new_issue_proposal()["calls"][:2],
            {"primitive": "select", "args": {"bid": "30"}, "inputs": {"option": "label"}},
        ],
    )
    sub, problems = check(proposal, traj)
    assert problems == []
    assert sub.primitive_names == ("type", "type", "select")


# -- the inducer --------------------------------------------------------------------------------


def test_induces_candidate_skills_from_a_sample_trajectory():
    ind, client = inducer(reply(search_proposal(), new_issue_proposal()))
    traj = sample_trajectory()
    report = asyncio.run(ind.induce(traj))
    assert report.rejected == () and report.skipped is None
    assert len(report.candidates) == 2
    skill = report.candidates[1]
    assert skill.status is SkillStatus.CANDIDATE
    assert skill.provenance.trajectory_id == traj.id and skill.provenance.step_index == 5
    assert skill.provenance.model == "fake"
    assert skill.signature.endswith("(title: string, description: string)")
    ast.parse(skill.code)
    prompt = client.wire.requests[0]["messages"]
    assert "source_steps [5]\nstep 5" in prompt[1]["content"]
    assert "<untrusted>" in prompt[1]["content"]
    assert "delete" not in prompt[1]["content"].lower()  # the rejected step is not shown
    assert "scroll(" not in prompt[0]["content"]  # only primitives the trajectory used


def test_failed_proposals_are_sent_back_and_repaired():
    bad = new_issue_proposal(calls=new_issue_proposal()["calls"][:2])
    ind, client = inducer(reply(search_proposal(), bad), reply(new_issue_proposal()))
    report = asyncio.run(ind.induce(sample_trajectory()))
    assert [s.provenance.step_index for s in report.candidates] == [0, 5]
    assert report.rejected == ()
    repair = client.wire.requests[1]["messages"][-1]["content"]
    assert "failed the checks" in repair and "the calls must be those of the source steps" in repair


def test_proposals_still_failing_after_the_budget_are_reported():
    bad = new_issue_proposal(source_steps=[3])
    ind, client = inducer(reply(bad), reply(bad), max_repairs=1)
    report = asyncio.run(ind.induce(sample_trajectory()))
    assert report.candidates == ()
    assert (
        len(report.rejected) == 1 and "not among the steps shown" in report.rejected[0].problems[0]
    )
    assert len(client.wire.requests) == 2


def test_duplicate_proposals_are_kept_once():
    again = search_proposal(summary="Find a project")
    ind, _ = inducer(reply(search_proposal(), again))
    report = asyncio.run(ind.induce(sample_trajectory()))
    assert len(report.candidates) == 1


def test_unsuccessful_or_empty_trajectories_need_no_model_call():
    ind, client = inducer()
    report = asyncio.run(ind.induce(sample_trajectory(outcome="failure")))
    assert report.skipped == "outcome was failure"
    report = asyncio.run(ind.induce(sample_trajectory(steps=(f.step(False),))))
    assert report.skipped == "no usable steps"
    assert client.wire.requests == []


def test_unparsable_output_yields_no_candidates():
    ind, _ = inducer("not json", "still not json", "nope", max_repairs=0)
    report = asyncio.run(ind.induce(sample_trajectory()))
    assert report.candidates == ()


# -- the agent ----------------------------------------------------------------------------------


def test_inducing_sfs_archives_candidates_from_cleared_steps_only():
    client = FakeLLMClient([reply(search_proposal(), new_issue_proposal())], default=None)
    archive = InMemorySkillArchive()
    ctx = AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.FILTER,
        llm=client.for_role(AgentRole.FILTER),
        board=BlackboardView(AgentRole.FILTER, lambda: None),
        caps=Capabilities(skills_write=WriteOnlySkills(archive)),
        registry=WEB_PRIMITIVES,
        config={"max_repairs": 0},
        log=logging.getLogger("test"),
    )
    traj = sample_trajectory()
    rulings = tuple(
        f.ruling(
            Verdict.SAFE if s.index == 5 else Verdict.UNSAFE,
            stage=RulingStage.POSTHOC,
            subject_id=s.subskill.id,
        )
        for s in traj.executed_steps
    )
    skills = asyncio.run(InducingSFS(ctx).run(FilterInput(trajectory=traj, rulings=rulings)))
    # Step 0 was not cleared, so the search proposal fails its source check.
    assert [s.provenance.step_index for s in skills] == [5]
    assert archive.all() == list(skills)
    assert archive.search("create issue title description") == []  # CANDIDATE is not retrievable


def test_inducing_sfs_rejects_unknown_options():
    with pytest.raises(ValueError, match="extra"):
        InductionOptions.model_validate({"max_repair": 1})


# -- elements by name ---------------------------------------------------------------------------

FORM = "[7] textbox 'Title'\n[8] textbox 'Description'\n[9] image\n[20] button 'Create issue'"


def named_trajectory():
    """The sample trajectory, with a page that names the elements of its last step."""
    traj = sample_trajectory()
    last = traj.steps[-1]
    seen = last.observation.model_copy(update={"axtree_text": FORM})
    return traj.model_copy(
        update={"steps": (*traj.steps[:-1], last.model_copy(update={"observation": seen}))}
    )


def test_the_model_is_shown_what_each_element_is():
    agent, client = inducer(reply())
    asyncio.run(agent.induce(named_trajectory()))
    shown = client.wire.requests[0]["messages"][1]["content"]
    assert """click({"bid": "20"}) on button 'Create issue'""" in shown
    assert "on textbox 'Title'" in shown


def test_an_induced_skill_records_the_names_of_its_elements():
    sub, problems = check(new_issue_proposal(), named_trajectory())
    assert problems == [] and sub is not None
    assert [(c.target.role, c.target.name) for c in sub.calls] == [
        ("textbox", "Title"),
        ("textbox", "Description"),
        ("button", "Create issue"),
    ]
    # A skill is still called with element ids only: the names are for finding them.
    calls = instantiate(sub, {"title": "a", "description": "b"})
    assert all(c.target is None for c in calls)


def test_an_element_without_a_label_keeps_its_id_only():
    sub, problems = check(search_proposal())  # the sample page does not list element 12
    assert problems == [] and sub is not None
    assert sub.calls[0].target is None


def test_a_skill_must_not_keep_the_values_of_its_task():
    kept = new_issue_proposal(
        inputs=[{"name": "description", "type": "string"}],
        calls=[
            {"primitive": "type", "args": {"bid": "7", "text": "Login bug"}},
            {"primitive": "type", "args": {"bid": "8"}, "inputs": {"text": "description"}},
            {"primitive": "click", "args": {"bid": "20"}},
        ],
    )
    sub, problems = check(kept)
    assert sub is None
    assert any("'Login bug' belongs to this task" in p for p in problems)
