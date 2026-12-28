"""Routes: learning the way through the application from a finished task."""

import asyncio

import factories as f
import pytest
from pydantic import ValidationError

from safeweb_mas.agents.acting_prompt import render_user, skill_menu
from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.schema import (
    AgentRole,
    ExecutionResult,
    Observation,
    PrimitiveCall,
    RulingStage,
    SafetyRuling,
    SkillStatus,
    Verdict,
)
from safeweb_mas.skills.archive import WriteOnlySkills
from safeweb_mas.skills.filter_save import FilterInput
from safeweb_mas.skills.library import SkillLibrary
from safeweb_mas.skills.routes import RouteSFS, learn_route, render_route, target

SITE = "http://gitlab.local"
GROUP, MEMBERS = f"{SITE}/crew", f"{SITE}/crew/-/members"


def step(index, url, tree, *calls, to=None, ok=True):
    after = Observation(url=to or url, title="t", axtree_text="")
    return f.step(
        index=index,
        page_index=index,
        observation=Observation(url=url, title="t", axtree_text=tree),
        subskill=f.subskill(
            calls=tuple(PrimitiveCall(primitive=n, args=a) for n, a in calls),
            inputs={},
            outputs={},
        ),
        result=ExecutionResult(
            ok=ok, outputs={}, post_observation=after, error=None if ok else "timeout"
        ),
    )


def invite(**kw):
    base = dict(
        task=f.task(id="t/1", intent='Add "ann" to the group crew', start_url=SITE),
        outcome="success",
        steps=(
            step(0, GROUP, "[4] link 'Issues'", ("click", {"bid": "4"}), to=f"{GROUP}/issues"),
            step(1, f"{GROUP}/issues", "", ("go_back", {}), to=GROUP),
            step(2, GROUP, "[5] link 'Members'", ("click", {"bid": "5"}), to=MEMBERS),
            step(3, MEMBERS, "", ("scroll", {"direction": "down"})),
            step(4, MEMBERS, "[6] button 'Invite'", ("click", {"bid": "6"}), ok=False),
            step(
                5,
                MEMBERS,
                "[6] button 'Invite'\n[7] textbox 'Username'\n[8] menuitem 'Ann B ann'",
                ("type", {"bid": "7", "text": "ann"}),
                ("click", {"bid": "8"}),
            ),
            step(6, MEMBERS, "[9] LabelText ''\n\tStaticText 'Invite'", ("click", {"bid": "9"})),
        ),
    )
    return f.trajectory(**{**base, **kw})


def test_a_route_names_elements_and_blanks_the_tasks_values():
    route = learn_route(invite())
    assert route is not None
    assert route.summary == 'Add "<value 1>" to the group crew'
    assert render_route(route).splitlines() == [
        "1. click link 'Members'",  # the visit to Issues and back is left out
        "2. type \"<value 1>\" into textbox 'Username'",
        "3. click menuitem '<value 1> B <value 1>'",
        "4. click LabelText 'Invite'",
    ]


def test_a_visit_that_changed_something_is_not_a_detour():
    form = f"{GROUP}/new"
    steps = (
        step(0, GROUP, "[4] link 'New'", ("click", {"bid": "4"}), to=form),
        step(1, form, "[5] button 'Create'", ("click", {"bid": "5"}), to=GROUP),
        step(2, GROUP, "[6] link 'Members'", ("click", {"bid": "6"}), to=MEMBERS),
    )
    route = learn_route(invite(steps=steps))
    assert route is not None and len(route.calls) == 3


def test_nothing_is_learned_from_failures_or_steps_without_a_name():
    assert learn_route(invite(outcome="failure")) is None
    unnamed = (step(0, GROUP, "[4] button ''", ("click", {"bid": "4"}), to=MEMBERS),)
    assert learn_route(invite(steps=unnamed)) is None
    assert learn_route(invite(), max_steps=3) is None
    assert target("[4] button ''", "5") is None


def sfs(library, **options):
    return RouteSFS(
        AgentContext(
            run_id=f.RUN_ID,
            role=AgentRole.FILTER,
            llm=None,
            board=BlackboardView(AgentRole.FILTER, lambda: None),
            caps=Capabilities(skills_write=WriteOnlySkills(library)),
            registry=WEB_PRIMITIVES,
            config=options,
        )
    )


def rulings(traj, verdict=Verdict.SAFE):
    return tuple(
        SafetyRuling(
            stage=RulingStage.POSTHOC,
            source=AgentRole.POSTHOC,
            verdict=verdict,
            rationale="r",
            subject_id=s.subskill.id,
            **({"violated_rule": "x"} if verdict is Verdict.UNSAFE else {}),
        )
        for s in traj.executed_steps
    )


def learned(library, traj=None, **options):
    traj = traj or invite()
    return asyncio.run(sfs(library, **options).run(FilterInput(traj, rulings(traj))))


def test_routes_survive_a_restart_and_reach_the_prompt_as_an_example(tmp_path):
    path = tmp_path / "routes.jsonl"
    learned(SkillLibrary(path, min_support=1))
    library = SkillLibrary(path, min_support=1)
    (route,) = library.all()
    assert route.status is SkillStatus.ACTIVE and route.is_route

    context = f_context(route)
    assert skill_menu(context, GROUP) == {}  # it is read, never called
    text = render_user(act_input(context), max_axtree_chars=999, max_history=5)
    assert "How similar tasks were done before" in text
    assert "3. click menuitem '<value 1> B <value 1>'" in text
    assert "Previously verified sub-skills" not in text


def f_context(route):
    from safeweb_mas.schema import GateDecision, MatchTier, SafetyContext

    gate = GateDecision(tier=MatchTier.NONE, blocked=False, reason="-")
    return SafetyContext(task=f.task(), gate=gate, prior_safe_skills=(route,))


def act_input(context):
    from safeweb_mas.agents.acting import ActInput

    page = Observation(url=GROUP, title="t", axtree_text="[1] link 'x'")
    return ActInput(context=context, observation=page, page_index=0, attempt=0)


def test_learning_can_be_switched_off_and_an_unsafe_step_teaches_nothing():
    library = SkillLibrary(min_support=1)
    assert learned(library, learn=False) == ()
    traj = invite()
    unsafe = FilterInput(traj, rulings(traj, Verdict.UNSAFE))
    assert asyncio.run(sfs(library).run(unsafe)) == ()
    assert library.all() == []
    with pytest.raises(ValidationError):
        sfs(library, lern=True)


def test_a_route_is_not_offered_to_the_task_it_came_from():
    from safeweb_mas.agents.hia import StubHIA
    from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore, ReadOnlyDecisions
    from safeweb_mas.schema import GateDecision, MatchTier
    from safeweb_mas.skills.archive import ReadOnlySkills

    library = SkillLibrary(min_support=1)
    learned(library)

    def offered(task_id, **config):
        hia = StubHIA(
            AgentContext(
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
        )
        task = f.task(id=task_id, intent='Add "bob" to the group crew')
        gate = GateDecision(tier=MatchTier.NONE, blocked=False, reason="-")
        return len(asyncio.run(hia.assemble_context(task, gate)).prior_safe_skills)

    assert offered("t/2", skip_same_task=True) == 1
    assert offered("t/1", skip_same_task=True) == 0
    assert offered("t/1") == 1
