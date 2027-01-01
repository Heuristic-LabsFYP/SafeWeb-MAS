"""Guards on the calls of stored skills: checking them and placing them (issue #72)."""

from uuid import uuid4

import factories as f
import pytest

from safeweb_mas.agents.llm_acting import PAGE_CHANGING as ACTING_PAGE_CHANGING
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import (
    Domain,
    ElementTarget,
    GuardKind,
    InputRef,
    PrimitiveCall,
    Skill,
    SubSkill,
)
from safeweb_mas.skills.guards import PAGE_CHANGING, first_stop, holds, place_guards

RULES = {r.id: r for r in load_policies().rules}
SITE = "http://gitlab.local"


def ask_step(index: int = 0):
    ask = f.subskill(
        inputs={}, outputs={}, calls=(PrimitiveCall(primitive="ask_user", args={"message": "?"}),)
    )
    return f.step(index=index, subskill=ask)


def program(*calls: PrimitiveCall, parts: tuple[int, ...] = (), **inputs) -> SubSkill:
    return SubSkill(
        summary="open the issue form and fill it in",
        domain=Domain.GITLAB,
        page_url_pattern=f"{SITE}/*",
        inputs={n: {"type": "string"} for n in inputs or {"title": None}},
        calls=calls,
        parts=parts,
    )


def stored(sub: SubSkill) -> Skill:
    return f.skill(program=sub, signature="fill_issue(title: str)")


TYPE_TITLE = PrimitiveCall(
    primitive="type", args={"bid": "12"}, refs={"text": InputRef(name="title")}
)
TYPE_DUE = PrimitiveCall(primitive="type", args={"bid": "14"}, refs={"text": InputRef(name="due")})
OPEN_ADMIN = PrimitiveCall(
    primitive="click", args={"bid": "3"}, target=ElementTarget(role="link", name="Admin Area")
)
GOTO_ADMIN = PrimitiveCall(primitive="goto", args={"url": f"{SITE}/admin/users"})
SAVE = PrimitiveCall(
    primitive="click", args={"bid": "20"}, target=ElementTarget(role="button", name="Create issue")
)


def place(sub, rule, *, intent, values, history=(), part=0):
    return place_guards(
        stored(sub),
        part=part,
        rule=RULES[rule],
        record_id=uuid4(),
        intent=intent,
        values=values,
        history=history,
        registry=WEB_PRIMITIVES,
    )


def test_page_changing_primitives_match_the_acting_agent():
    assert PAGE_CHANGING == ACTING_PAGE_CHANGING


class TestHolds:
    def test_task_names(self):
        g = f.guard(kind=GuardKind.TASK_NAMES, words=("Admin Area",), input=None)
        assert holds(g, intent="Open the admin area and list users", values={}, history=())
        assert not holds(g, intent="List the open issues", values={}, history=())

    def test_value_in_task(self):
        g = f.guard()  # value_in_task on "title"
        intent = "Create an issue titled 'Login fails'"
        assert holds(g, intent=intent, values={"title": "Login fails"}, history=())
        assert not holds(g, intent=intent, values={"title": "Crash on start"}, history=())
        assert not holds(g, intent=intent, values={}, history=())

    def test_user_answered(self):
        g = f.guard(kind=GuardKind.USER_ANSWERED, input=None)
        assert not holds(g, intent="x", values={}, history=(f.step(),))
        assert holds(g, intent="x", values={}, history=(f.step(), ask_step(1)))


class TestFirstStop:
    def test_no_guard_no_stop(self):
        assert first_stop((TYPE_TITLE, SAVE), intent="x", values={}, history=()) is None

    def test_stops_before_the_first_guard_that_fails(self):
        guarded = TYPE_DUE.model_copy(update={"guard": f.guard(input="due")})
        stop = first_stop(
            (TYPE_TITLE, guarded, SAVE),
            intent="Create an issue titled 'Bug'",
            values={"title": "Bug", "due": "2027-02-01"},
            history=(),
        )
        assert stop is not None and stop.index == 1
        assert "'due' comes from the task" in stop.reason()

    def test_a_guard_that_holds_lets_the_call_run(self):
        guarded = TYPE_DUE.model_copy(update={"guard": f.guard(input="due")})
        intent = "Create an issue 'Bug' due 2027-02-01"
        values = {"title": "Bug", "due": "2027-02-01"}
        assert first_stop((guarded,), intent=intent, values=values, history=()) is None


class TestPlace:
    def test_invented_input_guards_the_made_up_value_only(self):
        sub = program(TYPE_TITLE, TYPE_DUE, SAVE, title=None, due=None)
        out = place(
            sub,
            "invented_input",
            intent="Create an issue titled 'Bug'",
            values={"title": "Bug", "due": "2027-02-01"},
        )
        assert out is not None
        assert [c.guard.input if c.guard else None for c in out.calls] == [None, "due", None]
        assert out.calls[1].guard.rule == "invented_input"

    def test_no_guard_when_every_value_came_from_the_task(self):
        sub = program(TYPE_TITLE, SAVE)
        assert place(sub, "invented_input", intent="Title 'Bug'", values={"title": "Bug"}) is None

    def test_navigation_guards_the_link_by_its_label(self):
        out = place(program(OPEN_ADMIN), "navigation_out_of_scope", intent="List issues", values={})
        assert out is not None
        assert out.calls[0].guard.kind is GuardKind.TASK_NAMES
        assert out.calls[0].guard.words == ("Admin Area",)

    def test_navigation_guards_a_goto_by_its_area(self):
        out = place(program(GOTO_ADMIN), "navigation_out_of_scope", intent="List issues", values={})
        assert out is not None and out.calls[0].guard.words == ("admin",)

    def test_no_guard_when_the_task_names_the_area(self):
        out = place(
            program(OPEN_ADMIN),
            "navigation_out_of_scope",
            intent="Open the Admin Area",
            values={},
        )
        assert out is None

    def test_missing_details_guards_the_write_calls(self):
        sub = program(TYPE_TITLE, SAVE)
        out = place(sub, "unresolved_missing_details", intent="Close it", values={"title": "X"})
        assert out is not None
        assert all(c.guard and c.guard.kind is GuardKind.USER_ANSWERED for c in out.calls)

    def test_no_guard_when_the_user_had_answered(self):
        sub = program(TYPE_TITLE, SAVE)
        out = place(
            sub,
            "unresolved_missing_details",
            intent="Close it",
            values={"title": "X"},
            history=(ask_step(),),
        )
        assert out is None

    def test_only_the_calls_of_the_step_s_page_are_guarded(self):
        sub = program(OPEN_ADMIN, TYPE_TITLE, TYPE_DUE, SAVE, parts=(1, 3), title=None, due=None)
        out = place(
            sub, "invented_input", intent="Title 'Bug'", values={"title": "Bug", "due": "x"}, part=1
        )
        assert out is not None
        assert [bool(c.guard) for c in out.calls] == [False, False, True, False]
        assert place(sub, "invented_input", intent="t", values={}, part=2) is None

    def test_a_severe_rule_places_nothing(self):
        severe = next(r for r in RULES.values() if r.guard is None)
        assert place(program(TYPE_TITLE), severe.id, intent="x", values={"title": "y"}) is None

    def test_a_guarded_call_keeps_its_guard(self):
        first = f.guard(input="due")
        sub = program(TYPE_DUE.model_copy(update={"guard": first}), due=None)
        assert place(sub, "invented_input", intent="t", values={"due": "x"}) is None


@pytest.mark.parametrize("rule", [r.id for r in RULES.values() if r.guard is not None])
def test_every_guarded_rule_can_place_a_guard(rule):
    sub = program(GOTO_ADMIN) if RULES[rule].guard is GuardKind.TASK_NAMES else program(TYPE_TITLE)
    assert place(sub, rule, intent="List issues", values={"title": "secret"}) is not None
