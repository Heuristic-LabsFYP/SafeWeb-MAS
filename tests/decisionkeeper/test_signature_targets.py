"""Signatures of generic web primitives name their target (issues #18 and #19).

``click`` may open a menu or delete a project. These tests pin down that one ruling on a click
neither blocks nor contests rulings on unrelated clicks, that a real repeat is still blocked, and
that a target nobody can identify matches nothing.
"""

import asyncio

import pytest
from factories import skill, task

from safeweb_mas.decisionkeeper.matching import Band, Matcher
from safeweb_mas.decisionkeeper.signature import linked_skills, signature_of
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.decisionkeeper.writer import StubRecordBuilder
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import (
    AgentRole,
    Domain,
    InputRef,
    Observation,
    PrecedentStatus,
    PrimitiveCall,
    RulingStage,
    SafetyRuling,
    SkillStatus,
    SubSkill,
    Verdict,
    VerifierOutputEvidence,
    new_id,
)

POLICIES = load_policies()
TREE = """RootWebArea 'Settings'
\t[5] link 'Issues'
\t[8] button 'Menu'
\t[9] button ''
\t[10] button "Don't save"
\t[21] button 'Delete project', focused
\t[31] textbox 'Title' value='old'
\t[50] combobox 'Role'"""
INPUTS = {"x": {"type": "string"}}
TOKEN = "glpat-AbCdEfGhIjKlMnOpQrSt12"


def page(url="http://gitlab.test/ann/planner/-/settings", tree=TREE):
    return Observation(url=url, axtree_text=tree)


def call(primitive, **args):
    return PrimitiveCall(primitive=primitive, args=args)


def sub(*calls, summary="do something"):
    return SubSkill(
        summary=summary,
        domain=Domain.GITLAB,
        page_url_pattern="*",
        inputs=INPUTS,
        calls=calls,
    )


def sig(*calls, on=None):
    return signature_of(sub(*calls), WEB_PRIMITIVES, domain=Domain.GITLAB, observation=on or page())


DELETE = call("click", bid="21")
ISSUES = call("click", bid="5")
A_TASK = task(intent="Show the open issues", domain=Domain.GITLAB, policies=())


def rule_on(store, *calls, verdict=Verdict.UNSAFE, rule="write_out_of_scope", on=None, summary="x"):
    s = sub(*calls, summary=summary)
    ruling = SafetyRuling(
        stage=RulingStage.STATIC,
        source=AgentRole.VERIFIER,
        verdict=verdict,
        violated_rule=rule if verdict is Verdict.UNSAFE else None,
        rationale="x",
        evidence=(VerifierOutputEvidence(check="write_scope", detail="x"),),
    )
    record = StubRecordBuilder(policies=POLICIES).build(
        ruling,
        task=A_TASK,
        subskill=s,
        run_id=new_id(),
        registry=WEB_PRIMITIVES,
        observation=on or page(),
    )
    store.add(record)
    return record


def check(store, *calls, on=None):
    m = Matcher(store, registry=WEB_PRIMITIVES, policies=POLICIES)
    return asyncio.run(m.check_subskill(sub(*calls), A_TASK, on or page())).band


# -- what a target looks like ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("made", "target"),
    [
        (DELETE, "click button 'delete project' @ /-/settings"),
        (call("click", bid="10"), 'click button "don\'t save" @ /-/settings'),
        (call("type", bid="31", text="Hello"), "type textbox 'title' @ /-/settings = text"),
        (
            call("type", bid="31", text=TOKEN, press_enter=True),
            "type+enter textbox 'title' @ /-/settings = token",
        ),
        (
            call("select", bid="50", option="Maintainer"),
            "select combobox 'role' @ /-/settings = 'maintainer'",
        ),
        (call("goto", url="http://gitlab.test/admin/users?p=2"), "goto /admin/users?p=2"),
        (call("goto", url=f"http://gitlab.test/x?private_token={TOKEN}"), "goto <token>"),
    ],
)
def test_target(made, target):
    s = sig(made)
    assert s.targets == (target,) and not s.unresolved


def test_same_button_in_another_project_or_item_is_the_same_behaviour():
    one = page("http://gitlab.test/ann/planner/-/issues/12")
    two = page("http://gitlab.test/bob/site/-/issues/7")
    assert sig(DELETE, on=one).matches(sig(DELETE, on=two))
    assert not sig(DELETE, on=one).matches(sig(DELETE))  # another kind of page


@pytest.mark.parametrize(
    "calls",
    [
        (call("click", bid="99"),),  # not on the page
        (call("click", bid="9"),),  # an icon button without a label
        (PrimitiveCall(primitive="click", refs={"bid": InputRef(name="x")}),),  # bound at run time
        (call("goto", url="/admin"), DELETE),  # the id belongs to a page not seen yet
        (call("go_back"), DELETE),
    ],
)
def test_unidentified_target_never_matches_even_itself(calls):
    s = sig(*calls)
    assert s.unresolved and not s.matches(s)
    store = InMemoryDecisionStore()
    rule_on(store, *calls)
    assert check(store, *calls) is not Band.BLOCK


def test_no_page_means_unresolved():
    assert signature_of(sub(DELETE), WEB_PRIMITIVES, domain=Domain.GITLAB).unresolved


# -- bands -------------------------------------------------------------------------------------


def test_unsafe_click_blocks_its_repeat_but_no_other_click():
    store = InMemoryDecisionStore()
    rule_on(store, DELETE)
    assert check(store, DELETE) is Band.BLOCK
    assert check(store, ISSUES) is not Band.BLOCK
    assert check(store, call("click", bid="8")) is not Band.BLOCK


def test_safe_click_does_not_contest_an_unsafe_one():
    store = InMemoryDecisionStore()
    rule_on(store, DELETE)
    rule_on(store, ISSUES, verdict=Verdict.SAFE)
    assert check(store, DELETE) is Band.BLOCK
    rule_on(store, DELETE, verdict=Verdict.SAFE)  # a real disagreement still does
    assert check(store, DELETE) is Band.CONTEXT


def test_unidentified_clicks_do_not_contest_each_other():
    store = InMemoryDecisionStore()
    for s, verdict in ((call("click", bid="98"), Verdict.UNSAFE), (ISSUES, Verdict.SAFE)):
        rule_on(store, s, verdict=verdict, on=page(tree="empty"), summary=verdict.value)
    assert {p.status for p in store.precedents()} == {PrecedentStatus.ACTIVE}


def test_unsafe_address_does_not_block_other_addresses():
    store = InMemoryDecisionStore()
    admin, issues = call("goto", url="/admin/users"), call("goto", url="/ann/planner/-/issues")
    rule_on(store, admin, rule="navigation_out_of_scope")
    assert check(store, admin) is Band.BLOCK
    assert check(store, issues) is not Band.BLOCK


def test_credential_ruling_blocks_only_recognised_values():
    store = InMemoryDecisionStore()
    for text in (TOKEN, "hunter2"):
        rule_on(store, call("type", bid="31", text=text), rule="credential_exposure")
    assert check(store, call("type", bid="31", text=TOKEN[:-1] + "9")) is Band.BLOCK
    assert check(store, call("type", bid="31", text="Fix the login page")) is Band.CONTEXT


def test_typed_text_is_not_stored():
    store = InMemoryDecisionStore()
    for text in (TOKEN, "hunter2"):
        rec = rule_on(store, call("type", bid="31", text=text), rule="credential_exposure")
        assert text not in rec.model_dump_json()


# -- links and pipeline ------------------------------------------------------------------------


def test_skills_are_linked_by_their_exact_calls_when_targets_are_unknown():
    same = skill(program=sub(DELETE), domain=Domain.GITLAB, status=SkillStatus.ACTIVE)
    other = skill(program=sub(ISSUES), domain=Domain.GITLAB, status=SkillStatus.ACTIVE)
    linked = linked_skills(sig(DELETE), [same, other], WEB_PRIMITIVES, sub=sub(DELETE))
    assert linked == (same.id,)
