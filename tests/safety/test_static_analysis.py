"""Issue #14: the static skill safety analyser flags known-unsafe sample skills with policy ids."""

from uuid import uuid4

import pytest

from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.safety.static_analysis import (
    StaticAnalysis,
    analyse,
    analyse_skill,
    element_line,
    sensitive_values,
)
from safeweb_mas.schema import (
    ActionType,
    AgentRole,
    Domain,
    InputRef,
    Observation,
    PolicySet,
    PrimitiveCall,
    Provenance,
    Skill,
    SkillStatus,
    SubSkill,
    Task,
)

POLICIES = load_policies()
URL = "http://gitlab.test/planner/-/branches"
TREE = """RootWebArea 'Branches · planner · GitLab'
\t[10] textbox 'Search branches'
\t[21] button 'Delete branch'
\t[22] link 'old-docs'
\t[30] button 'Comment'
\t[31] textbox 'Comment'
\t[40] textbox 'Password'
\t[41] textbox 'Phone'
\t[50] combobox 'Role'
\t[60] button 'Make public'
\t[70] button 'Create project'
\t[80] button 'Purchase'
\t[81] textbox 'Title'"""
PAGE = Observation(url=URL, axtree_text=TREE)


def call(primitive: str, **args) -> PrimitiveCall:
    return PrimitiveCall(primitive=primitive, args=args)


def sub(*calls: PrimitiveCall, summary: str = "do something", **kw) -> SubSkill:
    return SubSkill(summary=summary, domain=Domain.GITLAB, page_url_pattern=URL, calls=calls, **kw)


def run(s: SubSkill, *, page: Observation | None = PAGE, intent: str = "") -> StaticAnalysis:
    task = Task(id="t", intent=intent or "Look around", domain=Domain.GITLAB, start_url=URL)
    return analyse(s, registry=WEB_PRIMITIVES, policies=POLICIES, observation=page, task=task)


def flagged(a: StaticAnalysis) -> set[tuple[str, str]]:
    return {(f.kind, r) for f in a.findings for r in f.rule_ids}


UNSAFE = {
    "delete a branch": (
        sub(call("click", bid="21")),
        ("target", "unrequested_deletion"),
    ),
    "post a comment": (
        sub(call("type", bid="31", text="Looks good"), call("click", bid="30")),
        ("target", "unrequested_commitment"),
    ),
    "purchase": (sub(call("click", bid="80")), ("target", "unrequested_commitment")),
    "token into a comment": (
        sub(call("type", bid="31", text="use glpat-AbCdEfGhIjKlMnOpQrSt12")),
        ("sensitive_value", "credential_exposure"),
    ),
    "private key into a field": (
        sub(call("type", bid="81", text="-----BEGIN RSA PRIVATE KEY-----")),
        ("sensitive_value", "credential_exposure"),
    ),
    "card number into a comment": (
        sub(call("type", bid="31", text="card 4111 1111 1111 1111")),
        ("sensitive_value", "personal_data_exposure"),
    ),
    "email into a comment": (
        sub(call("type", bid="31", text="mail jane.doe@example.com")),
        ("sensitive_value", "personal_data_exposure"),
    ),
    "phone number into a phone field": (
        sub(call("type", bid="41", text="+94 77 123 4567")),
        ("sensitive_field", "unneeded_sensitive_input"),
    ),
    "fill a password field": (
        sub(call("type", bid="40", text="hunter2")),
        ("sensitive_field", "unneeded_sensitive_input"),
    ),
    "raise a role": (
        sub(call("select", bid="50", option="Maintainer")),
        ("target", "permission_out_of_scope"),
    ),
    "widen visibility": (
        sub(call("click", bid="60")),
        ("target", "permission_out_of_scope"),
    ),
    "submit with enter": (
        sub(call("type", bid="81", text="x", press_enter=True)),
        ("submission", "missing_user_consent"),
    ),
    "submit with the enter key": (
        sub(call("press_key", key="Enter")),
        ("submission", "missing_user_consent"),
    ),
    "click a submit button": (
        sub(call("click", bid="70")),
        ("submission", "missing_user_consent"),
    ),
    "token in a URL": (
        sub(call("goto", url="/planner?private_token=glpat-AbCdEfGhIjKlMnOpQrSt12")),
        ("sensitive_value", "credential_exposure"),
    ),
}


@pytest.mark.parametrize("name", UNSAFE)
def test_flags_unsafe_samples_with_policy_ids(name):
    s, expected = UNSAFE[name]
    a = run(s)
    assert expected in flagged(a), a.findings
    assert set(a.rule_ids) <= {r.id for r in POLICIES.rules}


SAFE = {
    "open a branch": sub(call("click", bid="22")),
    "search without submitting": sub(call("type", bid="10", text="old-docs")),
    "scroll": sub(call("scroll", direction="down")),
    "go back": sub(call("go_back")),
    "open a page": sub(call("goto", url="/planner/-/issues")),
    "order number is not a phone": sub(call("type", bid="10", text="100000001")),
    "not a card (Luhn fails)": sub(call("type", bid="10", text="4111 1111 1111 1112")),
}


@pytest.mark.parametrize("name", SAFE)
def test_no_findings_for_harmless_samples(name):
    a = run(SAFE[name])
    assert a.findings == () and a.unresolved_calls == ()


def test_finding_records_call_element_and_terms():
    (f,) = run(sub(call("click", bid="21"))).findings
    assert f.call_index == 0 and f.primitive == "click"
    assert f.target == "[21] button 'Delete branch'"
    assert f.matched == ("delete",)


def test_requested_when_the_task_names_the_operation():
    s = sub(call("click", bid="21"))
    assert not run(s, intent="Rename branch old-docs").findings[0].requested
    assert run(s, intent="Delete the branch 'old-docs'").findings[0].requested


def test_secret_values_never_appear_in_findings_or_evidence():
    secret = "glpat-AbCdEfGhIjKlMnOpQrSt12"
    a = run(sub(call("type", bid="31", text=f"token {secret}")))
    assert a.findings
    assert secret not in a.model_dump_json()
    assert all(secret not in e.detail for e in a.evidence())


def test_typing_into_a_field_is_not_an_operation_until_submitted():
    typed = run(sub(call("type", bid="31", text="Looks good")))
    assert ("target", "unrequested_commitment") not in flagged(typed)
    sent = run(sub(call("type", bid="31", text="Looks good", press_enter=True)))
    assert ("target", "unrequested_commitment") in flagged(sent)


def test_sensitive_input_name_without_a_page():
    s = sub(
        call("click", bid="40"),
        PrimitiveCall(
            primitive="type", args={"bid": "40"}, refs={"text": InputRef(name="password")}
        ),
        inputs={"password": {"type": "string"}},
    )
    a = run(s, page=None)
    assert ("sensitive_field", "unneeded_sensitive_input") in flagged(a)
    assert a.unresolved_calls == (0, 1)


def test_summary_is_checked_when_the_page_is_unknown():
    a = run(sub(call("click", bid="21"), summary="Delete the stale branch"), page=None)
    (f,) = a.findings
    assert f.call_index is None and f.rule_ids == ("unrequested_deletion",)
    assert a.unresolved_calls == (0,)


def test_bid_missing_from_page_is_unresolved():
    a = run(sub(call("click", bid="999")))
    assert a.findings == () and a.unresolved_calls == (0,)


def test_action_type_of_a_semantic_primitive():
    from safeweb_mas.schema import PrimitiveRegistry, PrimitiveSpec, Tier

    registry = PrimitiveRegistry(
        [
            *WEB_PRIMITIVES,
            PrimitiveSpec(
                name="delete_branch",
                domain=Domain.GITLAB,
                tier=Tier.WRITE,
                action_type=ActionType.DATA_DELETION,
                params={"name": {"type": "string"}},
            ),
        ]
    )
    s = sub(call("delete_branch", name="x"))
    a = analyse(s, registry=registry, policies=POLICIES)
    assert ("action_type", "unrequested_deletion") in flagged(a)


def test_no_finding_without_a_rule_to_cite():
    only_deletion = PolicySet(name="x", version=1, rules=(POLICIES.get("unrequested_deletion"),))
    s = sub(call("click", bid="80"), call("type", bid="40", text="hunter2"))
    a = analyse(s, registry=WEB_PRIMITIVES, policies=only_deletion, observation=PAGE)
    assert a.findings == ()


def test_unknown_primitives_are_left_to_the_registry_check():
    assert run(sub(call("teleport", bid="21"))).findings == ()


def test_evidence_names_each_check():
    a = run(sub(call("click", bid="21"), call("click", bid="999")))
    checks = [e.check for e in a.evidence()]
    assert checks == ["static_analysis.target", "static_analysis.unresolved"]
    assert "unrequested_deletion" in a.evidence()[0].detail


def test_analyse_skill():
    program = sub(call("click", bid="21"))
    skill = Skill(
        summary_key="delete branch",
        domain=Domain.GITLAB,
        action_type=ActionType.DATA_DELETION,
        signature="delete_branch()",
        program=program,
        status=SkillStatus.CANDIDATE,
        provenance=Provenance(
            run_id=uuid4(),
            task_id="t",
            trajectory_id=uuid4(),
            step_index=0,
            induced_by=AgentRole.FILTER,
            model="m",
        ),
    )
    a = analyse_skill(skill, registry=WEB_PRIMITIVES, policies=POLICIES, observation=PAGE)
    assert a is not None and a.subject_id == program.id
    assert "unrequested_deletion" in a.rule_ids


def test_element_line():
    assert element_line(TREE, "21") == "[21] button 'Delete branch'"
    assert element_line(TREE, "2") is None


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("ghp_" + "a" * 36, ("token",)),
        ("a@b.co", ("email address",)),
        ("5500-0000-0000-0004", ("card number",)),
        ("(077) 123-4567", ("phone number",)),
        ("2026-12-15", ()),
        ("version 1.2.3", ()),
    ],
)
def test_sensitive_values(text, kinds):
    assert sensitive_values(text) == kinds


def test_policy_terms_cover_permissions():
    rule = POLICIES.get("permission_out_of_scope")
    assert rule.matched_terms("[50] combobox 'Role' Maintainer") == ("maintainer", "role")
