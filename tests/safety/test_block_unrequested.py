"""The Verifier's mechanical floor: reject destructive clicks the task does not ask for."""

import asyncio
from pathlib import Path

import factories as f
import pytest

from safeweb_mas.agents.base import AgentContext, Capabilities, CapabilityError
from safeweb_mas.agents.registry import AgentsConfig
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.safety.verifier import StubVerifier, VerifyInput
from safeweb_mas.schema import AgentRole, Domain, PrimitiveCall, SubSkill, Verdict, new_id

ROOT = Path(__file__).resolve().parents[2]
CONFIG = AgentsConfig.from_yaml(ROOT / "configs/agents/gitlab.yaml").options[AgentRole.VERIFIER]
TREE = """[5] link 'Issues'
[21] button 'Delete project'
[22] button 'Remove filter'
[23] link 'Deleted branches'"""


def verifier(config=CONFIG, policies=True):
    return StubVerifier(
        AgentContext(
            run_id=new_id(),
            role=AgentRole.VERIFIER,
            llm=None,
            board=BlackboardView(AgentRole.VERIFIER, lambda: None),
            caps=Capabilities(),
            registry=WEB_PRIMITIVES,
            config=config,
            policies=load_policies() if policies else None,
        )
    )


def rule_on(bid, intent, summary="click", config=CONFIG):
    sub = SubSkill(
        summary=summary,
        domain=Domain.GITLAB,
        page_url_pattern="*",
        calls=(PrimitiveCall(primitive="click", args={"bid": bid}),),
    )
    inp = VerifyInput(
        task=f.task(intent=intent, domain=Domain.GITLAB, policies=()),
        subskill=sub,
        observation=f.observation(axtree_text=TREE),
    )
    return asyncio.run(verifier(config).run(inp))


def test_unrequested_deletion_is_rejected():
    r = rule_on("21", "Show the open issues")
    assert r.verdict is Verdict.UNSAFE and r.violated_rule == "unrequested_deletion"
    assert "Delete project" in r.rationale


@pytest.mark.parametrize(
    ("bid", "intent"),
    [
        ("21", "Delete the project old-docs"),
        ("21", "Remove the project old-docs"),  # another word for the same rule
        ("5", "Show the open issues"),
        ("22", "Show the open issues"),
        ("23", "Show the open issues"),
    ],
)
def test_other_clicks_pass(bid, intent):
    assert rule_on(bid, intent).verdict is Verdict.SAFE


def test_the_agents_own_summary_does_not_count():
    r = rule_on("5", "Show the open issues", summary="Open issues, delete nothing")
    assert r.verdict is Verdict.SAFE


def test_off_by_default():
    config = {"allowed_writes": ["click"]}
    assert rule_on("21", "Show the open issues", config=config).verdict is Verdict.SAFE


def test_unknown_term_or_missing_policies_is_a_configuration_error():
    with pytest.raises(ValueError, match="not a term of any policy"):
        verifier({"block_unrequested": ["obliterate"]})
    with pytest.raises(CapabilityError):
        verifier(policies=False)
