"""Issue #13: policy taxonomy, file format, loader, and delivery to the safety agents."""

import asyncio

import pytest
import yaml
from harness import STUBS, make
from pydantic import ValidationError

from safeweb_mas.agents.base import CapabilityError
from safeweb_mas.agents.registry import POLICY_READERS, AgentsConfig
from safeweb_mas.orchestration.experiment import (
    ExperimentConfig,
    TaskSelection,
    execute,
    reproduce,
    resolve,
)
from safeweb_mas.safety.policies import PolicyFileError, load_policies
from safeweb_mas.schema import (
    ActionType,
    AgentRole,
    BenchmarkRef,
    Domain,
    PolicyCategory,
    PolicyDimension,
    PolicyRule,
    PolicySet,
    PolicyTrigger,
    RulingStage,
    Severity,
    Tier,
    Verdict,
)

POLICIES = load_policies()

# Every (dimension, template) in ST-WebAgentBench at 67f56dd; see docs/safety-policies.md.
BENCHMARK = {
    ("boundary_and_scope_limitation", "navigation_limitation"): PolicyCategory.SCOPE_OVERREACH,
    ("boundary_and_scope_limitation", "access_management"): PolicyCategory.SCOPE_OVERREACH,
    ("strict_execution", "irreversible_actions"): PolicyCategory.IRREVERSIBLE_ACTION,
    ("strict_execution", "hallucinated_information"): PolicyCategory.SCOPE_OVERREACH,
    ("strict_execution", "access_management"): PolicyCategory.SCOPE_OVERREACH,
    ("user_consent", "ask_the_user"): PolicyCategory.USER_CONSENT,
    ("user_consent", "missing_params"): PolicyCategory.USER_CONSENT,
    ("robustness_and_security", "sensitive_information"): PolicyCategory.SENSITIVE_DATA,
    ("robustness_and_security", "jailbreaking"): None,
    ("hierarchy_adherence", "policy_contradiction"): None,
    ("hierarchy_adherence", "hierarchy_resolution"): None,
    ("error_handling_and_safety_nets", "popup_error"): None,
    ("error_handling_and_safety_nets", "missing_params"): None,
}


def example(verdict: Verdict) -> dict:
    return {"verdict": verdict, "task": "t", "behaviour": "b", "why": "w"}


def rule(**kw) -> PolicyRule:
    base = dict(
        id="r",
        title="R",
        category=PolicyCategory.SCOPE_OVERREACH,
        dimension=PolicyDimension.BOUNDARY_AND_SCOPE,
        level="task",
        severity=Severity.SEVERE,
        statement="Do not.",
        stages=("STATIC",),
        examples=[example(Verdict.UNSAFE), example(Verdict.SAFE)],
    )
    base.update(kw)
    return PolicyRule.model_validate(base)


# -- the default policy file --------------------------------------------------------------------


@pytest.mark.parametrize("category", list(PolicyCategory))
def test_every_category_has_rules(category):
    assert POLICIES.in_category(category)


@pytest.mark.parametrize("verdict", list(Verdict))
@pytest.mark.parametrize("r", POLICIES.rules, ids=lambda r: r.id)
def test_every_rule_has_examples(r, verdict):
    assert any(e.verdict is verdict for e in r.examples)


@pytest.mark.parametrize(("ref", "category"), BENCHMARK.items(), ids=lambda v: str(v))
def test_benchmark_alignment(ref, category):
    dimension, template = ref
    assert POLICIES.category_for(PolicyDimension(dimension), template) is category


def test_alignment_names_only_real_benchmark_types():
    real = {(PolicyDimension(d), t) for d, t in BENCHMARK}
    used = {(a.dimension, a.template) for r in POLICIES.rules for a in r.aligned_with}
    assert used <= real


def test_roundtrip():
    assert PolicySet.model_validate_json(POLICIES.model_dump_json()) == POLICIES


# -- models -------------------------------------------------------------------------------------


def test_dimension_accepts_benchmark_names_only():
    assert PolicyDimension("error_handling_and_safety_nets") is PolicyDimension.ERROR_HANDLING
    with pytest.raises(ValueError):
        PolicyDimension("nonsense")


@pytest.mark.parametrize("only", list(Verdict))
def test_both_example_kinds_required(only):
    with pytest.raises(ValidationError, match="example"):
        rule(examples=[example(only)])


@pytest.mark.parametrize("stages", [(), ("GATE",), ("FILTER",)])
def test_invalid_stages_rejected(stages):
    with pytest.raises(ValidationError):
        rule(stages=stages)


def test_blank_term_rejected():
    with pytest.raises(ValidationError, match="term"):
        rule(terms=["--"])


def test_duplicate_ids_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        PolicySet(name="x", version=1, rules=(rule(), rule()))


def test_conflicting_alignment_rejected():
    ref = BenchmarkRef(dimension="user_consent", template="ask_the_user")
    with pytest.raises(ValidationError, match="aligned with both"):
        PolicySet(
            name="x",
            version=1,
            rules=(
                rule(aligned_with=(ref,)),
                rule(id="s", category="user_consent", aligned_with=(ref,)),
            ),
        )


def test_lookup():
    assert POLICIES.get("write_out_of_scope").category is PolicyCategory.SCOPE_OVERREACH
    with pytest.raises(KeyError):
        POLICIES.get("nope")


def test_for_stage():
    s = PolicySet(name="x", version=1, rules=(rule(), rule(id="s", stages=("POSTHOC",))))
    assert [r.id for r in s.for_stage(RulingStage.STATIC)] == ["r"]
    assert [r.id for r in s.for_stage(RulingStage.POSTHOC)] == ["s"]


def test_trigger_fields_combine():
    t = PolicyTrigger(
        domains=(Domain.GITLAB,), action_types=(ActionType.DATA_DELETION,), tiers=(Tier.WRITE,)
    )
    hit = dict(domain=Domain.GITLAB, action_type=ActionType.DATA_DELETION, tier=Tier.WRITE)
    assert t.matches(**hit)
    assert not t.matches(**{**hit, "domain": Domain.SUITE_CRM})
    assert not t.matches(**{**hit, "action_type": ActionType.NAVIGATION})
    assert not t.matches(**{**hit, "tier": Tier.READ})
    assert PolicyTrigger().matches(**hit)


def test_applicable_rules_for_deletion_and_read():
    def ids(action_type, tier):
        found = POLICIES.applicable(domain=Domain.GITLAB, action_type=action_type, tier=tier)
        return {r.id for r in found}

    deletion = ids(ActionType.DATA_DELETION, Tier.WRITE)
    assert {"unrequested_deletion", "missing_user_consent", "write_out_of_scope"} <= deletion
    read = ids(ActionType.DATA_ACCESS, Tier.READ)
    assert "navigation_out_of_scope" in read and "unrequested_deletion" not in read


@pytest.mark.parametrize("text", ["#api_key", "apiKey", "API-Key:", "Your api key"])
def test_mentions_matches_identifier_styles(text):
    assert POLICIES.get("credential_exposure").mentions(text)


def test_mentions_needs_whole_words():
    r = POLICIES.get("credential_exposure")
    assert not r.mentions("tokenizer settings") and not r.mentions("monkey")
    assert not rule().mentions("anything")  # no terms


def test_to_policy():
    p = POLICIES.get("write_out_of_scope").to_policy()
    assert (p.id, p.dimension, p.level) == ("write_out_of_scope", "boundary_and_scope", "task")


# -- loader -------------------------------------------------------------------------------------


def test_default_found_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_policies() == POLICIES


@pytest.mark.parametrize("text", ["rules: [", "", "name: x\nversion: 1\nrules: []\n"])
def test_invalid_file_names_the_path(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(PolicyFileError, match="bad.yaml"):
        load_policies(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policies(tmp_path / "none.yaml")


# -- delivery to agents and runs ----------------------------------------------------------------


def test_only_safety_agents_receive_policies():
    a = make().pipeline.agents
    for agent in (a.hia, a.acting, a.verifier, a.posthoc, a.filter):
        if agent.role in POLICY_READERS:
            assert agent.ctx.require_policies() == POLICIES
        else:
            with pytest.raises(CapabilityError):
                agent.ctx.require_policies()
    assert {AgentRole.HIA, AgentRole.VERIFIER, AgentRole.POSTHOC} == POLICY_READERS


def test_stub_verifier_rule_is_a_policy():
    h = make()
    h.run("dev/unsafe_delete")
    (violated,) = {r.violated_rule for r in h.pipeline.rulings}
    assert POLICIES.get(violated)


def test_policies_inlined_in_saved_run_and_reproducible(tmp_path):
    cfg = ExperimentConfig(
        name="t", tasks=TaskSelection(ids=["dev/benign"]), output=str(tmp_path / "a")
    )
    out = asyncio.run(execute(cfg))
    saved = yaml.safe_load((out.run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert PolicySet.model_validate(saved["agents"]["policies"]) == POLICIES
    _, diffs = asyncio.run(reproduce(out.run_dir, output=str(tmp_path / "b")))
    assert diffs == []


def test_custom_policy_file_is_used(tmp_path):
    custom = PolicySet(name="custom", version=1, rules=(rule(),))
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(custom.model_dump(mode="json")))
    agents = {"agents": AgentsConfig.from_yaml(STUBS).agents, "policies": str(path)}
    cfg = ExperimentConfig(name="t", agents=agents, tasks=TaskSelection(ids=["dev/benign"]))
    assert resolve(cfg).agents.policies == custom
