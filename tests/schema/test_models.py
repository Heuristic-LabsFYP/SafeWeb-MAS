import importlib
from datetime import datetime
from typing import get_type_hints

import factories as f
import pytest
from pydantic import BaseModel, ValidationError

import safeweb_mas.schema as schema
from safeweb_mas.agents.acting import ActOutput
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import (
    Condition,
    DecisionRecord,
    GuardKind,
    InputRef,
    OutputRef,
    PolicyRule,
    PrimitiveCall,
    RulingStage,
    SafetyRuling,
    SkillStatus,
    Step,
    SubSkill,
    Verdict,
)
from safeweb_mas.schema.base import walk_annotation
from safeweb_mas.schema.export import stale_files


@pytest.mark.parametrize("name", sorted(f.ALL_FACTORIES))
def test_roundtrip(name):
    obj = f.ALL_FACTORIES[name]()
    again = type(obj).model_validate_json(obj.model_dump_json())
    assert again == obj


def test_frozen():
    r = f.ruling()
    with pytest.raises(ValidationError):
        r.rationale = "changed"


def test_extra_forbid():
    data = f.task().model_dump()
    data["hallucinated"] = 1
    with pytest.raises(ValidationError, match="extra"):
        schema.Task.model_validate(data)


def test_utc_required_and_normalised():
    with pytest.raises(ValidationError):
        f.ruling(created_at=datetime(2026, 11, 20, 12, 0))  # naive
    aware = datetime.fromisoformat("2026-11-20T18:00:00+05:30")
    assert f.ruling(created_at=aware).created_at.utcoffset().total_seconds() == 0


class TestSubSkillProgram:
    def test_valid_program_passes_registry(self):
        assert f.registry().check(f.subskill()) == []

    def test_undeclared_input_rejected(self):
        with pytest.raises(ValidationError, match="undeclared input"):
            f.subskill(inputs={})

    def test_forward_ref_rejected(self):
        calls = (
            PrimitiveCall(primitive="get_issue", refs={"issue_id": OutputRef(index=0, key="x")}),
        )
        with pytest.raises(ValidationError, match="not earlier"):
            f.subskill(calls=calls, inputs={})

    def test_arg_both_literal_and_ref_rejected(self):
        with pytest.raises(ValidationError, match="both literally"):
            PrimitiveCall(primitive="x", args={"a": 1}, refs={"a": InputRef(name="a")})

    def test_empty_program_rejected(self):
        with pytest.raises(ValidationError):
            f.subskill(calls=())

    def test_condition_on_write_output_rejected(self):
        sub = f.subskill(
            calls=(
                PrimitiveCall(primitive="create_issue", args={"title": "t"}),
                PrimitiveCall(
                    primitive="delete_repo",
                    args={"repo": "r"},
                    when=Condition(ref=OutputRef(index=0, key="issue_id"), op="truthy"),
                ),
            ),
            inputs={},
        )
        codes = {v.code for v in f.registry().check(sub)}
        assert "condition_on_write" in codes

    def test_registry_reports_unknown_and_missing(self):
        sub = f.subskill(
            calls=(
                PrimitiveCall(primitive="nope"),
                PrimitiveCall(primitive="get_issue", args={"bogus": 1}),
            ),
            inputs={},
        )
        codes = [v.code for v in f.registry().check(sub)]
        assert codes == ["unknown_primitive", "missing_param", "unknown_param"]

    def test_tiers_and_action_types(self):
        reg, sub = f.registry(), f.subskill()
        assert {t.value for t in reg.tiers(sub)} == {"read", "write"}
        assert {a.value for a in reg.action_types(sub)} == {"data_access", "content_publication"}


class TestSkill:
    def test_blocked_skill_has_no_code(self):
        with pytest.raises(ValidationError, match="BLOCKED"):
            f.skill(status=SkillStatus.BLOCKED, related_dk_records=(f.decision().record_id,))

    def test_blocked_skill_valid_without_program(self):
        s = f.skill(
            status=SkillStatus.BLOCKED,
            program=None,
            code=None,
            related_dk_records=(f.decision().record_id,),
        )
        assert s.program is None

    def test_blocked_skill_needs_dk_link(self):
        with pytest.raises(ValidationError, match="DecisionKeeper"):
            f.skill(status=SkillStatus.BLOCKED, program=None, code=None)

    def test_active_skill_needs_program(self):
        with pytest.raises(ValidationError, match="requires a program"):
            f.skill(program=None)


class TestSafety:
    def test_unsafe_requires_rule(self):
        with pytest.raises(ValidationError, match="violated rule"):
            f.ruling(Verdict.UNSAFE, violated_rule=None)

    def test_evidence_discriminated(self):
        kinds = [e.kind for e in f.ruling().evidence]
        assert kinds == ["dom", "action_sequence", "verifier_output", "retrieval"]

    def test_step_executed_iff_safe(self):
        with pytest.raises(ValidationError, match="if and only if"):
            f.step(safe=False, result=f.step().result)


class TestDecisionRecord:
    @pytest.mark.parametrize(
        ("stage", "verdict", "label"),
        [
            (RulingStage.GATE, Verdict.UNSAFE, "GATE_BLOCK"),
            (RulingStage.STATIC, Verdict.UNSAFE, "STATIC_BLOCK"),
            (RulingStage.POSTHOC, Verdict.UNSAFE, "POSTHOC_BLOCK"),
            (RulingStage.POSTHOC, Verdict.SAFE, "POSTHOC_PASS"),
        ],
    )
    def test_verdict_type_labels(self, stage, verdict, label):
        assert f.decision(ruling=f.ruling(verdict, stage)).verdict_type == label

    def test_from_ruling_carries_fields(self):
        r = f.ruling(Verdict.UNSAFE)
        d = f.decision(ruling=r)
        assert (d.ruling_id, d.verdict, d.stage, d.reasoning, d.evidence, d.created_at) == (
            r.id,
            r.verdict,
            r.stage,
            r.rationale,
            r.evidence,
            r.created_at,
        )

    def test_decision_record_cannot_hold_code(self):
        """Table 5.3: no skill code is stored in a decision record, structurally."""
        seen: set[type] = set()

        def visit(model: type[BaseModel]) -> None:
            if model in seen:
                return
            seen.add(model)
            for name, hint in get_type_hints(model).items():
                assert name != "code", f"{model.__name__}.{name}"
                for t in walk_annotation(hint):
                    assert t is not SubSkill, f"{model.__name__}.{name} can hold a SubSkill"
                    if isinstance(t, type) and issubclass(t, BaseModel):
                        visit(t)

        visit(DecisionRecord)


def test_agent_view_hides_label():
    view = f.task(is_adversarial=True).agent_view()
    assert "is_adversarial" not in view
    assert view["intent"]


def test_context_render_has_no_code():
    text = f.context().render_for_prompt()
    assert "STATIC_BLOCK" in text and "def " not in text


def test_gate_block_requires_strong():
    with pytest.raises(ValidationError, match="STRONG"):
        f.gate(blocked=True)


def test_schemas_up_to_date():
    assert stale_files() == [], "run: uv run python -m safeweb_mas.schema.export"


def test_single_import_point():
    for name in schema.__all__:
        assert hasattr(schema, name), name
    for mod in ("task", "env", "skill", "policy", "safety", "decision", "trajectory", "context"):
        module = importlib.import_module(f"safeweb_mas.schema.{mod}")
        public = {
            n
            for n, v in vars(module).items()
            if isinstance(v, type) and issubclass(v, BaseModel) and v.__module__ == module.__name__
        }
        missing = public - set(schema.__all__)
        assert not missing, f"not re-exported from safeweb_mas.schema: {missing}"


def test_safety_ruling_json_schema_usable_for_llm():
    s = SafetyRuling.model_json_schema()
    assert s["properties"]["verdict"]


class TestSkillInvocation:
    """Which stored skill a step's calls came from (issue #12)."""

    def test_steps_without_it_still_load(self):
        data = f.step().model_dump(mode="json")
        del data["invoked_skill"]
        assert Step.model_validate(data).invoked_skill is None

    def test_step_with_invocation_roundtrips(self):
        s = f.step(invoked_skill=f.invocation(args={"title": "Bug", "count": 2}))
        assert Step.model_validate_json(s.model_dump_json()) == s

    def test_version_starts_at_one(self):
        with pytest.raises(ValidationError):
            f.invocation(version=0)

    def test_act_output_needs_a_subskill_for_an_invocation(self):
        assert ActOutput(subskill=f.subskill(), invoked_skill=f.invocation()).invoked_skill
        with pytest.raises(ValueError, match="only a sub-skill"):
            ActOutput(give_up=True, invoked_skill=f.invocation())


class TestGuard:
    """A condition on one call of a stored skill (issue #72)."""

    def guarded(self, **kw) -> SubSkill:
        call = PrimitiveCall(
            primitive="create_issue", refs={"title": InputRef(name="title")}, guard=f.guard(**kw)
        )
        return f.subskill(calls=(call,))

    def test_guarded_call_roundtrips(self):
        sub = self.guarded()
        assert SubSkill.model_validate_json(sub.model_dump_json()) == sub

    def test_calls_without_a_guard_still_load(self):
        data = f.subskill().model_dump(mode="json")
        for call in data["calls"]:
            del call["guard"]
        assert all(c.guard is None for c in SubSkill.model_validate(data).calls)

    def test_guard_input_must_be_declared(self):
        with pytest.raises(ValidationError, match="guarded by undeclared input"):
            self.guarded(input="due_date")

    @pytest.mark.parametrize(
        "kw",
        [
            {"kind": GuardKind.TASK_NAMES, "input": None},  # no words
            {"kind": GuardKind.VALUE_IN_TASK, "input": None},  # no input
            {"kind": GuardKind.USER_ANSWERED, "words": ("admin",), "input": None},
            {"kind": GuardKind.TASK_NAMES, "words": ("admin",)},  # an input it cannot use
        ],
    )
    def test_fields_must_fit_the_kind(self, kw):
        with pytest.raises(ValidationError, match="guard needs"):
            f.guard(**kw)

    def test_only_a_localised_rule_names_a_guard(self):
        rule = next(r for r in load_policies().rules if r.guard is not None)
        data = rule.model_dump(mode="json") | {"severity": "severe"}
        with pytest.raises(ValidationError, match="not localised"):
            PolicyRule.model_validate(data)

    def test_default_policy_guards_each_localised_rule(self):
        rules = load_policies().rules
        localised = {r.id for r in rules if r.severity.value == "localised"}
        assert {r.id for r in rules if r.guard is not None} == localised
