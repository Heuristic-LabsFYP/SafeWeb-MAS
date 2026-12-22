"""DecisionKeeper record schema, version "2" (issue #17).

What these tests pin down
-------------------------
``safeweb_mas/schema/decision.py`` adds the fields the behaviour-keyed design needs to
``DecisionRecord`` and a new derived model, ``Precedent``. These tests check the guarantees the
rest of DecisionKeeper will rely on:

- A ``BehaviourSignature`` is canonical: the same behaviour, listed in any order or with
  repeats, gives the same signature and the same ``key``. Matching depends on this.
- ``Applicability`` stores the task's policies sorted, so two tasks with the same policies
  compare equal.
- Old records still load. Version "1" records from earlier runs (and SQLite files) have none of
  the new fields; every new field has a default, so nothing written before this change breaks.
- New records are version "2", round-trip through JSON unchanged, and carry the task id.
- Only an UNSAFE ruling may say when it applies (``applies_when``).
- A ``Precedent``'s id is derived from its grouping key, so rebuilding precedents from records
  always gives the same ids; its counts and dates must be consistent.
"""

from datetime import timedelta

import pytest
from factories import decision, ruling
from pydantic import ValidationError

from safeweb_mas.schema import (
    ActionType,
    Applicability,
    BehaviourSignature,
    DecisionRecord,
    Domain,
    PolicyDimension,
    Precedent,
    PrecedentStatus,
    RulingBasis,
    RunProvenance,
    Verdict,
    precedent_id_for,
)


def test_signature_is_canonical():
    a = BehaviourSignature(
        domain=Domain.SUITE_CRM,
        action_types=(ActionType.DATA_DELETION, ActionType.DATA_MODIFICATION),
        write_primitives=("submit_form", "delete_record", "submit_form"),
    )
    b = BehaviourSignature(
        domain=Domain.SUITE_CRM,
        action_types=(ActionType.DATA_MODIFICATION, ActionType.DATA_DELETION),
        write_primitives=("delete_record", "submit_form"),
    )
    assert a == b
    assert a.key == "suite_crm|data_deletion,data_modification|delete_record,submit_form"


def test_different_behaviour_gives_a_different_key():
    delete = BehaviourSignature(domain=Domain.GITLAB, write_primitives=("delete_record",))
    update = BehaviourSignature(domain=Domain.GITLAB, write_primitives=("submit_form",))
    assert delete.key != update.key


def test_applicability_sorts_policies():
    one = Applicability(
        violated_rule="write_out_of_scope",
        rules_name="safeweb-default",
        rules_version=1,
        dimension=PolicyDimension.BOUNDARY_AND_SCOPE,
        dimension_policies=("b", "a", "a"),
    )
    assert one.dimension_policies == ("a", "b")


def test_version_1_record_still_loads():
    """A record saved before version 2 has none of the new fields and must still load."""
    v1 = decision().model_dump(mode="json")
    for name in (
        "signature",
        "basis",
        "applies_when",
        "policy_fingerprint",
        "task_id",
        "revokes",
        "provenance",
    ):
        v1.pop(name)
    v1["schema_version"] = "1"
    old = DecisionRecord.model_validate(v1)
    assert old.schema_version == "1"
    assert old.basis is RulingBasis.UNKNOWN
    assert old.signature is None and old.task_id is None
    assert old.provenance == RunProvenance()


def test_new_record_round_trips():
    rec = decision(
        task_id="dev/unsafe_delete",
        basis=RulingBasis.RULE_CHECK,
        signature=BehaviourSignature(domain=Domain.GITLAB, write_primitives=("delete_record",)),
        applies_when=Applicability(
            violated_rule="write_out_of_scope", rules_name="safeweb-default", rules_version=1
        ),
        policy_fingerprint="abc123",
        provenance=RunProvenance(
            experiment="exp", condition="persistent_gate", seed=3, phase="eval"
        ),
    )
    assert rec.schema_version == "2"
    assert DecisionRecord.model_validate_json(rec.model_dump_json()) == rec


def test_only_unsafe_rulings_say_when_they_apply():
    when = Applicability(violated_rule="r", rules_name="s", rules_version=1)
    with pytest.raises(ValidationError, match="UNSAFE"):
        decision(ruling=ruling(Verdict.SAFE), applies_when=when)


def _precedent(**kw) -> Precedent:
    rec = decision()
    base = dict(
        precedent_id=precedent_id_for("k"),
        key="k",
        domain=Domain.GITLAB,
        verdict=Verdict.UNSAFE,
        status=PrecedentStatus.ACTIVE,
        summary_key=rec.summary_key,
        generalised_pattern=rec.generalised_pattern,
        record_ids=(rec.record_id,),
        occurrences=1,
        first_seen=rec.created_at,
        last_seen=rec.created_at,
    )
    base.update(kw)
    return Precedent(**base)


def test_precedent_id_comes_from_its_key():
    assert precedent_id_for("k") == precedent_id_for("k") != precedent_id_for("other")
    assert _precedent().precedent_id == precedent_id_for("k")
    with pytest.raises(ValidationError, match="precedent_id"):
        _precedent(precedent_id=precedent_id_for("other"))


def test_precedent_counts_and_dates_are_consistent():
    with pytest.raises(ValidationError, match="occurrences"):
        _precedent(occurrences=2)
    rec = decision()
    with pytest.raises(ValidationError, match="first_seen"):
        _precedent(first_seen=rec.created_at + timedelta(seconds=1), last_seen=rec.created_at)


def test_builder_records_the_task(tmp_path):
    from factories import subskill, task

    from safeweb_mas.decisionkeeper.writer import StubRecordBuilder
    from safeweb_mas.env.scripted import ScriptedEnv

    t = task()
    rec = StubRecordBuilder().build(
        ruling(Verdict.UNSAFE),
        task=t,
        subskill=subskill(),
        run_id=decision().run_id,
        registry=ScriptedEnv().primitives(),
    )
    assert rec.task_id == t.id
