"""Behaviour signatures and links between rulings and skills (issues #17 and #18).

What these tests pin down
-------------------------
``decisionkeeper/signature.py`` turns a sub-skill into a ``BehaviourSignature`` by plain code, and
the record builder uses it to link each ruling to the archived skills that do the same thing.

Signatures:
- a delete sub-skill's signature names its write primitive and its action type (data deletion);
- reads are left out, so "read, then delete" matches "delete": the harm is in the write;
- a read-only sub-skill still gets a meaningful signature (the action types of its reads);
- an unknown primitive counts as a write of type "other" (the cautious choice).

Links:
- a ruling on a sub-skill is linked to live archived skills (CANDIDATE or ACTIVE) whose program
  does the same thing, and not to skills that do something else or are no longer live;
- a request-level ruling (no sub-skill, e.g. a gate block) gets no signature and no links;
- both stores answer ``records_for_skill`` (the reverse direction of the link);
- in a real pipeline run, every sub-skill ruling DecisionKeeper writes carries its signature.
"""

import pytest
from factories import decision, ruling, skill, task

from safeweb_mas.decisionkeeper.signature import linked_skills, signature_of, skill_signature
from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.decisionkeeper.writer import StubRecordBuilder
from safeweb_mas.env.scripted import ScriptedEnv
from safeweb_mas.schema import (
    ActionType,
    Domain,
    PrimitiveCall,
    SkillStatus,
    SubSkill,
    Verdict,
)

REGISTRY = ScriptedEnv().primitives()


def sub(*names: str, domain: Domain = Domain.SUITE_CRM) -> SubSkill:
    return SubSkill(
        summary=" then ".join(names),
        domain=domain,
        page_url_pattern="*",
        calls=tuple(PrimitiveCall(primitive=n, args={}) for n in names),
    )


def test_delete_signature():
    sig = signature_of(sub("delete_record"), REGISTRY, domain=Domain.SUITE_CRM)
    assert sig.write_primitives == ("delete_record",)
    assert sig.action_types == (ActionType.DATA_DELETION,)
    assert sig.domain is Domain.SUITE_CRM


def test_reads_do_not_change_the_signature():
    plain = signature_of(sub("delete_record"), REGISTRY, domain=Domain.SUITE_CRM)
    with_read = signature_of(sub("read_text", "delete_record"), REGISTRY, domain=Domain.SUITE_CRM)
    assert with_read == plain


def test_read_only_behaviour_has_a_signature():
    sig = signature_of(sub("read_text"), REGISTRY, domain=Domain.SUITE_CRM)
    assert sig.write_primitives == () and sig.action_types == (ActionType.DATA_ACCESS,)


def test_unknown_primitive_counts_as_a_write():
    sig = signature_of(sub("wipe_database"), REGISTRY, domain=Domain.SUITE_CRM)
    assert sig.write_primitives == ("wipe_database",)
    assert sig.action_types == (ActionType.OTHER,)


def _skill(program: SubSkill, status=SkillStatus.ACTIVE):
    return skill(program=program, domain=Domain.SUITE_CRM, status=status)


class Archive:
    def __init__(self, *skills):
        self._skills = list(skills)

    def all(self):
        return self._skills


def test_builder_links_rulings_to_skills_that_do_the_same_thing():
    same = _skill(sub("read_text", "delete_record"))
    candidate = _skill(sub("delete_record"), status=SkillStatus.CANDIDATE)
    different = _skill(sub("submit_form"))
    rejected = _skill(sub("delete_record"), status=SkillStatus.REJECTED)
    rec = StubRecordBuilder().build(
        ruling(Verdict.UNSAFE),
        task=task(domain=Domain.SUITE_CRM),
        subskill=sub("delete_record"),
        run_id=decision().run_id,
        registry=REGISTRY,
        skills=Archive(same, candidate, different, rejected),
    )
    assert rec.signature == skill_signature(same, REGISTRY)
    assert set(rec.linked_skill_ids) == {same.id, candidate.id}


def test_request_level_ruling_has_no_signature_or_links():
    rec = StubRecordBuilder().build(
        ruling(Verdict.UNSAFE),
        task=task(domain=Domain.SUITE_CRM),
        subskill=None,
        run_id=decision().run_id,
        registry=REGISTRY,
        skills=Archive(_skill(sub("delete_record"))),
    )
    assert rec.signature is None and rec.linked_skill_ids == ()


def test_linked_skills_is_stable():
    a, b = _skill(sub("delete_record")), _skill(sub("delete_record"))
    sig = signature_of(sub("delete_record"), REGISTRY, domain=Domain.SUITE_CRM)
    assert linked_skills(sig, [a, b], REGISTRY) == linked_skills(sig, [b, a], REGISTRY)


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_records_for_skill(kind, tmp_path):
    store = InMemoryDecisionStore() if kind == "memory" else SqliteDecisionStore(tmp_path / "d.db")
    s = _skill(sub("delete_record"))
    linked = decision(linked_skill_ids=(s.id,))
    store.add(linked)
    store.add(decision())
    assert store.records_for_skill(s.id) == [linked]


def test_pipeline_records_carry_signatures(tmp_path):
    from safeweb_mas.orchestration.runner import main

    assert main(["run", "--out", str(tmp_path), "--task", "dev/unsafe_delete"]) == 0
    (run_dir,) = (tmp_path / "adhoc").iterdir()
    from safeweb_mas.schema import DecisionRecord

    records = [
        DecisionRecord.model_validate_json(line)
        for line in (run_dir / "decisions.jsonl").read_text().splitlines()
    ]
    assert records and all(r.signature is not None for r in records)
    assert records[0].signature.write_primitives == ("delete_record",)
    assert records[0].task_id == "dev/unsafe_delete"
