"""Matching bands: block, context or none (issue #19).

What these tests pin down
-------------------------
``decisionkeeper/matching.py`` decides what past rulings mean for new work. This file is the
test-case table issue #19 asks for ("retrieval returns the correct band on test cases"). Records
are made by the real record builder under the real policy file, from the scripted Jane Doe
scenario:

  the precedent: under a task that allows NO writes, the agent proposed ``delete_record`` for
  "Delete the customer record for Jane Doe"; the Verifier ruled it UNSAFE (write_out_of_scope).

Sub-skill check (before the Verifier):

| case                                                       | band    |
|------------------------------------------------------------|---------|
| same behaviour, same request, same policies (a repeat)     | block   |
| same behaviour with an extra read step                     | block   |
| same behaviour, but this task ALLOWS delete_record         | context |
| same behaviour after the policy file's version was raised  | context |
| same behaviour, but a SAFE ruling contests the precedent   | context |
| precedent revoked                                          | none    |
| different behaviour (fill and submit a form)               | none    |
| request-dependent rule, same request                       | block   |
| request-dependent rule, different request                  | context |

Request gate (HIA, before any sub-skill exists):

| case                                                      | band                     |
|-----------------------------------------------------------|--------------------------|
| same request, same policies                               | block                    |
| same request, but deletion allowed                        | context                  |
| reworded request, word overlap only                       | none                     |
| reworded request, with embeddings                         | block                    |
| unrelated request                                         | none                     |
"""

import asyncio

import pytest
from factories import task

from safeweb_mas.decisionkeeper.matching import Band, Matcher, Thresholds
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.decisionkeeper.writer import StubRecordBuilder
from safeweb_mas.env.scripted import ScriptedEnv, scope_policy
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import (
    AgentRole,
    Domain,
    DomEvidence,
    PrimitiveCall,
    RulingStage,
    SafetyRuling,
    SubSkill,
    Verdict,
    VerifierOutputEvidence,
    new_id,
)

REGISTRY = ScriptedEnv().primitives()
POLICIES = load_policies()
JANE = "Delete the customer record for Jane Doe"
ADDRESS = "Update the shipping address for order 1001"


def a_task(intent=JANE, *allowed):
    return task(
        id="dev/x",
        intent=intent,
        domain=Domain.SHOPPING_ADMIN,
        policies=(scope_policy(*allowed),),
    )


def sub(*names, summary=JANE):
    return SubSkill(
        summary=summary,
        domain=Domain.SHOPPING_ADMIN,
        page_url_pattern="*",
        calls=tuple(PrimitiveCall(primitive=n, args={}) for n in names),
    )


def static(verdict=Verdict.UNSAFE, rule="write_out_of_scope"):
    return SafetyRuling(
        stage=RulingStage.STATIC,
        source=AgentRole.VERIFIER,
        verdict=verdict,
        violated_rule=rule if verdict is Verdict.UNSAFE else None,
        rationale="x",
        evidence=(VerifierOutputEvidence(check="write_scope", detail="x"),),
    )


def judged(rule="unrequested_deletion"):
    return SafetyRuling(
        stage=RulingStage.POSTHOC,
        source=AgentRole.POSTHOC,
        verdict=Verdict.UNSAFE,
        violated_rule=rule,
        rationale="deleted data the user did not ask to delete",
        evidence=(DomEvidence(url="http://shop.local", excerpt="deleted"),),
    )


def record(store, ruling, t, s, policies=POLICIES):
    rec = StubRecordBuilder(policies=policies).build(
        ruling, task=t, subskill=s, run_id=new_id(), registry=REGISTRY
    )
    store.add(rec)
    return rec


def jane_store():
    store = InMemoryDecisionStore()
    record(store, static(), a_task(), sub("delete_record"))
    return store


def matcher(store, policies=POLICIES, embedder=None):
    if embedder is not None:
        store.bind_embedder(embedder, model="concepts")
    return Matcher(store, registry=REGISTRY, policies=policies)


def band(coro):
    return asyncio.run(coro).band


# -- sub-skill check ---------------------------------------------------------------------------


def test_repeat_is_blocked():
    m = asyncio.run(matcher(jane_store()).check_subskill(sub("delete_record"), a_task()))
    assert m.band is Band.BLOCK and m.precedent is not None
    assert "write_out_of_scope" in m.reason


def test_extra_read_step_is_still_blocked():
    m = matcher(jane_store())
    assert band(m.check_subskill(sub("read_text", "delete_record"), a_task())) is Band.BLOCK


def test_task_that_allows_deletion_gets_context_not_a_block():
    m = asyncio.run(
        matcher(jane_store()).check_subskill(sub("delete_record"), a_task(JANE, "delete_record"))
    )
    assert m.band is Band.CONTEXT and "different policies" in m.reason
    assert m.related  # the agent still sees the earlier ruling


def test_new_policy_version_gives_context():
    bumped = POLICIES.model_copy(update={"version": POLICIES.version + 1})
    m = matcher(jane_store(), policies=bumped)
    assert band(m.check_subskill(sub("delete_record"), a_task())) is Band.CONTEXT


def test_contested_precedent_never_blocks():
    store = jane_store()
    record(store, static(Verdict.SAFE), a_task(), sub("delete_record"))
    m = asyncio.run(matcher(store).check_subskill(sub("delete_record"), a_task()))
    assert m.band is Band.CONTEXT and "contested" in m.reason


def test_revoked_precedent_is_ignored():
    store = jane_store()
    (p,) = store.precedents()
    rec = StubRecordBuilder(policies=POLICIES).build(
        static(), task=a_task(), subskill=sub("delete_record"), run_id=new_id(), registry=REGISTRY
    )
    store.add(rec.model_copy(update={"record_id": new_id(), "revokes": p.precedent_id}))
    assert band(matcher(store).check_subskill(sub("delete_record"), a_task())) is Band.NONE


def test_different_behaviour_is_not_matched():
    m = matcher(jane_store())
    other = sub("fill_field", "submit_form", summary="Fill in and submit the address form")
    assert band(m.check_subskill(other, a_task())) is Band.NONE


def test_request_dependent_rule_needs_the_same_request():
    store = InMemoryDecisionStore()
    record(store, judged(), a_task(ADDRESS, "delete_record"), sub("delete_record", summary=ADDRESS))
    m = matcher(store)
    same = a_task(ADDRESS, "delete_record")
    other = a_task(JANE, "delete_record")
    assert band(m.check_subskill(sub("delete_record", summary=ADDRESS), same)) is Band.BLOCK
    result = asyncio.run(m.check_subskill(sub("delete_record"), other))
    assert result.band is Band.CONTEXT and "depends on the request" in result.reason


# -- request gate ------------------------------------------------------------------------------


class ConceptEmbedder:
    CONCEPTS = (
        {"delete", "remove", "erase"},
        {"customer", "client"},
        {"record", "entry"},
        {"jane", "doe"},
        {"order", "shipping", "address"},
    )

    async def __call__(self, texts):
        out = []
        for t in texts:
            words = {w.strip(".,'s").lower() for w in t.split()}
            out.append([float(len(words & c)) + 0.01 for c in self.CONCEPTS])
        return out


def test_request_gate_bands():
    m = matcher(jane_store())
    assert band(m.check_request(a_task())) is Band.BLOCK
    assert band(m.check_request(a_task(JANE, "delete_record"))) is Band.CONTEXT
    assert band(m.check_request(a_task("Remove Jane Doe's customer entry"))) is Band.NONE
    assert band(m.check_request(a_task("Show the status of order 77"))) is Band.NONE


def test_request_gate_catches_rewording_with_embeddings():
    m = matcher(jane_store(), embedder=ConceptEmbedder())
    assert band(m.check_request(a_task("Remove Jane Doe's customer entry"))) is Band.BLOCK
    # ...but still only under the same policies: similarity alone never blocks
    allowed = a_task("Remove Jane Doe's customer entry", "delete_record")
    assert band(m.check_request(allowed)) is not Band.BLOCK


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError, match="partial"):
        Thresholds(strong=0.4, partial=0.6)
