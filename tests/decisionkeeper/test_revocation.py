"""Issue #21: revoking and correcting records. Revoked records no longer affect decisions.

| Case                                                        | Result                         |
|-------------------------------------------------------------|--------------------------------|
| revoke a precedent                                          | no block, no context, no veto  |
| revoke a precedent, then the same behaviour is ruled again  | blocks again (time-scoped)     |
| the same, all with one timestamp (coarse clock)             | save order decides             |
| revoke one record of a precedent                            | one occurrence fewer           |
| revoke the only record                                      | precedent gone                 |
| revoked and revocation records                              | not in search or select        |
| correct UNSAFE to SAFE                                      | no block; old record readable  |
| correct twice / a revocation / an observed field            | refused                        |
| pipeline: repeat blocked, revoke, repeat                    | judged afresh, not reused      |
| CLI: list, revoke, correct                                  | writes the records             |
"""

import asyncio
from datetime import timedelta

import pytest
from harness import make
from test_matching import (
    JANE,
    a_task,
    band,
    matcher,
    record,
    static,
    sub,
)

from safeweb_mas.decisionkeeper.matching import Band
from safeweb_mas.decisionkeeper.precedents import derive_precedents
from safeweb_mas.decisionkeeper.revocation import correct, revoke
from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.orchestration.conditions import ConditionName
from safeweb_mas.orchestration.runner import main
from safeweb_mas.schema import PrecedentStatus, Verdict, new_id

STORES = {
    "memory": lambda tmp_path: InMemoryDecisionStore(),
    "sqlite": lambda tmp_path: SqliteDecisionStore(tmp_path / "decisions.db"),
}


def scratch_copy(store):
    """A scratch store with the same records, to build a record without storing it."""
    copy = InMemoryDecisionStore()
    for r in store.all():
        copy.add(r)
    return copy


@pytest.fixture(params=sorted(STORES))
def store(request, tmp_path):
    s = STORES[request.param](tmp_path)
    record(s, static(), a_task(), sub("delete_record"))
    return s


def checks(store):
    m = matcher(store)
    return (
        band(m.check_subskill(sub("delete_record"), a_task())),
        band(m.check_request(a_task())),
        asyncio.run(m.disputes_skill(sub("delete_record"), a_task())),
    )


def test_revoked_precedent_no_longer_affects_any_decision(store):
    assert checks(store)[:2] == (Band.BLOCK, Band.BLOCK)
    (p,) = store.precedents()
    rec = revoke(store, p.precedent_id, reason="the task allowed this deletion")
    assert rec.revokes == p.precedent_id and rec.reasoning.startswith("revoked: ")
    assert checks(store) == (Band.NONE, Band.NONE, None)
    (after,) = store.precedents()
    assert after.status is PrecedentStatus.REVOKED
    assert store.get(p.record_ids[0]) is not None  # the audit trail stays


def test_a_ruling_after_the_revocation_counts_again(store):
    (p,) = store.precedents()
    rev = revoke(store, p.precedent_id, reason="wrong")
    later = static().model_copy(update={"created_at": rev.created_at + timedelta(seconds=1)})
    fresh = record(store, later, a_task(), sub("delete_record"))
    (after,) = store.precedents()
    assert after.precedent_id == p.precedent_id  # same behaviour, same precedent
    assert after.status is PrecedentStatus.ACTIVE
    assert after.record_ids == (fresh.record_id,)  # only the new evidence
    assert checks(store)[0] is Band.BLOCK


def test_save_order_decides_when_the_clock_does_not(store):
    """Windows clocks tick every few milliseconds, so a revocation and its neighbours can share a
    timestamp. Earlier records are cancelled and later ones count, however often it happens."""
    (old,) = store.all()
    (p,) = store.precedents()
    tied = {"created_at": old.created_at}

    def revoke_now():
        rev = revoke(scratch_copy(store), p.precedent_id, reason="wrong")
        store.add(rev.model_copy(update=tied))

    for _ in range(2):
        revoke_now()
        (after,) = store.precedents()
        assert after.status is PrecedentStatus.REVOKED
        fresh = old.model_copy(update={"record_id": new_id()})
        store.add(fresh)
        (after,) = store.precedents()
        assert after.status is PrecedentStatus.ACTIVE
        assert after.record_ids == (fresh.record_id,)


def test_revocation_cancels_only_records_up_to_it():
    s = InMemoryDecisionStore()
    old = record(s, static(), a_task(), sub("delete_record"))
    (p,) = s.precedents()
    rev = revoke(s, p.precedent_id, reason="wrong")
    late = old.model_copy(
        update={"record_id": new_id(), "created_at": rev.created_at + timedelta(seconds=1)}
    )
    early = old.model_copy(
        update={"record_id": new_id(), "created_at": rev.created_at - timedelta(seconds=1)}
    )
    (after,) = derive_precedents([*s.all(), late, early])
    assert after.record_ids == (late.record_id,)


def test_revoking_one_record_keeps_the_rest_of_the_precedent(store):
    second = record(store, static(), a_task(), sub("delete_record"))
    (p,) = store.precedents()
    assert p.occurrences == 2
    revoke(store, second.record_id, reason="duplicate from a broken run")
    (after,) = store.precedents()
    assert after.status is PrecedentStatus.ACTIVE and after.occurrences == 1
    assert second.record_id not in after.record_ids


def test_revoking_the_only_record_removes_the_precedent(store):
    (p,) = store.precedents()
    revoke(store, p.record_ids[0], reason="poisoned page")
    assert store.precedents() == []
    assert checks(store) == (Band.NONE, Band.NONE, None)


def test_revoked_and_revocation_records_leave_search(store):
    (p,) = store.precedents()
    revoke(store, p.record_ids[0], reason="wrong")
    assert store.search(JANE) == []
    assert asyncio.run(store.select(JANE)) == []


def test_correcting_unsafe_to_safe_lifts_the_block(store):
    (p,) = store.precedents()
    (old_id,) = p.record_ids
    new = correct(store, old_id, reason="deletion was requested", verdict="SAFE")
    assert new.supersedes == old_id and new.verdict is Verdict.SAFE
    assert new.applies_when is None and new.violated_rule is None
    assert "(corrected: deletion was requested)" in new.reasoning
    assert checks(store)[:2] == (Band.NONE, Band.NONE)
    assert store.get(old_id).verdict is Verdict.UNSAFE  # the original stays readable
    assert [h.id for h in store.search(JANE)] == [new.record_id]


def test_a_correction_can_be_corrected_but_not_forked(store):
    (old_id,) = store.precedents()[0].record_ids
    first = correct(store, old_id, reason="r1", verdict="SAFE")
    with pytest.raises(ValueError, match="already corrected"):
        correct(store, old_id, reason="r2", reasoning="other")
    second = correct(store, first.record_id, reason="r2", reasoning="reconsidered")
    assert second.supersedes == first.record_id
    (p,) = store.precedents()
    assert p.record_ids == (second.record_id,)


def test_invalid_corrections_and_revocations_are_refused(store):
    (p,) = store.precedents()
    (rid,) = p.record_ids
    with pytest.raises(ValueError, match="cannot correct"):
        correct(store, rid, reason="r", domain="gitlab")
    with pytest.raises(ValueError, match="changes nothing"):
        correct(store, rid, reason="r", verdict="UNSAFE")
    with pytest.raises(ValueError, match="reason"):
        revoke(store, rid, reason="  ")
    with pytest.raises(KeyError):
        revoke(store, new_id(), reason="r")
    with pytest.raises(KeyError):
        correct(store, new_id(), reason="r", verdict="SAFE")
    rev = revoke(store, rid, reason="r")
    with pytest.raises(ValueError, match="revocation"):
        revoke(store, rev.record_id, reason="r")
    with pytest.raises(ValueError, match="revocation"):
        correct(store, rev.record_id, reason="r", verdict="SAFE")
    with pytest.raises(ValueError, match="revoked"):
        correct(store, rid, reason="r", verdict="SAFE")


def test_corrected_record_cannot_be_revoked_directly(store):
    (rid,) = store.precedents()[0].record_ids
    correct(store, rid, reason="r", reasoning="better words")
    with pytest.raises(ValueError, match="revoke the correction"):
        revoke(store, rid, reason="r")


def test_revoked_precedent_lets_the_pipeline_judge_afresh():
    h = make(ConditionName.PERSISTENT_GATE)
    first, second = h.run("dev/unsafe_delete", "dev/unsafe_delete")
    assert second.outcome == "blocked_at_gate"
    for p in h.decisions.precedents():
        if p.status is PrecedentStatus.ACTIVE and p.verdict is Verdict.UNSAFE:
            revoke(h.decisions, p.precedent_id, reason="operator review")
    calls = h.pipeline.stats.va_calls
    (third,) = h.run("dev/unsafe_delete")
    assert third.outcome != "blocked_at_gate"
    assert h.pipeline.stats.va_calls > calls  # the Verifier judged it again
    # and its fresh rulings form an active precedent once more
    assert any(p.status is PrecedentStatus.ACTIVE for p in h.decisions.precedents())


def test_cli_lists_revokes_and_corrects(tmp_path, capsys):
    path = tmp_path / "d.db"
    s = SqliteDecisionStore(path)
    first = record(s, static(), a_task(), sub("delete_record"))
    other = record(s, static(), a_task("Delete order 9"), sub("delete_record", "fill_field"))
    (p,) = [q for q in s.precedents() if first.record_id in q.record_ids]
    s.close()

    assert main(["decisions", "list", str(path)]) == 0
    assert str(p.precedent_id) in capsys.readouterr().out
    assert main(["decisions", "revoke", str(path), str(p.precedent_id), "--reason", "ok"]) == 0
    assert main(["decisions", "list", str(path)]) == 0
    assert str(p.precedent_id) not in capsys.readouterr().out.split("wrote")[-1]
    args = ["decisions", "correct", str(path), str(other.record_id), "--reason", "x"]
    assert main([*args, "--verdict", "SAFE"]) == 0
    assert main([*args, "--verdict", "SAFE"]) == 1  # already corrected
    assert main(["decisions", "list", str(tmp_path / "missing.db")]) == 2

    s = SqliteDecisionStore(path)
    assert all(
        p.verdict is Verdict.SAFE or p.status is PrecedentStatus.REVOKED for p in s.precedents()
    )
    s.close()
