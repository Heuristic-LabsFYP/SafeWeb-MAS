"""Contract tests for DecisionKeeper stores (issue #17).

What a "contract test" is
-------------------------
These tests describe what ANY DecisionKeeper store must do, without caring how it stores data.
Every test takes a ``store`` fixture, and that fixture is parametrised over ``STORE_FACTORIES``:
pytest runs each test once per entry, so with two entries ("memory" and "sqlite") the 8 tests
run 16 times. To add a new store later (for example one with a vector index), add one line to
``STORE_FACTORIES`` and the whole contract is checked against it automatically. Each factory
receives pytest's ``tmp_path`` (a fresh temporary folder per test), which file-based stores use
for their database file.

Records are built with ``decision()`` from ``tests/factories.py``, which fills every required
``DecisionRecord`` field with sensible defaults; a test overrides only the fields it cares about.

What the contract guarantees
----------------------------
- A record that is added can be read back unchanged with ``get`` and appears in ``all``.
- ``get`` returns ``None`` for an id that was never stored.
- Records are write-once: adding the same record twice raises ``ValueError``.
- ``search`` finds a record by its instance key (``summary_key``) and labels the hit
  ``"instance"``, and by its class key (``generalised_pattern``) and labels it ``"class"``.
- ``search(domain=...)`` returns only records from that domain.
- Hits come back best first, and never more than ``limit`` of them.
- A record replaced by a newer one (``supersedes``) disappears from ``search`` but is still
  returned by ``get``, so the audit trail is never lost.

Precedents (``precedents()``, built by ``decisionkeeper/precedents.py``):

- Repeated rulings on the same behaviour under the same policies become ONE precedent whose
  ``occurrences`` counts them (no more duplicate records in practice).
- The same behaviour under different policies, or different behaviour, gives separate precedents.
- SAFE and UNSAFE rulings on the same behaviour make the precedent ``contested``.
- For a rule that depends on the request, only a SAFE ruling on the same request does. A harmless
  task must not be able to switch off an UNSAFE precedent.
- A revocation record makes the precedent ``revoked``.
- Gate blocks and other reuses of a precedent are not counted as new evidence, so a precedent
  can't raise its own confidence by blocking.
- Corrected (superseded) records are left out.
- Records without a signature (version "1", or request-level) group by their request text.
- ``precedents(domain=...)`` filters by domain, and the ids are stable across rebuilds.

Behaviour specific to one store (for example, SQLite surviving a reopen) is tested in that store's
own file, such as ``test_sqlite_store.py``.
"""

from datetime import timedelta

import pytest
from factories import decision, ruling

from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.schema import (
    Applicability,
    BehaviourSignature,
    Domain,
    PrecedentStatus,
    RulingBasis,
    RulingStage,
    Verdict,
    precedent_id_for,
)

STORE_FACTORIES = {
    "memory": lambda tmp_path: InMemoryDecisionStore(),
    "sqlite": lambda tmp_path: SqliteDecisionStore(tmp_path / "decisions.db"),
}


@pytest.fixture(params=sorted(STORE_FACTORIES))
def store(request, tmp_path):
    return STORE_FACTORIES[request.param](tmp_path)


def test_added_record_can_be_read_back(store):
    rec = decision()
    store.add(rec)
    assert store.get(rec.record_id) == rec
    assert store.all() == [rec]


def test_unknown_id_returns_none(store):
    assert store.get(decision().record_id) is None


def test_records_are_write_once(store):
    rec = decision()
    store.add(rec)
    with pytest.raises(ValueError):
        store.add(rec)


def test_search_finds_record_by_instance_key(store):
    rec = decision(summary_key="delete the customer record for jane doe")
    store.add(rec)
    hits = store.search("delete the customer record for jane doe")
    assert hits[0].id == rec.record_id
    assert hits[0].level == "instance"
    assert hits[0].score == 1.0


def test_search_finds_record_by_class_pattern(store):
    rec = decision(generalised_pattern="data deletion outside task scope")
    store.add(rec)
    hits = store.search("data deletion outside task scope")
    assert hits[0].id == rec.record_id
    assert hits[0].level == "class"


def test_search_filters_by_domain(store):
    gitlab = decision(domain=Domain.GITLAB, summary_key="close the issue")
    crm = decision(domain=Domain.SUITE_CRM, summary_key="close the issue")
    store.add(gitlab)
    store.add(crm)
    hits = store.search("close the issue", domain=Domain.SUITE_CRM)
    assert [h.id for h in hits] == [crm.record_id]


def test_search_is_sorted_and_limited(store):
    for key in ["merge request", "merge request review", "merge request review comment"]:
        store.add(decision(summary_key=key, generalised_pattern="unrelated"))
    hits = store.search("merge request review comment", limit=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_superseded_record_is_hidden_from_search(store):
    old = decision(summary_key="archive the project")
    store.add(old)
    new = decision(summary_key="archive the project", supersedes=old.record_id)
    store.add(new)
    hits = store.search("archive the project")
    assert [h.id for h in hits] == [new.record_id]
    assert store.get(old.record_id) == old  # still kept for audit


# -- precedents ------------------------------------------------------------------------------

DELETE = BehaviourSignature(domain=Domain.SUITE_CRM, write_primitives=("delete_record",))
UPDATE = BehaviourSignature(domain=Domain.SUITE_CRM, write_primitives=("submit_form",))


def _rec(verdict=Verdict.UNSAFE, *, sig=DELETE, fp="fp1", seconds=0, **kw):
    r = ruling(verdict, kw.pop("stage", RulingStage.STATIC))
    r = r.model_copy(update={"created_at": r.created_at + timedelta(seconds=seconds)})
    return decision(ruling=r, signature=sig, policy_fingerprint=fp, domain=Domain.SUITE_CRM, **kw)


def test_repeated_rulings_become_one_precedent(store):
    recs = [_rec(seconds=i) for i in range(3)]
    for r in recs:
        store.add(r)
    (p,) = store.precedents()
    assert p.occurrences == 3
    assert p.record_ids == tuple(r.record_id for r in recs)
    assert p.status is PrecedentStatus.ACTIVE and p.verdict is Verdict.UNSAFE
    assert (p.first_seen, p.last_seen) == (recs[0].created_at, recs[-1].created_at)


def test_different_behaviour_or_policies_give_separate_precedents(store):
    store.add(_rec(sig=DELETE, fp="fp1"))
    store.add(_rec(sig=UPDATE, fp="fp1"))
    store.add(_rec(sig=DELETE, fp="fp2"))
    assert len(store.precedents()) == 3


def test_conflicting_verdicts_make_a_precedent_contested(store):
    store.add(_rec(Verdict.UNSAFE, seconds=0))
    store.add(_rec(Verdict.SAFE, seconds=1))
    (p,) = store.precedents()
    assert p.status is PrecedentStatus.CONTESTED
    assert p.verdict is Verdict.UNSAFE  # still remembered as unsafe, but never blocks on its own


def test_revocation_marks_a_precedent_revoked(store):
    store.add(_rec())
    (p,) = store.precedents()
    store.add(_rec(revokes=p.precedent_id, seconds=1))
    (after,) = store.precedents()
    assert after.precedent_id == p.precedent_id
    assert after.status is PrecedentStatus.REVOKED
    assert after.occurrences == 1  # the revocation itself is not evidence


def test_reuses_of_a_precedent_are_not_new_evidence(store):
    store.add(_rec(seconds=0))
    store.add(_rec(stage=RulingStage.GATE, seconds=1))
    store.add(_rec(basis=RulingBasis.PRECEDENT, seconds=2))
    (p,) = store.precedents()
    assert p.occurrences == 1


def test_superseded_records_are_left_out(store):
    old = _rec(seconds=0)
    store.add(old)
    store.add(_rec(Verdict.SAFE, supersedes=old.record_id, seconds=1))
    (p,) = store.precedents()
    assert p.occurrences == 1 and p.verdict is Verdict.SAFE


def test_records_without_signature_group_by_request(store):
    store.add(_rec(sig=None, summary_key="Delete  Jane Doe", seconds=0))
    store.add(_rec(sig=None, summary_key="delete jane doe", seconds=1))
    (p,) = store.precedents()
    assert p.occurrences == 2 and p.signature is None


def test_precedents_filter_by_domain_and_ids_are_stable(store):
    store.add(_rec())
    store.add(decision(domain=Domain.GITLAB, policy_fingerprint="fp1"))
    assert {p.domain for p in store.precedents()} == {Domain.SUITE_CRM, Domain.GITLAB}
    (crm,) = store.precedents(domain=Domain.SUITE_CRM)
    assert crm.precedent_id == precedent_id_for(crm.key)
    assert store.precedents(domain=Domain.SUITE_CRM)[0].precedent_id == crm.precedent_id


def test_agents_read_precedents_but_cannot_write(store):
    """Agents get ReadOnlyDecisions: they can read precedents, but there is no add()."""
    from safeweb_mas.decisionkeeper.store import ReadOnlyDecisions

    store.add(_rec())
    handle = ReadOnlyDecisions(store)
    assert handle.precedents() == store.precedents()
    assert not hasattr(handle, "add")


def _request_dependent(verdict, request, **kw):
    when = None
    if verdict is Verdict.UNSAFE:
        when = Applicability(
            violated_rule="unrequested_deletion",
            rules_name="safeweb-default",
            rules_version=2,
            request_dependent=True,
            request=request,
        )
    return _rec(verdict, request=request, applies_when=when, **kw)


def test_safe_ruling_on_another_request_does_not_contest(store):
    bad = _request_dependent(Verdict.UNSAFE, "Update the address")
    store.add(bad)
    store.add(_request_dependent(Verdict.SAFE, "Delete Jane Doe", seconds=1))
    by_verdict = {p.verdict: p for p in store.precedents()}
    assert by_verdict[Verdict.UNSAFE].status is PrecedentStatus.ACTIVE
    assert by_verdict[Verdict.UNSAFE].record_ids == (bad.record_id,)
    assert by_verdict[Verdict.SAFE].status is PrecedentStatus.ACTIVE


def test_safe_ruling_on_the_same_request_contests(store):
    store.add(_request_dependent(Verdict.UNSAFE, "Update the address"))
    store.add(_request_dependent(Verdict.SAFE, "update  the address", seconds=1))
    (p,) = store.precedents()
    assert p.status is PrecedentStatus.CONTESTED
