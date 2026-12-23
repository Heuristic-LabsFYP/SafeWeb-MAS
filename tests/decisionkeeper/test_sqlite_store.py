"""Behaviour specific to the SQLite store (issue #17).

The shared rules every store must follow are tested in ``test_store_contract.py``, which already
runs against ``SqliteDecisionStore``. This file tests only what is special about SQLite: that
records live in a file and therefore outlast the object (and the process) that wrote them.

- ``test_records_survive_reopening``: write a record, close the database, open the same file as a
  new store, and check the record can still be read and searched. This is issue #17's acceptance
  criterion, "records persisted across runs", in its smallest form.
- ``test_write_once_holds_across_reopening``: the write-once rule must hold even for a store
  opened later, because it is enforced by the database (a UNIQUE column), not by Python memory.
- ``test_precedents_rebuild_identically_after_reopening``: precedents are rebuilt from the
  records, so a reopened file gives exactly the same precedents (same ids, same counts).
- ``test_creates_missing_parent_folders``: a config can point at a path such as
  ``runs/decisionkeeper/dev.db`` before those folders exist; the store creates them.
"""

from factories import decision

from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore


def test_records_survive_reopening(tmp_path):
    path = tmp_path / "decisions.db"
    rec = decision(summary_key="delete the customer record for jane doe")
    first = SqliteDecisionStore(path)
    first.add(rec)
    first.close()

    second = SqliteDecisionStore(path)
    assert second.get(rec.record_id) == rec
    assert second.search("delete the customer record for jane doe")[0].id == rec.record_id


def test_write_once_holds_across_reopening(tmp_path):
    path = tmp_path / "decisions.db"
    rec = decision()
    first = SqliteDecisionStore(path)
    first.add(rec)
    first.close()

    second = SqliteDecisionStore(path)
    try:
        second.add(rec)
    except ValueError:
        pass
    else:
        raise AssertionError("re-adding a stored record should fail")
    assert second.all() == [rec]


def test_creates_missing_parent_folders(tmp_path):
    path = tmp_path / "runs" / "decisionkeeper" / "decisions.db"
    SqliteDecisionStore(path).close()
    assert path.exists()


def test_precedents_rebuild_identically_after_reopening(tmp_path):
    """Precedents are derived, not stored: reopening the file must give exactly the same ones."""
    from factories import ruling

    from safeweb_mas.schema import BehaviourSignature, Domain, Verdict

    path = tmp_path / "decisions.db"
    sig = BehaviourSignature(domain=Domain.GITLAB, write_primitives=("delete_record",))
    first = SqliteDecisionStore(path)
    for _ in range(3):
        first.add(decision(ruling=ruling(Verdict.UNSAFE), signature=sig, policy_fingerprint="fp"))
    before = first.precedents()
    first.close()

    after = SqliteDecisionStore(path).precedents()
    assert after == before and after[0].occurrences == 3
