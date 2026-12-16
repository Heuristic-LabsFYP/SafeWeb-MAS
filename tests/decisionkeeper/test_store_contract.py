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

Behaviour specific to one store (for example, SQLite surviving a reopen) is tested in that store's
own file, such as ``test_sqlite_store.py``.
"""

import pytest
from factories import decision

from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.schema import Domain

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
