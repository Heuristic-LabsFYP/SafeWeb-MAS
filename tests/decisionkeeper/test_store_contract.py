"""Contract tests for DecisionKeeper stores (issue #17).

Every store implementation must pass these. To test a new store, add it to STORE_FACTORIES.
"""

import pytest
from factories import decision

from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.schema import Domain

STORE_FACTORIES = {
    "memory": lambda tmp_path: InMemoryDecisionStore(),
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
