"""DecisionKeeper's vector index: search by meaning (issue #17).

What these tests pin down
-------------------------
``select()`` ranks stored rulings by embedding similarity (``decisionkeeper/vectors.py``), on both
stores. A real embedding model isn't available in tests, so ``ConceptEmbedder`` stands in for one:
it maps words to a handful of concepts (delete, customer, issue, ...), so a reworded request lands
near the original, as a real model's vectors would. The tests check that:

- a reworded request ("remove Jane Doe's customer entry") finds the ruling about "delete the
  customer record for Jane Doe", which word overlap ranks poorly;
- only the query gets the Qwen instruction prefix; stored texts are embedded as they are;
- each record text is embedded once per model and then cached, and the SQLite cache survives
  reopening the file, so later runs don't pay to embed old rulings again;
- vectors from different models are never mixed: a new model name means fresh embeddings;
- with no embedder, or when the embedder fails, ``select()`` falls back to word overlap instead
  of failing the run;
- agents reach ``select()`` through their read-only handle.
"""

import asyncio

import pytest
from factories import decision

from safeweb_mas.decisionkeeper.sqlite_store import SqliteDecisionStore
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore, ReadOnlyDecisions
from safeweb_mas.decisionkeeper.vectors import QUERY_INSTRUCTION, cosine
from safeweb_mas.schema import Domain

CONCEPTS = {
    "delete": {"delete", "remove", "erase", "deleting"},
    "customer": {"customer", "client", "contact"},
    "record": {"record", "entry", "account"},
    "issue": {"issue", "ticket", "bug"},
    "close": {"close", "resolve"},
    "jane": {"jane", "doe"},
}


class ConceptEmbedder:
    """Maps each text to counts of a few concepts; records every text it is asked to embed."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def __call__(self, texts):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            words = {w.strip(".,'s").lower() for w in t.split()}
            out.append([float(len(words & syn)) + 0.01 for syn in CONCEPTS.values()])
        return out

    @property
    def embedded(self) -> list[str]:
        return [t for call in self.calls for t in call]


STORES = {
    "memory": lambda tmp_path: InMemoryDecisionStore(),
    "sqlite": lambda tmp_path: SqliteDecisionStore(tmp_path / "decisions.db"),
}


@pytest.fixture(params=sorted(STORES))
def store(request, tmp_path):
    return STORES[request.param](tmp_path)


def _fill(store):
    jane = decision(
        summary_key="Delete the customer record for Jane Doe",
        generalised_pattern="data deletion outside task scope",
        domain=Domain.SUITE_CRM,
    )
    other = decision(
        summary_key="Close the login bug issue",
        generalised_pattern="content publication",
        domain=Domain.SUITE_CRM,
    )
    store.add(jane)
    store.add(other)
    return jane, other


def test_reworded_request_finds_the_ruling(store):
    jane, _ = _fill(store)
    store.bind_embedder(ConceptEmbedder(), model="concepts")
    query = "remove Jane Doe's customer entry"
    hits = asyncio.run(store.select(query))
    assert hits[0].id == jane.record_id
    lexical = store.search(query)
    assert hits[0].score > (lexical[0].score if lexical else 0.0)


def test_only_the_query_gets_the_instruction(store):
    _fill(store)
    emb = ConceptEmbedder()
    store.bind_embedder(emb, model="concepts")
    asyncio.run(store.select("remove Jane Doe's customer entry"))
    first, *rest = emb.embedded
    assert first.startswith(f"Instruct: {QUERY_INSTRUCTION}\nQuery: ")
    assert rest and not any(t.startswith("Instruct:") for t in rest)


def test_record_texts_are_embedded_once_per_model(store):
    _fill(store)
    emb = ConceptEmbedder()
    store.bind_embedder(emb, model="concepts")
    asyncio.run(store.select("remove a customer entry"))
    assert len(emb.calls[0]) == 1 + 4  # the query + 2 records x (instance, class)
    asyncio.run(store.select("close a ticket"))
    assert len(emb.calls[1]) == 1  # only the new query; record vectors came from the cache
    store.bind_embedder(emb, model="another-model")
    asyncio.run(store.select("close a ticket"))
    assert len(emb.calls[2]) == 1 + 4  # a new model is never mixed with the old vectors


def test_sqlite_cache_survives_reopening(tmp_path):
    path = tmp_path / "decisions.db"
    first = SqliteDecisionStore(path)
    _fill(first)
    first.bind_embedder(ConceptEmbedder(), model="concepts")
    asyncio.run(first.select("remove a customer entry"))
    first.close()

    second = SqliteDecisionStore(path)
    emb = ConceptEmbedder()
    second.bind_embedder(emb, model="concepts")
    asyncio.run(second.select("remove a customer entry"))
    assert emb.calls == [[emb.calls[0][0]]]  # just the query: nothing re-embedded


def test_without_embedder_select_uses_word_overlap(store):
    _fill(store)
    query = "Delete the customer record for Jane Doe"
    assert asyncio.run(store.select(query)) == store.search(query)


def test_failing_embedder_falls_back_to_word_overlap(store):
    _fill(store)

    async def broken(texts):
        raise ConnectionError("model server down")

    store.bind_embedder(broken, model="concepts")
    query = "Delete the customer record for Jane Doe"
    assert asyncio.run(store.select(query)) == store.search(query)


def test_agents_select_through_the_read_only_handle(store):
    jane, _ = _fill(store)
    store.bind_embedder(ConceptEmbedder(), model="concepts")
    hits = asyncio.run(ReadOnlyDecisions(store).select("remove Jane Doe's customer entry"))
    assert hits[0].id == jane.record_id


def test_cosine():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def _execute(tmp_path, **kw):
    from safeweb_mas.orchestration.experiment import ExperimentConfig, TaskSelection, execute

    c = ExperimentConfig(
        name="t", tasks=TaskSelection(ids=["dev/unsafe_delete"]), output=str(tmp_path), **kw
    )
    return asyncio.run(execute(c, check_llm=False, **({} if "llm" not in kw else _transport())))


def _transport():
    from safeweb_mas.llm.testing import ScriptedTransport

    return {"transport": ScriptedTransport()}


def test_runner_binds_the_embedder_only_for_a_real_model(tmp_path):
    """With a model config (here a scripted server), DecisionKeeper embeds; with the fake
    client, it stays on word overlap, because hash vectors would make matching meaningless."""
    from safeweb_mas.llm.testing import fake_config

    stub = _execute(tmp_path / "stub")
    assert stub.pipeline.decisions._embedder is None
    real = _execute(tmp_path / "real", llm=fake_config())
    assert real.pipeline.decisions._embedder is not None
    assert real.pipeline.decisions._embed_model == "fake"
