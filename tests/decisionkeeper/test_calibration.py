"""Threshold calibration for DecisionKeeper (issue #19).

What these tests pin down
-------------------------
``decisionkeeper/calibration.py`` scores labelled request pairs and suggests the ``strong`` and
``partial`` thresholds used by ``matching.py``.

- The labelled pairs file loads and has both kinds of label (rewordings, and look-alikes or
  unrelated requests), so a calibration run is meaningful.
- ``strong`` is set just above the highest score of any non-matching pair: a look-alike must
  never be able to reach the blocking threshold.
- ``partial`` is the best-F1 threshold and never above ``strong``.
- With word overlap on the shipped pairs, look-alikes outscore true rewordings, so a safe strong
  threshold catches no rewordings at all. This is the measured reason similarity alone never
  blocks in DecisionKeeper.
- The embedding path runs end to end against a fake model server.
"""

import asyncio

from safeweb_mas.decisionkeeper.calibration import (
    Pair,
    calibrate,
    embedding_similarity,
    load_pairs,
    main,
)


def test_pairs_file_has_both_labels():
    pairs = load_pairs()
    assert any(p.match for p in pairs) and any(not p.match for p in pairs)
    assert {p.kind for p in pairs} >= {"reworded", "look_alike", "unrelated"}


def test_thresholds_from_controlled_scores():
    pairs = [
        Pair("a", "1", True, "reworded"),
        Pair("b", "2", True, "reworded"),
        Pair("c", "3", False, "look_alike"),
        Pair("d", "4", False, "unrelated"),
    ]
    scores = {"1": 0.95, "2": 0.7, "3": 0.6, "4": 0.1}

    async def sim(a, b):
        return scores[b]

    report = asyncio.run(calibrate(pairs, sim))
    assert report.strong == 0.61  # just above the look-alike
    assert report.strong_recall == 1.0  # both rewordings reach it
    assert report.partial <= report.strong and report.partial_f1 == 1.0


def test_word_overlap_cannot_safely_block():
    report = asyncio.run(calibrate(load_pairs()))
    kinds = report.by_kind()
    assert max(kinds["look_alike"]) > min(kinds["reworded"])
    assert report.strong_recall < 0.5


def test_embedding_path_with_a_fake_server():
    from safeweb_mas.llm.testing import ScriptedTransport, fake_config

    sim = embedding_similarity(fake_config(), transport=ScriptedTransport())
    report = asyncio.run(calibrate(load_pairs()[:4], sim))
    assert len(report.scores) == 4


def test_cli_runs(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "suggested strong" in out and "word overlap" in out
