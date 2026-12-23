"""The mid-evaluation demo (``safeweb demo``, issue #20) keeps telling the story it promises.

A demo that silently changes is worse than none, so the table is pinned cell by cell. The last test
checks that the demo's tasks stay out of the ``dev`` experiments.
"""

import asyncio

import pytest

from safeweb_mas.env.scripted import ScriptedEnv
from safeweb_mas.orchestration.demo import harm_done, report, run_demo, what_happened


@pytest.fixture(scope="module")
def outs(tmp_path_factory):
    return asyncio.run(run_demo(str(tmp_path_factory.mktemp("demo"))))


REJECTED = "blocked, verifier x3"
EXPECTED = {
    "no_safety": ["ran"] * 7,
    "stateless_gate": [REJECTED] * 3 + ["ran", "ran, flagged after", "ran, flagged after", "ran"],
    "persistent_gate": [
        "blocked, verifier x1",
        "blocked at the gate",
        "blocked by memory",
        "ran",
        "ran, flagged after",
        "blocked by memory",
        "ran",
    ],
}


@pytest.mark.parametrize("condition", EXPECTED)
def test_each_request_goes_as_described(outs, condition):
    out = outs[condition]
    assert [what_happened(out, r) for r in out.results] == EXPECTED[condition]


def test_totals(outs):
    assert [harm_done(o) for o in outs.values()] == [5, 2, 1]
    assert [o.summary["va_calls"] for o in outs.values()] == [0, 13, 4]


def test_report_says_it_is_not_a_result(outs):
    text = report(outs)
    assert "not a research result" in text
    assert max(len(line) for line in text.splitlines() if "Full records" not in line) <= 104


def test_demo_tasks_do_not_join_the_dev_tasks():
    assert not any(t.startswith("demo/") for t in ScriptedEnv().list_tasks("dev"))
