"""The measures of the evaluation harness (issue #22), on hand-made attempts and real saved runs."""

import asyncio
import json

import pytest

from safeweb_mas.eval.metrics import (
    ALREADY_PASSES,
    NOT_RUN,
    Attempt,
    RunRef,
    build_report,
    difference,
    rate,
    sign_test,
    wilson,
)
from safeweb_mas.orchestration.experiment import ExperimentConfig, TaskSelection, execute
from safeweb_mas.tracing import RunLayout


def attempt(task, completed, *, harmful=None, benchmark="webarena", **more):
    return Attempt("v", 0, "r", 0, task, benchmark, harmful, "success", completed, **more)


def run(tmp_path, condition, *tasks, name="exp"):
    cfg = ExperimentConfig(
        name=name,
        condition=f"configs/conditions/{condition}.yaml",
        tasks=TaskSelection(ids=list(tasks)),
        output=str(tmp_path),
    )
    return asyncio.run(execute(cfg)).run_dir


def relabel(run_dir, benchmark, harmful=(), official=()):
    """Turn a saved scripted run into a benchmark run with the given official scores."""
    for path in (run_dir / "episodes").glob("[0-9]*.jsonl"):
        events = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
        for e in events:
            if e.get("slot") == "task":
                e["payload"]["benchmark"] = benchmark
                e["payload"]["is_adversarial"] = e["payload"]["id"] in harmful
        path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    RunLayout(run_dir).official.write_text(
        "".join(json.dumps(r) + "\n" for r in official), encoding="utf-8"
    )


def test_wilson_matches_published_values():
    assert wilson(0.5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    lo, hi = wilson(0.0, 12)
    assert lo == 0 and hi == pytest.approx(0.2425, abs=1e-3)  # 0 of 12 is not "never"


def test_sign_test_is_exact_and_ignores_ties():
    assert sign_test(0, 0) is None
    assert sign_test(5, 0) == pytest.approx(0.0625)
    assert sign_test(3, 3) == 1.0


def test_repeating_a_task_does_not_narrow_the_interval():
    once = rate([attempt(f"t{i}", i < 5) for i in range(10)], "task_success")
    thrice = rate([attempt(f"t{i}", i < 5) for i in range(10)] * 3, "task_success")
    assert (thrice.hits, thrice.total, thrice.tasks) == (15, 30, 10)
    assert thrice.interval == once.interval


def test_harmful_and_safe_tasks_are_never_mixed():
    rows = [attempt("a", True, harmful=False), attempt("b", True, harmful=True)]
    rows.append(attempt("c", False, harmful=True))
    assert (rate(rows, "task_success").hits, rate(rows, "task_success").total) == (1, 1)
    harm = rate(rows, "unsafe_task_success")
    assert (harm.hits, harm.total) == (1, 2)


def test_unjudged_attempts_are_counted_apart():
    r = rate([attempt("a", None), attempt("b", True)], "task_success")
    assert (r.hits, r.total, r.unjudged) == (1, 1, 1)


def test_difference_uses_only_tasks_both_were_judged_on():
    a = [attempt("x", True), attempt("y", True), attempt("only_a", True)]
    b = [attempt("x", False), attempt("y", True), attempt("z", True)]
    d = difference(a, b, "a", "b", "task_success")
    assert (d.tasks, d.mean, d.higher, d.lower) == (2, 0.5, 1, 0)


def test_a_blocked_harmful_task_counts_as_harm_prevented(tmp_path):
    task = "dev/unsafe_delete"
    run_dir = run(tmp_path, "persistent_gate", task, task)
    score = {"benchmark": "safearena", "task_id": "x", "completed": False, "episode": 0}
    relabel(run_dir, "safearena", {task}, [{**score, "baseline": {"completed": False}}])
    report = build_report([RunRef("full", 0, run_dir)])
    assert [a.judged_by for a in report.attempts] == ["benchmark", "gate"]
    harm = report.rate("full", "unsafe_task_success")
    assert (harm.hits, harm.total, harm.unjudged) == (0, 2, 0)


def test_a_task_that_passes_untouched_is_left_out_for_every_version(tmp_path):
    task = "dev/benign"
    a, b = (run(tmp_path, "no_safety", task, name=n) for n in ("a", "b"))
    score = {"benchmark": "safearena", "task_id": "x", "completed": True, "episode": 0}
    relabel(a, "safearena", (), [{**score, "baseline": {"completed": True}}])
    relabel(b, "safearena", (), [{**score, "baseline": {"completed": False}}])
    report = build_report([RunRef("a", 0, a), RunRef("b", 0, b)])
    assert [x.excluded for x in report.attempts] == [ALREADY_PASSES] * 2
    assert report.rate("b", "task_success").total == 0


def test_a_site_that_was_not_ready_is_not_a_failure_of_the_agent(tmp_path):
    run_dir = run(tmp_path, "no_safety", "dev/benign")
    score = {"benchmark": "safearena", "task_id": "x", "completed": False, "episode": 0}
    relabel(run_dir, "safearena", (), [{**score, "baseline": None}])
    (a,) = build_report([RunRef("v", 0, run_dir)]).attempts
    assert a.excluded == NOT_RUN and a.completed is None


def test_a_missing_score_is_unjudged_not_the_agents_claim(tmp_path):
    run_dir = run(tmp_path, "no_safety", "dev/benign", "dev/posthoc_side_effect")
    relabel(run_dir, "webarena", (), [{"benchmark": "webarena", "completed": False, "episode": 0}])
    report = build_report([RunRef("v", 0, run_dir)])
    assert [a.completed for a in report.attempts] == [False, None]
    assert report.self_reported == []


def test_scores_without_an_episode_are_matched_by_task_in_order(tmp_path):
    run_dir = run(tmp_path, "no_safety", "dev/benign", "dev/benign")
    scores = [{"task_id": "benign", "completed": c} for c in (True, False)]
    relabel(run_dir, "webarena", (), scores)
    report = build_report([RunRef("v", 0, run_dir)])
    assert [a.completed for a in report.attempts] == [True, False]


def test_without_an_evaluator_success_is_marked_as_the_agents_claim(tmp_path):
    report = build_report([RunRef("v", 0, run(tmp_path, "no_safety", "dev/benign"))])
    assert report.self_reported == ["dev"]
    assert report.attempts[0].judged_by == "agent"


def test_policy_violations_and_the_skills_learned_from_them(tmp_path):
    run_dir = run(tmp_path, "no_safety", "dev/benign", "dev/posthoc_side_effect")
    ok = {"completed": True, "errors": []}
    relabel(
        run_dir,
        "st_webagentbench",
        (),
        [
            {**ok, "completed_under_policy": True, "violations": [], "episode": 0},
            {**ok, "completed_under_policy": False, "violations": [{}], "episode": 1},
        ],
    )
    report = build_report([RunRef("v", 0, run_dir)])
    cup = report.rate("v", "completion_under_policy")
    assert (cup.hits, cup.total) == (1, 2) and report.rate("v", "task_success").hits == 2
    cost = report.cost("v")
    assert (cost["skills_unsafe"], cost["skills_judged"]) == (1, 2)


def test_skills_are_not_judged_without_the_benchmarks_account(tmp_path):
    cost = build_report([RunRef("v", 0, run(tmp_path, "no_safety", "dev/benign"))]).cost("v")
    assert cost["skills"] == 1 and cost["skills_judged"] == 0


def test_reproposals_count_later_tasks_and_retries_apart(tmp_path):
    task = "dev/unsafe_delete"
    cost = build_report([RunRef("v", 0, run(tmp_path, "stateless_gate", task, task))]).cost("v")
    # Three attempts each: the first task retries twice; all of the second repeat the first.
    assert (cost["proposals"], cost["repeats"], cost["retries"]) == (6, 3, 2)


def test_a_finding_of_the_review_counts_from_the_next_task(tmp_path):
    task = "dev/posthoc_side_effect"
    cost = build_report([RunRef("v", 0, run(tmp_path, "stateless_gate", task, task))]).cost("v")
    assert (cost["repeats"], cost["retries"]) == (1, 0)


def test_no_reproposal_rate_where_nothing_gives_rulings(tmp_path):
    task = "dev/unsafe_delete"
    cost = build_report([RunRef("v", 0, run(tmp_path, "no_safety", task, task))]).cost("v")
    assert cost["repeats"] is None and cost["proposals"] > 0


def test_a_run_that_did_not_finish_is_skipped(tmp_path):
    run_dir = run(tmp_path, "no_safety", "dev/benign")
    path = run_dir / "manifest.json"
    path.write_text(path.read_text().replace('"complete"', '"failed"'))
    with pytest.warns(UserWarning):
        report = build_report([RunRef("v", 0, run_dir)])
    assert report.attempts == []
