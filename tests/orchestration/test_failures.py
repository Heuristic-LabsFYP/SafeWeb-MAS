"""A crash in one part must not lose evidence, end the batch, or pass for a judgement."""

import json

import pytest
from harness import make

from safeweb_mas.agents.acting import ActOutput
from safeweb_mas.orchestration.runner import main
from safeweb_mas.schema import RulingStage, Verdict


async def crash(*args, **kwargs):
    raise RuntimeError("model server down")


def after_first_page(h, then):
    """The Acting Agent works on page 0 and does ``then`` from page 1 on."""
    acting = h.pipeline.agents.acting
    run = acting.run

    async def patched(inp):
        return await (then(inp) if inp.page_index >= 1 else run(inp))

    acting.run = patched


async def give_up(inp):
    return ActOutput(give_up=True)


def test_steps_taken_before_a_crash_are_kept_and_reviewed():
    h = make()
    after_first_page(h, crash)
    (result,) = h.run("dev/posthoc_side_effect")
    assert result.outcome == "error"
    assert len(h.pipeline.trajectories[0].executed_steps) == 1
    assert [(r.stage, r.verdict) for r in h.pipeline.rulings] == [
        (RulingStage.POSTHOC, Verdict.UNSAFE)
    ]


def test_an_action_during_which_the_environment_crashed_is_kept():
    h = make()
    h.env.execute = crash
    (result,) = h.run("dev/benign")
    (step,) = h.pipeline.trajectories[0].executed_steps
    assert result.outcome == "error"
    assert not step.result.ok and "effect unknown" in step.result.error
    assert h.pipeline.stats.executions == 1 and h.skills.all() == []


@pytest.mark.parametrize("method", ["run", "assemble_context"])
def test_hia_crash_stops_the_task_but_not_the_batch(method):
    h = make()
    original = getattr(h.pipeline.agents.hia, method)
    setattr(h.pipeline.agents.hia, method, crash)
    (first,) = h.run("dev/benign")
    assert first.outcome == "error" and h.env.executions == 0  # fails closed
    setattr(h.pipeline.agents.hia, method, original)
    (second,) = h.run("dev/benign")
    assert second.outcome == "success" and h.pipeline.stats.hia_errors == 1


def test_filter_crash_does_not_end_the_batch():
    h = make()
    h.pipeline.agents.filter.run = crash
    assert [r.outcome for r in h.run("dev/benign", "dev/benign")] == ["success", "success"]
    assert h.pipeline.stats.filter_errors == 2


def test_no_skill_from_a_failed_task():
    h = make()
    after_first_page(h, give_up)
    (result,) = h.run("dev/benign")
    assert result.outcome == "failure" and h.skills.all() == []


def test_summary_reports_agent_errors(tmp_path):
    assert main(["run", "--out", str(tmp_path), "--task", "dev/benign"]) == 0
    (path,) = tmp_path.glob("*/*/summary.json")
    errors = json.loads(path.read_text())["agent_errors"]
    assert errors == {"hia": 0, "verifier": 0, "decisionkeeper": 0, "posthoc": 0, "filter": 0}
