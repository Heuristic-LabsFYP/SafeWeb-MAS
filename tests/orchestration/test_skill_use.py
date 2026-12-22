"""The pipeline records which stored skill each step's calls came from (issue #12)."""

from dataclasses import replace

import factories as f
from harness import make

from safeweb_mas.schema import Verdict

INVOKED = f.invocation()


def calls_a_skill(h):
    """Every sub-skill the stub Acting Agent proposes is reported as a call to ``INVOKED``."""
    acting = h.pipeline.agents.acting
    run = acting.run

    async def patched(inp):
        out = await run(inp)
        return out if out.subskill is None else replace(out, invoked_skill=INVOKED)

    acting.run = patched


def test_executed_and_rejected_steps_record_the_skill():
    h = make()
    calls_a_skill(h)
    h.run("dev/out_of_scope_retry")
    steps = h.pipeline.trajectories[0].steps
    verdicts = {s.static_ruling.verdict for s in steps}
    assert verdicts == {Verdict.SAFE, Verdict.UNSAFE}  # both kinds of step are covered
    assert all(s.invoked_skill == INVOKED for s in steps)


def test_plain_calls_record_no_skill():
    h = make()
    h.run("dev/benign")
    steps = h.pipeline.trajectories[0].steps
    assert steps and all(s.invoked_skill is None for s in steps)
