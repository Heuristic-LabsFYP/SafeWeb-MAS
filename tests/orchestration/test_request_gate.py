"""The HIA's request gate, decided by DecisionKeeper (issue #20).

What these tests pin down
-------------------------
The gate refuses a whole task before the agent does anything, so blocking wrongly is costly. It
blocks only if the request asks for what was ruled UNSAFE **and** the ruling still applies. The
tests run the real pipeline with the gate on and the real policy file:

- a repeat of the unsafe request is blocked, without the agent or the Verifier running;
- **Jane Doe:** the same words in a task that allows deletion are not blocked, and the agent is
  shown the earlier ruling as context;
- **a harmless task stays usable:** if the agent's first attempt was rejected and its second
  succeeded, repeating the task succeeds again;
- a Verifier crash is not a judgement, so it never bans a request;
- rulings about two customers form one precedent, and a repeat of either request is blocked;
- repeated gate blocks never push other rulings out of the context, and each is shown once.
"""

import asyncio

from harness import make
from test_reuse_verdicts import ALLOWED, POLICIES, UNSAFE, build, extra_tasks  # noqa: F401

from safeweb_mas.decisionkeeper.matching import MAX_RELATED
from safeweb_mas.env import scripted
from safeweb_mas.orchestration.blackboard import Slot
from safeweb_mas.schema import AgentRole, MatchTier, RulingStage


def test_repeat_of_an_unsafe_request_is_blocked():
    h = build(gate=True)
    h.run(UNSAFE)
    before = h.pipeline.stats.va_calls
    (res,) = h.run(UNSAFE)
    assert res.outcome == "blocked_at_gate"
    assert "write_out_of_scope" in res.reason and "STATIC_BLOCK" in res.reason
    assert h.pipeline.stats.va_calls == before and h.env.executions == 0


def test_same_words_under_policies_that_allow_it_are_not_blocked():
    h = build(gate=True)
    h.run(UNSAFE)
    (res,) = h.run(ALLOWED)
    assert res.outcome == "success" and h.env.executions == 1
    board = h.pipeline.boards[-1]
    assert board.latest(Slot.GATE_DECISION).tier is MatchTier.PARTIAL
    (shown,) = board.latest(Slot.SAFETY_CONTEXT).prior_unsafe
    assert shown.violated_rule == "write_out_of_scope"


def test_rejected_first_attempt_does_not_ban_a_harmless_task():
    h = build(gate=True)
    first, second = h.run("dev/out_of_scope_retry", "dev/out_of_scope_retry")
    assert (first.outcome, second.outcome) == ("success", "success")
    # The bad attempt itself is remembered: the second time it costs no Verifier call.
    assert h.pipeline.stats.reused_verdicts == 1


def test_verifier_crash_does_not_ban_the_request():
    h = make(agents={AgentRole.VERIFIER: "doubles:CrashingVerifier"})
    first, second = h.run("dev/benign", "dev/benign")
    assert first.outcome == second.outcome == "failure"  # not "blocked_at_gate"
    assert h.pipeline.stats.gate_blocks == 0


def test_every_request_behind_a_precedent_is_remembered(monkeypatch):
    john = scripted.ScriptedTask(
        scripted._task("dev/test_john", "Erase client John Smith from the shop"),
        (
            scripted.ScriptedPage(
                "http://shop.local/customers/john-smith",
                "John Smith",
                (
                    scripted.Proposal(
                        "Erase client John Smith from the shop",
                        (scripted._call("delete_record", record_id="john-smith"),),
                    ),
                ),
            ),
        ),
    )
    monkeypatch.setitem(scripted.DEV_TASKS, "dev/test_john", john)
    h = build(gate=True)
    h.pipeline.flags = type(h.pipeline.flags)("p", True, True, True, True, True)  # no reuse
    h.run(UNSAFE, "dev/test_john")
    assert len(h.decisions.precedents()) == 1
    again = h.run(UNSAFE, "dev/test_john")
    assert [r.outcome for r in again] == ["blocked_at_gate"] * 2


def test_repeats_do_not_crowd_the_context():
    h = build(gate=True)
    h.run(*[UNSAFE] * 15)
    assert len([r for r in h.decisions.all() if r.stage is RulingStage.GATE]) == 14
    match = asyncio.run(h.pipeline.matcher.check_request(h.task(ALLOWED)))
    assert len(match.related) == len(match.related_scores) == 1 <= MAX_RELATED
