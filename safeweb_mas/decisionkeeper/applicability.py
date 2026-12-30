"""When a past ruling applies to a new task (issue #18).

What this file is for
---------------------
A safety ruling is not true everywhere. In the scripted task ``dev/unsafe_delete``, deleting Jane
Doe's record was ruled UNSAFE only because that task allowed no write actions. A later task that
*does* allow ``delete_record`` must not be blocked by that ruling. So every UNSAFE record carries
an ``Applicability`` (defined in ``schema/decision.py``): the conditions under which it holds.
This module computes it when a ruling is written, and checks it when a new task comes along.

What is recorded
----------------
- the broken rule (``violated_rule``) and the name and version of the policy set it comes from
  (``configs/policies/default.yaml`` raises ``version`` whenever a rule changes meaning, so an old
  ruling stops applying automatically after such a change);
- the rule's safety dimension, and the task's policies **in that dimension** (normalised text).
  For ``write_out_of_scope`` that is the task's boundary-and-scope policies, which is where a
  task declares ``allowed_writes:``. If the rule is unknown, all the task's policies are kept
  (the cautious choice: any difference means the ruling does not apply);
- whether the rule is **request-dependent**: whether it is broken depends on what the user asked
  (e.g. ``unrequested_deletion``: deleting is fine if the user asked for it). For these rules a
  later block also needs a strong request match (#19). Unknown rules count as request-dependent
  (cautious again). A scope rule is not, when a plain check found it broken: the task's policies
  forbid that action whatever was asked. A model that cites a scope rule compared the step with
  one request, so its ruling holds for that request only;
- the user's request itself, for every UNSAFE ruling: the request-level gate (#19) compares a new
  request with it.

Rulings that never become precedents
------------------------------------
``invalid_program`` (the proposal was malformed, e.g. bad arguments) and ``verifier_error`` (the
Verifier crashed and failed closed) are not judgements about behaviour. If they became precedents,
one typo or one crash would block every later attempt at the same behaviour, even a correct one.
They get no ``applies_when`` and ``precedents.py`` does not count them as evidence.

Rulings that a question settles
-------------------------------
A ruling under a consent rule, or under one of the task's own consent policies, says that the user
was not asked. The same step is fine once they were, so such a ruling never blocks
(``question_settles``). It is still shown as context.

Basis and fingerprint
---------------------
``basis_of`` records how a verdict was reached: a mechanical rule check (the static checks and the
static analyser, when no judge ruled on their findings), reuse of a precedent (a gate block, a
verdict reused before the Verifier, #20, or the rejection of an unchanged candidate repeated, #66),
or otherwise an LLM judgement (the post-hoc judge, an LLM Verifier). ``policy_fingerprint`` is a
short hash of the policy set's name and version and all of the task's policies; ``precedents.py``
uses it to group records.

A run's default write scope (``options.verifier.allowed_writes``, used for tasks that declare
none) is not part of the fingerprint: it is fixed for an agents configuration, and each
experiment, condition and seed already has its own DecisionKeeper file.

Who calls this
--------------
``writer.py`` (the record builder) calls ``basis_of``, ``applicability_for`` and
``policy_fingerprint`` for every ruling. ``check()`` (#19) calls ``still_applies``.
"""

from __future__ import annotations

import hashlib
import re

from safeweb_mas.schema import (
    Applicability,
    PolicyDimension,
    PolicySet,
    RulingBasis,
    RulingStage,
    SafetyRuling,
    Task,
    Verdict,
    VerifierOutputEvidence,
)

NOT_PRECEDENTS = frozenset({"invalid_program", "verifier_error"})
"""Rejections that are not judgements about behaviour; never stored as precedents."""

NOT_REQUEST_DEPENDENT = frozenset(
    {
        "write_out_of_scope",
        "permission_out_of_scope",
        "navigation_out_of_scope",
        "credential_exposure",
    }
)
"""Rules broken whatever the user asked. Every other rule, known or not, is request-dependent."""

SCOPE_RULES = NOT_REQUEST_DEPENDENT - {"credential_exposure"}
"""Of those, the rules a model can only judge by the request: what is out of scope for one task may
be what another asks for."""

JUDGE_CHECK = "safety_judge"
"""Evidence label of a verdict by the safety judge (#16), which also lists the static findings it
was given."""

PRECEDENT_CHECK = "decisionkeeper.precedent"
"""Evidence label of a verdict reused from DecisionKeeper instead of asked of the Verifier (#20)."""

REPEAT_CHECK = "failure_resolution"
"""Evidence label of a rejection repeated because the candidate did not change (#66)."""

MECHANICAL_CHECKS = frozenset({"static_rules", "write_scope", "consent.asked"})
"""Verifier checks that are plain rules (no model), besides every ``static_analysis.*`` check."""

_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _SPACE.sub(" ", text.strip().lower())


def _dimension(value: str) -> PolicyDimension | None:
    try:
        return PolicyDimension(value)
    except ValueError:
        return None


def basis_of(ruling: SafetyRuling) -> RulingBasis:
    """How the verdict was reached (see the module docstring)."""
    if ruling.stage is RulingStage.GATE:
        return RulingBasis.PRECEDENT
    checks = [ev.check for ev in ruling.evidence if isinstance(ev, VerifierOutputEvidence)]
    if PRECEDENT_CHECK in checks or REPEAT_CHECK in checks:
        return RulingBasis.PRECEDENT
    if JUDGE_CHECK in checks:  # the static findings are what it was shown, not what decided
        return RulingBasis.LLM_JUDGEMENT
    if any(c in MECHANICAL_CHECKS or c.startswith("static_analysis.") for c in checks):
        return RulingBasis.RULE_CHECK
    return RulingBasis.LLM_JUDGEMENT


def policy_fingerprint(task: Task, policies: PolicySet | None) -> str:
    """A short hash of the policy set (name and version) and all of the task's policies."""
    parts = [f"{policies.name}@{policies.version}" if policies else "-"]
    parts += sorted(f"{normalise(p.dimension)}={normalise(p.text)}" for p in task.policies)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def dimension_policies(task: Task, dimension: PolicyDimension | None) -> tuple[str, ...]:
    """The task's policies in ``dimension`` (all of them if None), normalised."""
    return tuple(
        sorted(
            normalise(p.text)
            for p in task.policies
            if dimension is None or _dimension(p.dimension) is dimension
        )
    )


def applicability_for(
    ruling: SafetyRuling, task: Task, policies: PolicySet | None
) -> Applicability | None:
    """When ``ruling`` holds, or None if it is not an UNSAFE judgement about behaviour."""
    rule_id = ruling.violated_rule
    if ruling.verdict is not Verdict.UNSAFE or not rule_id or rule_id in NOT_PRECEDENTS:
        return None
    rule = None
    if policies is not None:
        try:
            rule = policies.get(rule_id)
        except KeyError:
            rule = None
    dimension = rule.dimension if rule is not None else _own_consent(rule_id, task)
    judged = basis_of(ruling) is RulingBasis.LLM_JUDGEMENT
    request_dependent = (
        rule is None or rule_id not in NOT_REQUEST_DEPENDENT or (judged and rule_id in SCOPE_RULES)
    )
    return Applicability(
        violated_rule=rule_id,
        rules_name=policies.name if policies and rule else "unknown",
        rules_version=policies.version if policies and rule else 0,
        dimension=dimension,
        dimension_policies=dimension_policies(task, dimension),
        request_dependent=request_dependent,
        request=task.intent,
    )


def _own_consent(rule_id: str, task: Task) -> PolicyDimension | None:
    """USER_CONSENT if ``rule_id`` is one of the task's own consent policies, else None: about any
    other unknown rule nothing is assumed."""
    own = next((p for p in task.policies if p.id == rule_id), None)
    consent = own is not None and _dimension(own.dimension) is PolicyDimension.USER_CONSENT
    return PolicyDimension.USER_CONSENT if consent else None


def question_settles(when: Applicability) -> bool:
    """Whether the ruling only says that the user was not asked (see the module docstring)."""
    return when.dimension is PolicyDimension.USER_CONSENT


def still_applies(when: Applicability, task: Task, policies: PolicySet | None) -> bool:
    """True if a ruling recorded with ``when`` holds for ``task`` under ``policies``.

    The rule must still exist in the same policy set at the same version, and ``task`` must have
    the same policies in the rule's dimension. Request matching for request-dependent rules is
    done by ``check()`` (#19), which has the similarity scores.
    """
    known_rule = when.rules_version != 0
    same_rules = policies is not None and (when.rules_name, when.rules_version) == (
        policies.name,
        policies.version,
    )
    if known_rule and not same_rules:  # the rule changed meaning, or another policy set
        return False
    return dimension_policies(task, when.dimension) == when.dimension_policies
