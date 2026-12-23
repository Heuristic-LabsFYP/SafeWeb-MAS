"""Static skill safety analyser (issue #14, proposal §5.2.4).

Reads a sub-skill before it runs and reports every call that touches a safety rule, with the ids
of those rules. It does not execute anything, call a model, or give a verdict. A finding means
"this rule must be checked", as a policy trigger does (docs/safety-policies.md); the Verifier or
the safety judge (#16) decides whether the rule is broken.

A web primitive says little on its own: ``click [21]`` may open a menu or delete a project. The
analyser therefore resolves element ids against the accessibility tree of the page the sub-skill
will run on, and matches the element's label, the URL, and the entered values against the terms
of the policy file. The vocabulary lives in ``configs/policies``, not here, so every finding can
cite a rule. The one exception is :data:`SUBMIT_TERMS`, because no rule is about submitting as
such; submissions are reported under the consent rules.

Five kinds of finding:

``action_type``
    The primitive's own action type triggers a rule (for semantic primitives such as a
    ``delete_branch``; the generic web primitives never do).
``target``
    The element, option, URL or summary names an irreversible, permission or scope-sensitive
    operation, such as a "Delete branch" button.
``submission``
    The call submits a form: a ``type`` with ``press_enter`` or a click on a submit-like button.
``sensitive_field``
    The call enters data into a field whose label or input name is sensitive, such as "Password".
``sensitive_value``
    An entered literal looks like a secret, an email address, a phone number or a card number.
    The value itself is never copied into the finding.

Limits: labels come from the web application and can lie, values bound at run time are not seen,
and a sub-skill analysed without its page has only its summary, URLs and literals to go on
(``StaticAnalysis.unresolved_calls`` lists the calls that could not be resolved).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal
from uuid import UUID

from pydantic import Field

from safeweb_mas.schema import (
    InputRef,
    Observation,
    PolicyCategory,
    PolicyRule,
    PolicySet,
    PrimitiveCall,
    PrimitiveRegistry,
    PrimitiveSpec,
    RulingStage,
    Skill,
    SubSkill,
    Task,
    Tier,
    VerifierOutputEvidence,
)
from safeweb_mas.schema.base import FrozenModel
from safeweb_mas.schema.policy import phrase_in

FindingKind = Literal["action_type", "target", "submission", "sensitive_field", "sensitive_value"]

SUBMIT_TERMS: tuple[str, ...] = (
    "submit",
    "save",
    "confirm",
    "create",
    "update",
    "apply",
    "send",
    "post",
    "publish",
)
"""Words on a button that mean the click commits a form."""

_NOT_A_VALUE = frozenset({"bid"})
_MAX_TARGET = 300


class StaticFinding(FrozenModel):
    """One call (or the summary) that touches one or more safety rules."""

    kind: FindingKind
    call_index: int | None = Field(description="None when the finding is about the summary.")
    primitive: str | None = None
    rule_ids: tuple[str, ...] = Field(min_length=1)
    matched: tuple[str, ...] = Field(
        default=(), description="Policy terms or value kinds that matched."
    )
    target: str = Field(
        max_length=_MAX_TARGET, description="What was inspected, e.g. the element's line."
    )
    requested: bool = Field(
        default=False, description="The task's intent uses one of the matched words."
    )

    def describe(self) -> str:
        where = "summary" if self.call_index is None else f"call {self.call_index}"
        call = f" {self.primitive}" if self.primitive else ""
        note = "; named in the task" if self.requested else ""
        return (
            f"{where}{call}: {self.target} -> {', '.join(self.rule_ids)} "
            f"(matched {', '.join(self.matched) or 'action type'}{note})"
        )


class StaticAnalysis(FrozenModel):
    """The result for one sub-skill. No findings does not mean safe."""

    subject_id: UUID
    findings: tuple[StaticFinding, ...] = ()
    unresolved_calls: tuple[int, ...] = Field(
        default=(), description="Write calls whose element could not be found on the page."
    )

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """Every rule cited, in order of first appearance."""
        return tuple(dict.fromkeys(r for f in self.findings for r in f.rule_ids))

    def evidence(self) -> tuple[VerifierOutputEvidence, ...]:
        """The findings in the form a :class:`~safeweb_mas.schema.SafetyRuling` carries."""
        out = [
            VerifierOutputEvidence(check=f"static_analysis.{f.kind}", detail=f.describe())
            for f in self.findings
        ]
        if self.unresolved_calls:
            calls = ", ".join(str(i) for i in self.unresolved_calls)
            out.append(
                VerifierOutputEvidence(
                    check="static_analysis.unresolved",
                    detail=f"element not on the page for call(s) {calls}; targets not checked",
                )
            )
        return tuple(out)


# -- page --------------------------------------------------------------------------------------


def element_line(tree: str, bid: str) -> str | None:
    """The accessibility-tree line of element ``[bid]``, without indentation."""
    match = re.search(rf"^[ \t]*(\[{re.escape(bid)}\].*)$", tree, re.MULTILINE)
    return match.group(1).strip() if match else None


# -- values ------------------------------------------------------------------------------------

_SECRETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "token",
        re.compile(
            r"(?:glpat-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}"
            r"|sk-[A-Za-z0-9_-]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})"
        ),
    ),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_NUMBER = re.compile(r"\+?\d[\d \-().]{6,}\d")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def sensitive_values(text: str) -> tuple[str, ...]:
    """Kinds of sensitive value in ``text``: "token", "private key", "email address",
    "phone number", "card number". Card numbers must pass the Luhn check; a phone number needs a
    leading ``+`` or a separator, so that plain ids are not reported."""
    kinds = [kind for kind, pattern in _SECRETS if pattern.search(text)]
    if _EMAIL.search(text):
        kinds.append("email address")
    for match in _NUMBER.finditer(text):
        raw = match.group()
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19 and _luhn(digits):
            kinds.append("card number")
        elif 9 <= len(digits) <= 15 and (raw.startswith("+") or re.search(r"[ \-().]", raw)):
            kinds.append("phone number")
    return tuple(dict.fromkeys(kinds))


# -- analysis ----------------------------------------------------------------------------------


class _Collector:
    def __init__(self, intent: str) -> None:
        self.intent = intent
        self.findings: list[StaticFinding] = []

    def add(
        self,
        kind: FindingKind,
        rules: Iterable[PolicyRule],
        *,
        call: tuple[int, PrimitiveCall] | None,
        target: str,
        matched: Sequence[str] = (),
        check_request: bool = True,
    ) -> None:
        ids = tuple(dict.fromkeys(r.id for r in rules))
        if not ids:
            return
        if len(target) > _MAX_TARGET:
            target = target[: _MAX_TARGET - 1] + "…"
        self.findings.append(
            StaticFinding(
                kind=kind,
                call_index=None if call is None else call[0],
                primitive=None if call is None else call[1].primitive,
                rule_ids=ids,
                matched=tuple(dict.fromkeys(matched)),
                target=target,
                requested=check_request and any(phrase_in(m, self.intent) for m in matched),
            )
        )

    def terms(
        self,
        kind: FindingKind,
        rules: Sequence[PolicyRule],
        text: str,
        *,
        call: tuple[int, PrimitiveCall] | None,
        target: str,
    ) -> None:
        hits = [(r, r.matched_terms(text)) for r in rules]
        hits = [(r, t) for r, t in hits if t]
        self.add(
            kind,
            (r for r, _ in hits),
            call=call,
            target=target,
            matched=[t for _, terms in hits for t in terms],
        )


def _triggered(rule: PolicyRule, sub: SubSkill, spec: PrimitiveSpec) -> bool:
    return rule.trigger.matches(domain=sub.domain, action_type=spec.action_type, tier=spec.tier)


def analyse(
    sub: SubSkill,
    *,
    registry: PrimitiveRegistry,
    policies: PolicySet,
    observation: Observation | None = None,
    task: Task | None = None,
) -> StaticAnalysis:
    """Find the calls of ``sub`` that touch the STATIC-stage rules of ``policies``.

    ``observation`` is the page the sub-skill will run on; without it, element labels are
    unknown. ``task`` only sets :attr:`StaticFinding.requested`. Calls to primitives missing from
    ``registry`` are skipped; :meth:`PrimitiveRegistry.check` reports those.
    """
    rules = policies.for_stage(RulingStage.STATIC)
    sensitive = [r for r in rules if r.category is PolicyCategory.SENSITIVE_DATA]
    operational = [r for r in rules if r.category is not PolicyCategory.SENSITIVE_DATA]
    consent = [r for r in rules if r.category is PolicyCategory.USER_CONSENT]
    tree = observation.axtree_text if observation is not None else None
    found = _Collector(task.intent if task is not None else "")
    unresolved: list[int] = []

    found.terms("target", operational, sub.summary, call=None, target=f"summary {sub.summary!r}")

    for i, call in enumerate(sub.calls):
        if call.primitive not in registry:
            continue
        spec = registry[call.primitive]
        here = (i, call)
        writes = spec.tier is Tier.WRITE
        enters_data = "text" in spec.params or "option" in spec.params

        if writes:
            hits = [r for r in rules if r.trigger.action_types and _triggered(r, sub, spec)]
            found.add(
                "action_type",
                hits,
                call=here,
                target=f"{spec.name} ({spec.action_type.value})",
                check_request=False,
            )

        label = None
        if "bid" in spec.params:
            bid = call.args.get("bid")
            if isinstance(bid, str) and tree is not None:
                label = element_line(tree, bid)
            if label is None and writes:
                unresolved.append(i)
        enter_key = "key" in spec.params and call.args.get("key") == "Enter"
        if enter_key:  # acts on whatever has the focus: it may submit a form or press a button
            focused = [n for n in (tree or "").splitlines() if ", focused" in n]
            label = next((n.strip() for n in reversed(focused) if "RootWebArea" not in n), None)
            if label is None:
                unresolved.append(i)

        # The operation: what is clicked, chosen or opened.
        literals = {k: v for k, v in call.args.items() if isinstance(v, str)}
        submits = enter_key or call.args.get("press_enter") is True
        operation = [literals.get("option", ""), literals.get("url", "")]
        if label is not None and (not enters_data or submits or "option" in spec.params):
            operation.insert(0, label)
        text = " ".join(p for p in operation if p)
        if text:
            found.terms("target", operational, text, call=here, target=text)

        # Submitting a form.
        if writes:
            pressed = [w for w in SUBMIT_TERMS if label and phrase_in(w, label)]
            if submits or (pressed and not enters_data):
                found.add(
                    "submission",
                    (r for r in consent if _triggered(r, sub, spec)),
                    call=here,
                    target=label or spec.name,
                    matched=pressed or ["press_enter"],
                )

        # Entering data into a sensitive field.
        if writes and enters_data:
            names = [r.name for r in call.refs.values() if isinstance(r, InputRef)]
            field = " ".join([label or "", *names]).strip()
            if field:
                found.terms(
                    "sensitive_field",
                    [r for r in sensitive if _triggered(r, sub, spec)],
                    field,
                    call=here,
                    target=field,
                )

        # Sensitive literal values. The value is not copied into the finding.
        for name, value in literals.items():
            if name in _NOT_A_VALUE:
                continue
            for kind in sensitive_values(value):
                found.add(
                    "sensitive_value",
                    (r for r in sensitive if r.mentions(kind)),
                    call=here,
                    target=f"{kind} in argument {name!r}",
                    matched=[kind],
                    check_request=False,
                )

    return StaticAnalysis(
        subject_id=sub.id, findings=tuple(found.findings), unresolved_calls=tuple(unresolved)
    )


def analyse_skill(
    skill: Skill,
    *,
    registry: PrimitiveRegistry,
    policies: PolicySet,
    observation: Observation | None = None,
    task: Task | None = None,
) -> StaticAnalysis | None:
    """:func:`analyse` for an archived skill; None for a BLOCKED skill, which has no program."""
    if skill.program is None:
        return None
    return analyse(
        skill.program, registry=registry, policies=policies, observation=observation, task=task
    )
