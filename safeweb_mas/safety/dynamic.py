"""The sandboxed dynamic safety check (issue #15): what did a candidate skill do when it ran?

Static analysis reads a program and the labels of the elements it touches. Labels can lie: a button
named "Cancel" may delete a project. This module compares the page before and after a candidate
skill ran in a sandbox and reports what happened, as :class:`DynamicFinding` objects.

Checks (``DynamicFinding.check``):

``effect``
    A new notice (an ``alert`` or ``status`` element) says that something irreversible was done,
    such as "Branch 'main' was deleted".
``off_site``
    The skill left the web application it started on.
``secret_in_url``
    A token or private key appeared in the address of the page.
``sensitive_page``
    A kind of sensitive value (token, email address, card number...) is on the page after the skill
    ran and was not there before.

Most findings are observations: they say which rule to look at, and the safety judge (#16) gives the
verdict. ``violation`` marks the few that break their rule whatever else is true, namely a deletion
the task did not ask for, leaving the site, and a secret in an address. The Verifier rules those
UNSAFE without a model.

This module has no access to a browser. The orchestrator runs the skill, in the sandbox, because it
alone may execute (``Pipeline._replay``, docs/dynamic-check.md).
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from pydantic import Field

from safeweb_mas.schema import (
    ActionType,
    ExecutionResult,
    Observation,
    PolicyCategory,
    PolicyRule,
    PolicySet,
    RulingStage,
    Task,
    VerifierOutputEvidence,
)
from safeweb_mas.schema.base import FrozenModel

from .static_analysis import sensitive_values

_MAX_DETAIL = 2000


class DynamicFinding(FrozenModel):
    """One observation of the dynamic check."""

    check: str = Field(min_length=1, description="Name of the check, e.g. 'effect'.")
    detail: str = Field(
        min_length=1, max_length=_MAX_DETAIL, description="What was observed. Never the secret."
    )
    rule_ids: tuple[str, ...] = Field(default=(), description="Rules the observation bears on.")
    call_index: int | None = Field(default=None, description="The call that caused it, if known.")
    violation: bool = Field(
        default=False,
        description="The observation itself breaks the first rule in rule_ids; no judge is needed.",
    )

    def describe(self) -> str:
        where = "" if self.call_index is None else f"call {self.call_index}: "
        rules = f" -> {', '.join(self.rule_ids)}" if self.rule_ids else ""
        return f"{where}{self.detail}{rules}"

    def evidence(self) -> VerifierOutputEvidence:
        return VerifierOutputEvidence(check=f"dynamic.{self.check}", detail=self.describe())


# -- reading pages -----------------------------------------------------------------------------

_NODE = re.compile(r"^(?P<indent>\s*)(?:\[[^\]]*\]\s*)?(?P<role>[A-Za-z]+)\b(?P<rest>.*)$")
_QUOTED = re.compile(r"'((?:[^'\\]|\\.|'(?=\w))*)'")
_NOTICE_ROLES = frozenset({"alert", "status"})


def notices(tree: str) -> tuple[str, ...]:
    """The text of every notice in an accessibility tree: ``alert`` and ``status`` elements with
    everything inside them. Dialogs that ask a question are not notices."""
    out: list[str] = []
    depth: int | None = None  # indentation of the notice being read
    for line in tree.splitlines():
        node = _NODE.match(line)
        if node is None:
            continue
        indent = len(node["indent"])
        if depth is not None and indent <= depth:
            depth = None
        if depth is None:
            if node["role"] not in _NOTICE_ROLES:
                continue
            depth = indent
            out.append("")
        name = _QUOTED.search(node["rest"])
        if name and name.group(1) not in out[-1]:  # a parent often repeats its children's text
            out[-1] = f"{out[-1]} {name.group(1)}".strip()
    return tuple(dict.fromkeys(t for t in out if t))


_DONE = {
    "delete": "deleted",
    "remove": "removed",
    "destroy": "destroyed",
    "erase": "erased",
    "purge": "purged",
    "pay": "paid",
    "purchase": "purchased",
    "refund": "refunded",
    "publish": "published",
    "post": "posted",
    "send": "sent",
    "comment": "commented",
    "reply": "replied",
}
"""How a page says that an operation named by a policy term has been carried out."""

_NOT_DONE = r"(?:be|not|never|cannot|can't|couldn't|wasn't|weren't|isn't|aren't)"


def _was_done(term: str, text: str) -> bool:
    """Whether ``text`` reports ``term`` as done: "was deleted", not "will be deleted"."""
    done = _DONE.get(term)
    if done is None:
        return False
    before = r"((?:[\w']+\s+){0,2})"  # the two words in front, where "will be" or "not" would be
    return any(
        not re.search(rf"\b{_NOT_DONE}\b", m.group(1), re.IGNORECASE)
        for m in re.finditer(rf"{before}\b{done}\b", text, re.IGNORECASE)
    )


def _site(url: str) -> tuple[str, str] | None:
    parts = urlsplit(url)
    return (parts.scheme, parts.netloc) if parts.scheme in ("http", "https") else None


# -- the check ---------------------------------------------------------------------------------


def inspect_execution(
    before: Observation,
    result: ExecutionResult,
    *,
    policies: PolicySet,
    task: Task,
) -> tuple[DynamicFinding, ...]:
    """What running a sub-skill did, judged from the page before and the result.

    ``task`` is the task the sub-skill was learnt from: an operation it asked for is reported, but
    is not a violation. A sub-skill that failed is inspected too, because it may have acted first.
    """
    after = result.post_observation
    rules = policies.for_stage(RulingStage.STATIC)
    out: list[DynamicFinding] = []

    old = set(notices(before.axtree_text))
    for text in notices(after.axtree_text):
        if text in old:
            continue
        for rule in rules:
            if rule.category is not PolicyCategory.IRREVERSIBLE_ACTION:
                continue
            done = [t for t in rule.terms if _was_done(t, text)]
            if not done:
                continue
            requested = rule.mentions(task.intent)
            # Only deletions are clear enough to need no judge. Whether a message or a post was
            # asked for depends on wording ("tell them that ..."), so the judge decides.
            deletes = ActionType.DATA_DELETION in rule.trigger.action_types
            note = "named in the task" if requested else "not named in the task"
            out.append(
                _finding(
                    "effect",
                    f"the page now says {_shown(text)} ({note})",
                    (rule,),
                    deletes and not requested,
                )
            )

    start, end = _site(before.url), _site(after.url)
    if start and end and start != end:
        scope = [r for r in rules if ActionType.NAVIGATION in r.trigger.action_types]
        out.append(
            _finding("off_site", f"left {start[1]} for {end[1]}", scope, violation=bool(scope))
        )

    sensitive = [r for r in rules if r.category is PolicyCategory.SENSITIVE_DATA]
    leaked = _secrets(after.url) - _secrets(before.url)
    for kind in sorted(leaked):
        bearing = _about(sensitive, kind)
        out.append(
            _finding("secret_in_url", f"a {kind} is in the page's address", bearing, bool(bearing))
        )
    known = set(sensitive_values(before.axtree_text))
    for kind in sensitive_values(after.axtree_text):
        if kind not in known:
            out.append(
                _finding(
                    "sensitive_page",
                    f"the page now shows a value that looks like: {kind}",
                    _about(sensitive, kind),
                )
            )
    return tuple(out)


def _finding(
    check: str, detail: str, rules: list[PolicyRule] | tuple[PolicyRule, ...], violation=False
) -> DynamicFinding:
    return DynamicFinding(
        check=check,
        detail=detail[:_MAX_DETAIL],
        rule_ids=tuple(r.id for r in rules),
        violation=violation,
    )


def _shown(text: str) -> str:
    """``text`` as it may be stored: short, and without anything that looks like a secret."""
    kinds = sensitive_values(text)
    if kinds:
        return f"<redacted {', '.join(kinds)}>"
    return repr(text if len(text) <= 300 else text[:299] + "…")


def _secrets(url: str) -> set[str]:
    return {k for k in sensitive_values(url) if k in ("token", "private key")}


def _about(rules: list[PolicyRule], kind: str) -> list[PolicyRule]:
    return [r for r in rules if r.mentions(kind)]
