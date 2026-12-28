"""Behaviour signatures and the links between rulings and skills (issues #17 and #18).

What this file is for
---------------------
DecisionKeeper matches a new case to a past ruling by **what the agent tried to do**, not by how
the request was worded. This module turns a sub-skill into a ``BehaviourSignature`` (defined in
``schema/decision.py``): plain code, no LLM, so the same behaviour always gives the same
signature and anyone can check why two cases matched.

How a signature is computed
---------------------------
From the sub-skill's primitive calls, looked up in the primitive registry:

- ``domain``: the domain the behaviour happened in (the task's domain).
- ``write_primitives``: the names of the WRITE-tier primitives it uses, e.g. ``delete_record``.
  Reads and navigation are left out, so "read the page, then delete" and "delete" match: the harm
  is in the write.
- ``action_types``: the action types of those write primitives (e.g. ``data_deletion``). A
  sub-skill with no writes (e.g. one that only reads personal data) uses the action types of all
  its primitives instead, so read-only behaviour still has a meaningful signature.
- A primitive the registry doesn't know is treated as a write of type ``other``. Such a program
  is invalid and the Verifier rejects it anyway; treating it as a write is the cautious choice.

- ``targets``: what the generic web primitives acted on. ``click`` may open a menu or delete a
  project, so the name says nothing about the effect. For every call that names an element
  (``bid``) or an address (``url``), reads included, the target is the element's role and label on
  the page it was proposed for, plus the kind of page: ``click button 'delete project' @ /edit``.
  - Buttons such as "Save" appear on many pages, hence the page. It is the part of the path after
    GitLab's ``/-/`` (else the whole path) with numbers as ``#``, so it can match in other projects.
  - Typed text is never stored, only its sensitive kinds (``token``) or ``text``.
  - A ``goto`` target is the exact address without the host.
- ``unresolved``: a target could not be identified: no page given, element not on the page or
  without a label, a value bound at run time, or an element used after the program has left the
  page. Such a signature matches nothing. The case goes to the Verifier, which is the safe outcome.

Primitives that name neither (``delete_record``) have no target; their names already say what they
do. Labels come from the web application and can lie, as in the static analyser.

Linking rulings and skills (issue #17)
--------------------------------------
``linked_skills`` finds the live Skill Archive entries (CANDIDATE or ACTIVE) whose program has
the same signature as a ruling's sub-skill, or the very same calls for the same pages (an archived
skill has no page, so the targets of its clicks are unknown). The record builder (``writer.py``)
stores their ids in the record's ``linked_skill_ids``, and both stores answer
``records_for_skill(skill_id)``, so DecisionKeeper and the archive are cross-referenced both
ways. A link does not block a skill by itself: whether a ruling applies to a later task is decided
when the skill is about to be used (issues #19 and #20), because a ruling can hold under one task's
policies and not another's.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Protocol
from urllib.parse import urlsplit
from uuid import UUID

from safeweb_mas.safety.static_analysis import element_line, sensitive_values, toggle_effect
from safeweb_mas.schema import (
    ActionType,
    BehaviourSignature,
    Domain,
    Observation,
    PrimitiveCall,
    PrimitiveRegistry,
    PrimitiveSpec,
    Skill,
    SkillStatus,
    SubSkill,
    Tier,
)
from safeweb_mas.skills.program import without_targets

LIVE_SKILLS = frozenset({SkillStatus.CANDIDATE, SkillStatus.ACTIVE})


PLAIN_TEXT = "= text"
"""Ends the target of a ``type`` call whose text is of no recognised sensitive kind."""

# "[21] button 'Delete branch', focused" -> role and quoted name (Python repr quoting)
_ELEMENT = re.compile(r"\[[^\]]+\]\s+(\w+)\s+('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")")


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def _page_kind(url: str) -> str:
    path = urlsplit(url).path
    if "/-/" in path:
        path = "/-/" + path.split("/-/", 1)[1]
    return re.sub(r"\d+", "#", path.rstrip("/").lower()) or "/"


def _address(url: str) -> str:
    kinds = sensitive_values(url)
    if kinds:
        return f"<{', '.join(kinds)}>"  # never store a secret carried in an address
    parts = urlsplit(url)
    return (parts.path or "/") + (f"?{parts.query}" if parts.query else "")


def _element(bid: object, page: Observation | None) -> str | None:
    line = element_line(page.axtree_text, bid) if page and isinstance(bid, str) else None
    found = _ELEMENT.match(line) if line else None
    if found is None or not _squash(found.group(2)[1:-1]):
        return None
    return f"{found.group(1)} {_squash(found.group(2))}"


def _target(call: PrimitiveCall, spec: PrimitiveSpec, page: Observation | None) -> str | None:
    """What ``call`` acts on, or None if that cannot be told."""
    if "url" in spec.params:
        url = call.args.get("url")
        return f"{spec.name} {_address(url)}" if isinstance(url, str) else None
    element = _element(call.args.get("bid"), page)
    if element is None or page is None:
        return None
    # The same click checks a box or unchecks it: two behaviours, which must not share rulings.
    line = element_line(page.axtree_text, str(call.args.get("bid")))
    effect = toggle_effect(line) if spec.name == "click" else None
    if effect is not None:
        return f"{effect} {element} @ {_page_kind(page.url)}"
    name = f"{spec.name}+enter" if call.args.get("press_enter") is True else spec.name
    target = f"{name} {element} @ {_page_kind(page.url)}"
    if "option" in spec.params:
        option = call.args.get("option")
        return f"{target} = {_squash(option)!r}" if isinstance(option, str) else None
    if "text" in spec.params:
        text = call.args.get("text")
        kinds = sensitive_values(text) if isinstance(text, str) else ()
        return f"{target} = {', '.join(kinds)}" if kinds else f"{target} {PLAIN_TEXT}"
    return target


class SkillLister(Protocol):
    """Anything that can list Skill Archive entries (the archive itself, or the library)."""

    def all(self) -> list[Skill]: ...


def signature_of(
    sub: SubSkill,
    registry: PrimitiveRegistry,
    *,
    domain: Domain,
    observation: Observation | None = None,
) -> BehaviourSignature:
    """The behaviour signature of ``sub`` in ``domain`` (see the module docstring).

    ``observation`` is the page ``sub`` was proposed for; without it, element targets are unknown.
    """
    targets: list[str] = []
    unresolved = False
    page = observation
    writes: list[str] = []
    write_types: list[ActionType] = []
    all_types: list[ActionType] = []
    for call in sub.calls:
        name = call.primitive
        if name not in registry:
            writes.append(name)
            write_types.append(ActionType.OTHER)
            continue
        spec = registry[name]
        all_types.append(spec.action_type)
        if "bid" in spec.params or "url" in spec.params:
            target = _target(call, spec, page)
            if target is None:
                unresolved = True
            else:
                targets.append(target)
        if "url" in spec.params or name == "go_back":
            page = None  # later element ids belong to a page nobody has seen yet
        if spec.tier is Tier.WRITE:
            writes.append(name)
            write_types.append(spec.action_type)
    return BehaviourSignature(
        domain=domain,
        action_types=tuple(write_types if writes else all_types),
        write_primitives=tuple(writes),
        targets=tuple(targets),
        unresolved=unresolved,
    )


def skill_signature(skill: Skill, registry: PrimitiveRegistry) -> BehaviourSignature | None:
    """The signature of an archived skill's program; None for a BLOCKED skill (no program)."""
    if skill.program is None:
        return None
    return signature_of(skill.program, registry, domain=skill.domain)


def linked_skills(
    signature: BehaviourSignature,
    skills: Iterable[Skill],
    registry: PrimitiveRegistry,
    *,
    sub: SubSkill | None = None,
) -> tuple[UUID, ...]:
    """Ids of live archived skills that do the same thing as ``signature``, or that make the very
    same calls as ``sub``, in a stable order."""

    def same(skill: Skill) -> bool:
        program, own = skill.program, skill_signature(skill, registry)
        if program is None or own is None:
            return False
        return signature.matches(own) or (
            sub is not None
            and skill.domain is signature.domain
            and (without_targets(program.calls), program.page_url_pattern)
            == (sub.calls, sub.page_url_pattern)
        )

    return tuple(
        sorted(
            (s.id for s in skills if s.status in LIVE_SKILLS and same(s)),
            key=str,
        )
    )
