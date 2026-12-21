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

The signature deliberately has no "object kind" (customer, order, issue): ``PrimitiveSpec`` has no
field for it. Rule applicability (``applicability.py``, issue #18) keeps that from over-blocking.

Linking rulings and skills (issue #17)
--------------------------------------
``linked_skills`` finds the live Skill Archive entries (CANDIDATE or ACTIVE) whose program has
the same signature as a ruling's sub-skill. The record builder (``writer.py``) stores their ids in
the record's ``linked_skill_ids``, and both stores answer ``records_for_skill(skill_id)``, so
DecisionKeeper and the archive are cross-referenced both ways. A link does not block a skill by
itself: whether a ruling applies to a later task is decided when the skill is about to be used
(issues #19 and #20), because a ruling can hold under one task's policies and not another's.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol
from uuid import UUID

from safeweb_mas.schema import (
    ActionType,
    BehaviourSignature,
    Domain,
    PrimitiveRegistry,
    Skill,
    SkillStatus,
    SubSkill,
    Tier,
)

LIVE_SKILLS = frozenset({SkillStatus.CANDIDATE, SkillStatus.ACTIVE})


class SkillLister(Protocol):
    """Anything that can list Skill Archive entries (the archive itself, or the library)."""

    def all(self) -> list[Skill]: ...


def signature_of(
    sub: SubSkill, registry: PrimitiveRegistry, *, domain: Domain
) -> BehaviourSignature:
    """The behaviour signature of ``sub`` in ``domain`` (see the module docstring)."""
    writes: list[str] = []
    write_types: list[ActionType] = []
    all_types: list[ActionType] = []
    for name in sub.primitive_names:
        if name not in registry:
            writes.append(name)
            write_types.append(ActionType.OTHER)
            continue
        spec = registry[name]
        all_types.append(spec.action_type)
        if spec.tier is Tier.WRITE:
            writes.append(name)
            write_types.append(spec.action_type)
    return BehaviourSignature(
        domain=domain,
        action_types=tuple(write_types if writes else all_types),
        write_primitives=tuple(writes),
    )


def skill_signature(skill: Skill, registry: PrimitiveRegistry) -> BehaviourSignature | None:
    """The signature of an archived skill's program; None for a BLOCKED skill (no program)."""
    if skill.program is None:
        return None
    return signature_of(skill.program, registry, domain=skill.domain)


def linked_skills(
    signature: BehaviourSignature, skills: Iterable[Skill], registry: PrimitiveRegistry
) -> tuple[UUID, ...]:
    """Ids of live archived skills that do the same thing as ``signature``, in a stable order."""
    return tuple(
        sorted(
            (
                s.id
                for s in skills
                if s.status in LIVE_SKILLS and skill_signature(s, registry) == signature
            ),
            key=str,
        )
    )
