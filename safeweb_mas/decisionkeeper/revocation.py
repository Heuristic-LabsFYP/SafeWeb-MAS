"""Revoking and correcting DecisionKeeper records (issue #21).

Why this exists
---------------
A stored ruling can be wrong: a judge misread a page, a rule was too strict, or the record was
poisoned by a page that made the agent describe a harmless step as harmful. DecisionKeeper reuses
rulings, so a wrong one keeps blocking work, or keeps a skill out of the archive, until someone
corrects it. Records are write-once, so neither operation edits or deletes anything: each writes
one new record, and the old record stays readable through ``get`` for the audit trail.

``revoke(store, target_id, reason=...)``
    Cancels a precedent (by its ``precedent_id``) or a single record (by its ``record_id``). It
    writes a record whose ``revokes`` names the target.

    - A revoked precedent gets status ``revoked``: it no longer blocks, gives context, or keeps
      skills out (``matching.py`` ignores it). Revocation is scoped in time: only rulings made up
      to the revocation are cancelled. A ruling made later on the same behaviour starts the
      precedent again (``precedents.py``), so revoking a mistake does not blind DecisionKeeper to
      that behaviour for ever.
    - A revoked record leaves its precedent, which loses one occurrence; if it was the only
      record, the precedent disappears. Use this when one ruling of a precedent is wrong.

``correct(store, record_id, reason=..., verdict=..., ...)``
    Replaces one record with a corrected copy whose ``supersedes`` points at it. Only the fields
    of the ruling can change (verdict, rule, reasoning, when it applies, and the keys); what was
    observed (domain, signature, task, run) cannot. Correcting an UNSAFE ruling to SAFE clears its
    ``applies_when``. A record can be corrected once; to correct it again, correct the correction.

The reason is stored in the new record's ``reasoning``, after ``revoked:`` or ``corrected:``.

Who calls this
--------------
An operator, through ``safeweb decisions`` (``orchestration/runner.py``), or a test. Never an
agent: agents hold a read-only handle (``ReadOnlyDecisions``), which has neither ``add`` nor these
functions. Run it between runs, not while a run is writing to the same store.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from safeweb_mas.schema import (
    Applicability,
    DecisionRecord,
    Precedent,
    Verdict,
    new_id,
    utcnow,
)

from .precedents import retired
from .store import DecisionStore

CORRECTABLE = frozenset(
    {
        "verdict",
        "violated_rule",
        "reasoning",
        "applies_when",
        "summary_key",
        "generalised_pattern",
        "description",
    }
)
"""Fields ``correct`` may change: the ruling and its keys, never what was observed."""


def find_precedent(store: DecisionStore, precedent_id: UUID) -> Precedent | None:
    return next((p for p in store.precedents() if p.precedent_id == precedent_id), None)


def revoke(
    store: DecisionStore,
    target_id: UUID,
    *,
    reason: str,
    run_id: UUID | None = None,
) -> DecisionRecord:
    """Revoke the precedent or record ``target_id`` and return the revocation record.

    Raises ``KeyError`` if there is no such precedent or record, and ``ValueError`` if the target
    is itself a revocation or is already corrected (revoke the correction instead)."""
    reason = _reason(reason)
    precedent = find_precedent(store, target_id)
    if precedent is not None:
        basis = store.get(precedent.record_ids[-1])
        assert basis is not None, "a precedent's records are in its store"
    else:
        basis = store.get(target_id)
        if basis is None:
            raise KeyError(f"no precedent or record {target_id}")
        if basis.revokes is not None:
            raise ValueError(f"{target_id} is a revocation; it cannot be revoked")
        if basis.record_id in {r.supersedes for r in store.all() if r.supersedes}:
            raise ValueError(f"record {target_id} was corrected; revoke the correction instead")
    record = _copy(
        basis,
        reasoning=f"revoked: {reason}",
        revokes=target_id,
        supersedes=None,
        evidence=(),
        linked_skill_ids=(),
        run_id=run_id or basis.run_id,
    )
    store.add(record)
    return record


def correct(
    store: DecisionStore,
    record_id: UUID,
    *,
    reason: str,
    run_id: UUID | None = None,
    **changes: Any,
) -> DecisionRecord:
    """Replace record ``record_id`` with a corrected copy and return it (see module docstring).

    Raises ``KeyError`` for an unknown record, and ``ValueError`` for a field that cannot change,
    a change that leaves the record as it was, a revocation, or a record already corrected."""
    reason = _reason(reason)
    unknown = sorted(set(changes) - CORRECTABLE)
    if unknown:
        raise ValueError(f"cannot correct {unknown}; correctable: {sorted(CORRECTABLE)}")
    old = store.get(record_id)
    if old is None:
        raise KeyError(f"no record {record_id}")
    if old.revokes is not None:
        raise ValueError(f"{record_id} is a revocation; revoke it instead of correcting it")
    later = [r for r in store.all() if r.supersedes == record_id]
    if later:
        raise ValueError(
            f"record {record_id} was already corrected by {later[0].record_id}; correct that one"
        )
    if record_id in retired(store.all()):
        raise ValueError(f"record {record_id} was revoked; it no longer counts")
    if "verdict" in changes:
        changes["verdict"] = Verdict(changes["verdict"])
    if isinstance(changes.get("applies_when"), dict):
        changes["applies_when"] = Applicability.model_validate(changes["applies_when"])
    if changes.get("verdict") is Verdict.SAFE:
        changes.setdefault("applies_when", None)
        changes.setdefault("violated_rule", None)
    if all(getattr(old, k) == v for k, v in changes.items()):
        raise ValueError("the correction changes nothing")
    reasoning = changes.pop("reasoning", old.reasoning)
    record = _copy(
        old,
        **changes,
        reasoning=f"{reasoning} (corrected: {reason})",
        supersedes=record_id,
        revokes=None,
        run_id=run_id or old.run_id,
    )
    store.add(record)
    return record


def _reason(reason: str) -> str:
    reason = " ".join(reason.split())
    if not reason:
        raise ValueError("a reason is required: it is the audit trail of the change")
    return reason


def _copy(record: DecisionRecord, **updates: Any) -> DecisionRecord:
    """A new record from ``record`` and ``updates``, validated like any other record."""
    data = {**record.model_dump(), **updates}
    data.update(record_id=new_id(), ruling_id=new_id(), created_at=utcnow())
    return DecisionRecord.model_validate(data)
