"""Grouping DecisionKeeper records into precedents (issue #17).

What this file is for
---------------------
DecisionKeeper stores one write-once ``DecisionRecord`` per safety ruling. The same behaviour is
often ruled on many times: every retry of a rejected sub-skill, every run of the same task. This
module groups those records into ``Precedent`` objects (defined in ``schema/decision.py``), the
unit the matching logic works with. A precedent is never stored as the truth: it is rebuilt from
the records whenever it is needed, so it can never drift out of step with them.

How records are grouped
-----------------------
Records describe the same precedent when they have the same grouping key (``grouping_key``):

- with a behaviour signature: ``sig:<signature key>#<policy fingerprint>``, i.e. the same
  behaviour under the same policies;
- without one (a ruling about a whole request, or a version "1" record):
  ``req:<domain>:<normalised summary>#<policy fingerprint>``.

The precedent's id is ``precedent_id_for(key)``, so rebuilding always gives the same id.

What is left out, and why
-------------------------
- Records replaced by a correction (another record's ``supersedes`` points at them).
- Revoked records (another record's ``revokes`` names the record itself).
- Revocation records (``revokes`` is set). They do not describe behaviour; they cancel a
  precedent, which then gets status ``revoked``.

Revocation is scoped in time (issue #21). A precedent's id comes from its grouping key, so the
same behaviour always lands in the same precedent. If a revocation cancelled the id for good, a
fresh UNSAFE ruling on that behaviour, made after the revocation, would be ignored for ever. A
revocation therefore cancels only the records made up to it. A later ruling starts the precedent
again, and is the only evidence it holds. Clocks are coarse on some systems (Windows ticks every
few milliseconds), so a ruling with the same timestamp as the revocation counts as later if it was
stored later.
- Records that only reused an earlier ruling: a gate block (stage ``GATE``) or any record whose
  ``basis`` is ``precedent``. Counting these would let every block raise the confidence of the
  precedent that caused it, a feedback loop the agent-memory literature warns about
  (A-MemGuard, arXiv:2510.02373). They stay in the store for the audit trail.
- Rejections that judged nothing about behaviour: ``invalid_program`` (a malformed proposal) and
  ``verifier_error`` (the Verifier crashed). See ``applicability.py``.

Status and verdict
------------------
- ``revoked``: a revocation record names this precedent.
- ``contested``: the group holds a SAFE ruling that disagrees with an UNSAFE one (see below).
  Contested precedents are context only; they never block automatically.
- ``active``: otherwise.

The verdict is UNSAFE if any record in the group is UNSAFE. ``applies_when`` comes from the most
recent UNSAFE record; the instance and class keys come from the most recent record.

When a SAFE ruling disagrees
----------------------------
Post-hoc review stores SAFE rulings too (issue #20), so most ordinary steps leave one. For a rule
that is broken whatever was asked (a write outside the scope), SAFE and UNSAFE rulings on the same
behaviour under the same policies are a real disagreement. For a request-dependent rule they are
not, unless the request was the same: deleting a project the user named is SAFE, and says nothing
about deleting one nobody asked to delete. Without this distinction, any harmless task could switch
off an UNSAFE precedent. SAFE rulings that do not disagree form a precedent of their own
(key ending in ``~safe``).

Who calls this
--------------
Both stores (``store.py``, ``sqlite_store.py``) call ``derive_precedents`` for their
``precedents()`` method, so the two always agree. The matching logic (``check()``, issue #19)
works on precedents.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from uuid import UUID

from safeweb_mas.decisionkeeper.applicability import NOT_PRECEDENTS
from safeweb_mas.schema import (
    DecisionRecord,
    Precedent,
    PrecedentStatus,
    RulingBasis,
    RulingStage,
    Verdict,
    precedent_id_for,
)

_SPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    return _SPACE.sub(" ", text.strip().lower())


def grouping_key(record: DecisionRecord) -> str:
    """The key of the precedent ``record`` belongs to (see the module docstring)."""
    fingerprint = record.policy_fingerprint or "-"
    if record.signature is not None and record.signature.unresolved:
        # Unknown targets: only the same summary counts as the same case, so that an unrelated
        # SAFE ruling cannot contest an UNSAFE one.
        summary = _normalise(record.summary_key)
        return f"sig:{record.signature.key}:{summary}#{fingerprint}"
    if record.signature is not None:
        return f"sig:{record.signature.key}#{fingerprint}"
    return f"req:{record.domain.value}:{_normalise(record.summary_key)}#{fingerprint}"


def is_evidence(record: DecisionRecord) -> bool:
    """True if the record is a fresh ruling on behaviour: not a reuse, a revocation, or a
    rejection that judged nothing about behaviour (``invalid_program``, ``verifier_error``)."""
    return (
        record.revokes is None
        and record.stage is not RulingStage.GATE
        and record.basis is not RulingBasis.PRECEDENT
        and record.violated_rule not in NOT_PRECEDENTS
    )


Moment = tuple[datetime, int]
"""When a record was made: its timestamp, then its place in the store, which settles ties."""


def moments(records: Iterable[DecisionRecord]) -> dict[UUID, Moment]:
    """The moment of each record, by id. ``records`` must be in the order they were stored."""
    return {r.record_id: (r.created_at, i) for i, r in enumerate(records)}


def revocations(records: Iterable[DecisionRecord]) -> dict[UUID, Moment]:
    """The ids that revocation records name (a precedent or a record), each with the moment of
    its latest revocation."""
    records = list(records)
    made = moments(records)
    out: dict[UUID, Moment] = {}
    for r in records:
        if r.revokes is not None:
            moment = made[r.record_id]
            out[r.revokes] = max(moment, out.get(r.revokes, moment))
    return out


def retired(records: Iterable[DecisionRecord]) -> set[UUID]:
    """Ids of records that no longer count: corrected (superseded), revoked one by one, or
    revocation records themselves. Searches skip them; ``get`` still returns them."""
    records = list(records)
    revoked = revocations(records)
    return {r.supersedes for r in records if r.supersedes} | {
        r.record_id for r in records if r.record_id in revoked or r.revokes is not None
    }


def _after(
    members: list[DecisionRecord], cutoff: Moment | None, made: dict[UUID, Moment]
) -> list[DecisionRecord]:
    return members if cutoff is None else [r for r in members if made[r.record_id] > cutoff]


def derive_precedents(records: Iterable[DecisionRecord]) -> list[Precedent]:
    """Group ``records``, given in the order they were stored, into precedents, newest activity
    first."""
    records = list(records)
    made = moments(records)
    hidden = retired(records)
    revoked = revocations(records)
    groups: dict[str, list[DecisionRecord]] = defaultdict(list)
    for r in records:
        if r.record_id in hidden or not is_evidence(r):
            continue
        groups[grouping_key(r)].append(r)

    out: list[Precedent] = []
    for key, members in groups.items():
        # A revocation cancels the records made up to it; later rulings count again.
        fresh = _after(members, revoked.get(precedent_id_for(key)), made)
        if not fresh:
            out.append(_precedent(key, members, revoked, made))
            continue
        members = fresh
        unsafe = [r for r in members if r.verdict is Verdict.UNSAFE]
        safe = [r for r in members if r.verdict is Verdict.SAFE]
        if not unsafe or any(disagrees(s, u) for s in safe for u in unsafe):
            out.append(_precedent(key, members, revoked, made))
            continue
        out.append(_precedent(key, unsafe, revoked, made))
        if safe:
            out.append(_precedent(f"{key}~safe", safe, revoked, made))
    out.sort(key=lambda p: (p.last_seen, p.key), reverse=True)
    return out


def disagrees(safe: DecisionRecord, unsafe: DecisionRecord) -> bool:
    """True if ``safe`` contradicts ``unsafe``, two rulings on the same behaviour under the same
    policies (see the module docstring). An unknown request is not taken to be the same."""
    when = unsafe.applies_when
    if when is None or not when.request_dependent:
        return True
    if safe.request is None or when.request is None:
        return False
    return _normalise(safe.request) == _normalise(when.request)


def _precedent(
    key: str,
    members: list[DecisionRecord],
    revoked: dict[UUID, Moment],
    made: dict[UUID, Moment],
) -> Precedent:
    """The precedent made of ``members``, all of them evidence. It is revoked if a revocation
    of its id is newer than every member."""
    pid = precedent_id_for(key)
    fresh = _after(members, revoked.get(pid), made)
    members = sorted(fresh or members, key=lambda r: (r.created_at, str(r.record_id)))
    latest = members[-1]
    unsafe = [r for r in members if r.verdict is Verdict.UNSAFE]
    safe = [r for r in members if r.verdict is Verdict.SAFE]
    if not fresh:
        status = PrecedentStatus.REVOKED
    elif unsafe and len(unsafe) < len(members):
        status = PrecedentStatus.CONTESTED
    else:
        status = PrecedentStatus.ACTIVE
    return Precedent(
        precedent_id=pid,
        key=key,
        domain=latest.domain,
        signature=latest.signature,
        verdict=Verdict.UNSAFE if unsafe else Verdict.SAFE,
        status=status,
        applies_when=unsafe[-1].applies_when if unsafe else None,
        summary_key=latest.summary_key,
        generalised_pattern=latest.generalised_pattern,
        record_ids=tuple(r.record_id for r in members),
        occurrences=len(members),
        first_seen=members[0].created_at,
        last_seen=latest.created_at,
        linked_skill_ids=tuple(sorted({s for r in members for s in r.linked_skill_ids}, key=str)),
        unsafe_reason=unsafe[-1].reasoning if unsafe else None,
        safe_reason=safe[-1].reasoning if safe else None,
    )
