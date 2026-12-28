"""The skill library (issue #10): a persistent, versioned Skill Archive with selection by meaning.

* **Storage.** Every change is appended to a JSON-lines log (``path``), and the library rebuilds
  its state by replaying that log. ``path=None`` keeps everything in memory. The log is
  append-only, so the history of every skill can be audited.
* **Lifecycle.** ``CANDIDATE → ACTIVE → SUPERSEDED``, with ``REJECTED`` reachable from CANDIDATE
  and ACTIVE. A candidate becomes ACTIVE once ``min_support`` distinct successful trajectories have
  produced the same program, or when :meth:`SkillLibrary.promote` is called. With
  ``require_verification`` it must also have passed functional verification (#11). A new version
  names its predecessor in ``parent_id``, and that predecessor is SUPERSEDED when the new version
  becomes ACTIVE. A new version needs only ``min_support_versions`` trajectories, because its
  lineage already earned support. Only ACTIVE skills are ever retrieved.
* **Duplicates.** A skill whose program matches a live entry is not stored again. Its trajectory
  is counted as support for that entry, so repeated induction strengthens one skill instead of
  filling the archive with copies. This holds for new versions too.
* **Use.** Each step in which the Acting Agent called a skill is logged with how it went (#12).
  Refinement reads these records to find skills that fail in use.
* **Selection.** :meth:`SkillLibrary.select` ranks ACTIVE skills by the cosine similarity between
  the query's embedding and each skill's summary. It can filter by domain and by page URL. Without
  an embedder it falls back to lexical overlap. :meth:`SkillLibrary.search` is the synchronous,
  lexical form kept for the existing interface.
"""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from uuid import UUID

from safeweb_mas.decisionkeeper.store import jaccard
from safeweb_mas.schema import (
    Domain,
    RetrievalHit,
    Skill,
    SkillStatus,
    SkillVerification,
    VerificationStatus,
)
from safeweb_mas.skills.archive import (
    LIVE,
    SkillUse,
    UseOutcome,
    blocked_copy,
    lineage,
    newest_live,
    with_records,
)

Embedder = Callable[[Sequence[str]], Awaitable[list[list[float]]]]

TRANSITIONS: dict[SkillStatus, frozenset[SkillStatus]] = {
    SkillStatus.CANDIDATE: frozenset(
        {SkillStatus.ACTIVE, SkillStatus.REJECTED, SkillStatus.BLOCKED}
    ),
    SkillStatus.ACTIVE: frozenset(
        {SkillStatus.SUPERSEDED, SkillStatus.REJECTED, SkillStatus.BLOCKED}
    ),
}
"""Allowed status changes. Every other change is refused."""


def fingerprint(skill: Skill) -> str | None:
    """What makes two skills the same: domain, page pattern, inputs and calls. Not the wording.

    An element is compared by its name where the skill has one. Its id differs between pages, so
    the same step learned in two projects would otherwise count as two skills."""
    if skill.program is None:
        return None
    body = skill.program.model_dump(mode="json", exclude={"id", "summary"})
    for call in body["calls"]:
        if call.get("target"):
            call["args"].pop("bid", None)
            call["target"]["name"] = " ".join(call["target"]["name"].lower().split())
    return json.dumps(body, sort_keys=True)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SkillLibrary:
    """A :class:`~safeweb_mas.skills.archive.SkillArchive` with lifecycle and selection."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        min_support: int = 2,
        min_support_versions: int = 1,
        min_score: float = 0.35,
        require_verification: bool = False,
        embedder: Embedder | None = None,
    ) -> None:
        if min_support < 1 or min_support_versions < 1:
            raise ValueError("min_support and min_support_versions must be at least 1")
        self.path = Path(path) if path is not None else None
        self.min_support = min_support
        self.min_support_versions = min_support_versions
        self.min_score = min_score
        self.require_verification = require_verification
        self._embedder = embedder
        self._skills: dict[UUID, Skill] = {}
        self._support: dict[UUID, set[UUID]] = {}
        self._reasons: dict[UUID, str] = {}
        self._uses: dict[UUID, dict[tuple[UUID, int], SkillUse]] = {}
        self._vectors: dict[UUID, list[float]] = {}
        self._replaying = False
        if self.path is not None and self.path.exists():
            self._replay(self.path)

    def bind_embedder(self, embedder: Embedder) -> None:
        """Use ``embedder`` for :meth:`select`. The orchestrator binds the run's embedding model."""
        self._embedder = embedder

    # -- the SkillArchive interface ---------------------------------------------------------------

    def add(self, skill: Skill) -> None:
        if skill.id in self._skills:
            raise ValueError(f"skill {skill.id} already archived")
        if skill.status is SkillStatus.ACTIVE and not self._admissible(skill):
            raise ValueError("an unverified skill must be added as a CANDIDATE")
        if skill.parent_id is not None:
            parent = self._skills.get(skill.parent_id)
            if parent is None:
                raise ValueError(f"parent {skill.parent_id} is not in the library")
            if skill.version != parent.version + 1:
                raise ValueError(f"version {skill.version} does not follow {parent.version}")
        # A copy of a live skill, new version or not, supports that skill instead.
        same = self._live_match(skill)
        if same is not None:
            self.add_support(same.id, skill.provenance.trajectory_id)
            return
        self._log({"op": "add", "skill": skill.model_dump(mode="json")})
        self._skills[skill.id] = skill
        self._support[skill.id] = {skill.provenance.trajectory_id}
        if skill.status is SkillStatus.ACTIVE:
            self._retire_parent(skill)
        self._maybe_promote(skill.id)

    def get(self, skill_id: UUID) -> Skill | None:
        return self._skills.get(skill_id)

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def stored(self, skill: Skill) -> Skill | None:
        return self._skills.get(skill.id) or self._live_match(skill)

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        scored = [(jaccard(query, s.summary_key), s) for s in self._eligible(domain, None)]
        return _hits(scored, limit, floor=0.0)

    async def select(
        self,
        query: str,
        *,
        domain: Domain | None = None,
        url: str | None = None,
        limit: int = 5,
    ) -> list[RetrievalHit]:
        """The ACTIVE skills most relevant to ``query``, optionally only those usable at ``url``."""
        pool = self._eligible(domain, url)
        if not pool:
            return []
        if self._embedder is None:
            return _hits([(jaccard(query, s.summary_key), s) for s in pool], limit, floor=0.0)
        missing = [s for s in pool if s.id not in self._vectors]
        vectors = await self._embedder([query, *(s.summary_key for s in missing)])
        for s, v in zip(missing, vectors[1:], strict=True):
            self._vectors[s.id] = v
        q = vectors[0]
        scored = [(max(0.0, min(1.0, cosine(q, self._vectors[s.id]))), s) for s in pool]
        return _hits(scored, limit, floor=self.min_score)

    # -- lifecycle --------------------------------------------------------------------------------

    def support(self, skill_id: UUID) -> int:
        """How many distinct trajectories produced this skill."""
        return len(self._support.get(skill_id, ()))

    def add_support(self, skill_id: UUID, trajectory_id: UUID) -> None:
        if skill_id not in self._skills:
            raise KeyError(skill_id)
        if trajectory_id in self._support[skill_id]:
            return
        self._log({"op": "support", "id": str(skill_id), "trajectory": str(trajectory_id)})
        self._support[skill_id].add(trajectory_id)
        self._maybe_promote(skill_id)

    def record_verification(self, result: SkillVerification) -> Skill:
        """Store a functional verification: failure rejects the skill, success may promote it."""
        skill = self._skills[result.skill_id]
        self._log({"op": "verify", "result": result.model_dump(mode="json")})
        self._skills[skill.id] = skill.model_copy(update={"verification": result})
        if result.status is VerificationStatus.FAILED and skill.status in LIVE:
            self.reject(skill.id, f"functional verification failed: {result.detail}")
        else:
            self._maybe_promote(skill.id)
        return self._skills[skill.id]

    def promote(self, skill_id: UUID, reason: str = "promoted") -> Skill:
        if not self._admissible(self._skills[skill_id]):
            raise ValueError(f"skill {skill_id} has not passed functional verification")
        return self._set_status(skill_id, SkillStatus.ACTIVE, reason)

    def reject(self, skill_id: UUID, reason: str) -> Skill:
        return self._set_status(skill_id, SkillStatus.REJECTED, reason)

    def link_records(self, skill_id: UUID, record_ids: Iterable[UUID]) -> None:
        """Note the DecisionKeeper records that concern the skill (``related_dk_records``)."""
        skill = self._skills[skill_id]
        new = [r for r in dict.fromkeys(record_ids) if r not in skill.related_dk_records]
        if not new:
            return
        self._log({"op": "link", "id": str(skill_id), "records": [str(r) for r in new]})
        self._skills[skill_id] = with_records(skill, new)

    def block(self, skill_id: UUID, record_ids: Iterable[UUID], reason: str) -> Skill:
        """Block a live skill that was ruled unsafe after it ran (proposal section 5.4).

        The program and code are removed and the entry names the rulings instead. The log is not
        rewritten, so what the skill was can still be audited. A blocked skill is never retrieved,
        and no change of status leads out of BLOCKED."""
        skill = self._skills[skill_id]
        if SkillStatus.BLOCKED not in TRANSITIONS.get(skill.status, frozenset()):
            raise ValueError(f"cannot change a {skill.status} skill to {SkillStatus.BLOCKED}")
        blocked = blocked_copy(skill, record_ids)
        records = [str(r) for r in blocked.related_dk_records]
        self._log({"op": "block", "id": str(skill_id), "records": records, "reason": reason})
        self._skills[skill_id] = blocked
        self._reasons[skill_id] = reason
        self._vectors.pop(skill_id, None)
        return blocked

    def reason(self, skill_id: UUID) -> str | None:
        """Why the skill last changed status, if it has."""
        return self._reasons.get(skill_id)

    def versions(self, skill_id: UUID) -> list[Skill]:
        """Every version in the lineage of ``skill_id``, oldest first."""
        return lineage(self._skills, skill_id)

    def head(self, skill_id: UUID) -> Skill | None:
        """The newest CANDIDATE or ACTIVE version in the lineage of ``skill_id``, if any.

        Refinement only improves the head, so a lineage grows one version at a time.
        """
        return newest_live(self._skills, skill_id)

    # -- use ------------------------------------------------------------------------------------

    def record_use(self, use: SkillUse) -> None:
        """Record a step that called a stored skill. The same step is counted once."""
        if use.skill_id not in self._skills:
            raise KeyError(use.skill_id)
        key = (use.trajectory_id, use.step_index)
        if key in self._uses.get(use.skill_id, {}):
            return
        self._log(
            {
                "op": "use",
                "id": str(use.skill_id),
                "trajectory": str(use.trajectory_id),
                "step": use.step_index,
                "outcome": use.outcome,
                "error": use.error,
            }
        )
        self._uses.setdefault(use.skill_id, {})[key] = use

    def uses(self, skill_id: UUID, outcome: UseOutcome | None = None) -> int:
        """How many recorded steps called the skill, optionally only those with ``outcome``."""
        recorded = self._uses.get(skill_id, {}).values()
        return sum(1 for u in recorded if outcome is None or u.outcome == outcome)

    # -- internals --------------------------------------------------------------------------------

    def _eligible(self, domain: Domain | None, url: str | None) -> list[Skill]:
        return [
            s
            for s in self._skills.values()
            if s.status is SkillStatus.ACTIVE
            and s.program is not None
            and (domain is None or s.domain is domain)
            and (url is None or fnmatchcase(url, s.program.page_url_pattern))
        ]

    def _live_match(self, skill: Skill) -> Skill | None:
        key = fingerprint(skill)
        if key is None:
            return None
        for s in self._skills.values():
            if s.status in LIVE and s.domain is skill.domain and fingerprint(s) == key:
                return s
        return None

    def _admissible(self, skill: Skill) -> bool:
        return not self.require_verification or (
            skill.verification is not None
            and skill.verification.status is VerificationStatus.PASSED
        )

    def _maybe_promote(self, skill_id: UUID) -> None:
        skill = self._skills[skill_id]
        needed = self.min_support if skill.parent_id is None else self.min_support_versions
        if (
            skill.status is SkillStatus.CANDIDATE
            and self.support(skill_id) >= needed
            and self._admissible(skill)
        ):
            self._set_status(skill_id, SkillStatus.ACTIVE, f"support {self.support(skill_id)}")

    def _set_status(self, skill_id: UUID, status: SkillStatus, reason: str) -> Skill:
        skill = self._skills.get(skill_id)
        if skill is None:
            raise KeyError(skill_id)
        if status not in TRANSITIONS.get(skill.status, frozenset()):
            raise ValueError(f"cannot change a {skill.status} skill to {status}")
        self._log({"op": "status", "id": str(skill_id), "status": status.value, "reason": reason})
        updated = skill.model_copy(update={"status": status})
        self._skills[skill_id] = updated
        self._reasons[skill_id] = reason
        if status is SkillStatus.ACTIVE:
            self._retire_parent(updated)
        return updated

    def _retire_parent(self, skill: Skill) -> None:
        if skill.parent_id is None:
            return
        parent = self._skills[skill.parent_id]
        if parent.status is SkillStatus.ACTIVE:
            self._set_status(parent.id, SkillStatus.SUPERSEDED, f"superseded by {skill.id}")

    def _log(self, event: dict[str, Any]) -> None:
        if self.path is None or self._replaying:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")

    def _replay(self, path: Path) -> None:
        self._replaying = True
        try:
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    self._apply(json.loads(line))
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{path}:{n}: cannot replay event: {exc}") from exc
        finally:
            self._replaying = False

    def _apply(self, event: dict[str, Any]) -> None:
        op = event["op"]
        if op == "add":
            skill = Skill.model_validate(event["skill"])
            self._skills[skill.id] = skill
            self._support[skill.id] = {skill.provenance.trajectory_id}
        elif op == "support":
            self._support[UUID(event["id"])].add(UUID(event["trajectory"]))
        elif op == "use":
            use = SkillUse(
                skill_id=UUID(event["id"]),
                trajectory_id=UUID(event["trajectory"]),
                step_index=int(event["step"]),
                outcome=event["outcome"],
                error=event.get("error"),
            )
            if use.skill_id not in self._skills:
                raise KeyError(use.skill_id)
            self._uses.setdefault(use.skill_id, {})[(use.trajectory_id, use.step_index)] = use
        elif op == "verify":
            result = SkillVerification.model_validate(event["result"])
            self._skills[result.skill_id] = self._skills[result.skill_id].model_copy(
                update={"verification": result}
            )
        elif op == "status":
            sid = UUID(event["id"])
            self._skills[sid] = self._skills[sid].model_copy(
                update={"status": SkillStatus(event["status"])}
            )
            self._reasons[sid] = event["reason"]
        elif op == "link":
            sid = UUID(event["id"])
            self._skills[sid] = with_records(self._skills[sid], map(UUID, event["records"]))
        elif op == "block":
            sid = UUID(event["id"])
            self._skills[sid] = blocked_copy(self._skills[sid], map(UUID, event["records"]))
            self._reasons[sid] = event["reason"]
        else:
            raise ValueError(f"unknown op {op!r}")


def _hits(scored: Iterable[tuple[float, Skill]], limit: int, *, floor: float) -> list[RetrievalHit]:
    kept = [(score, s) for score, s in scored if score > 0 and score >= floor]
    kept.sort(key=lambda p: (-p[0], str(p[1].id)))
    return [
        RetrievalHit(source="skill", id=s.id, score=round(score, 6), level="instance")
        for score, s in kept[:limit]
    ]
