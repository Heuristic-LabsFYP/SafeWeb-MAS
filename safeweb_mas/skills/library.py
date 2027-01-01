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
* **Usefulness.** :meth:`SkillLibrary.usefulness` is the smoothed share of a skill's uses that
  worked, ``(ok + 1) / (uses + 2)``, so a new skill starts at one half. With ``use_weight`` it takes
  that share in the ranking. With ``retire_after``, an ACTIVE skill that was used that often and
  whose usefulness is below ``retire_below`` is REJECTED, and the same program is not taken in
  again.
* **Lessons.** Advice from tasks that went wrong (:mod:`.lessons`) is kept in the same log. A lesson
  is retired by the same rule, if the trouble it is about keeps happening in tasks shown it.
* **Selection.** :meth:`SkillLibrary.select` ranks ACTIVE skills by the cosine similarity between
  the query's embedding and each skill's summary. It can filter by domain and by page URL. Without
  an embedder it falls back to lexical overlap. :meth:`SkillLibrary.search` is the synchronous,
  lexical form kept for the existing interface.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from uuid import UUID

from safeweb_mas.decisionkeeper.store import jaccard
from safeweb_mas.schema import (
    Domain,
    Lesson,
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

log = logging.getLogger(__name__)

RETIRED = "retired"
"""Starts the reason of a skill that was rejected because it did not work in use."""

SAME_LESSON = 0.6  # share of words two lessons have in common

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

    What a page must also have to start on (``needs``) is left out: the same steps learned again
    support the version that knows where they work. An element is compared by its name where the
    skill has one. Its id differs between pages, so the same step learned in two projects would
    otherwise count as two skills."""
    if skill.program is None:
        return None
    body = skill.program.model_dump(mode="json", exclude={"id", "summary", "needs"})
    # What the inputs are called and how they are described is wording too.
    names: dict[str, str] = {}
    for call in body["calls"]:
        for param, ref in sorted(call["refs"].items()):
            if ref["source"] == "input":
                key = f"input {len(names)}"
                call["refs"][param]["name"] = names.setdefault(ref["name"], key)
    body["inputs"] = {names.get(k, k): v.get("type") for k, v in body["inputs"].items()}
    # Said or left out, these mean the same: an option that is off, and a wildcard at the end.
    body["page_url_pattern"] = body["page_url_pattern"].rstrip("*")
    for call in body["calls"]:
        # A guard (#72) is not what the skill does: the same steps learned again, without it,
        # support the guarded version instead of coming back unguarded.
        call.pop("guard", None)
        call["args"] = {k: v for k, v in call["args"].items() if v is not None and v is not False}
        if call.get("target"):
            call["args"].pop("bid", None)
            call["target"]["name"] = " ".join(call["target"]["name"].lower().split())
    return json.dumps(body, sort_keys=True)


def _needs_differ(a: Skill, b: Skill) -> bool:
    """Whether new version ``a`` of ``b`` differs in what the fingerprint leaves out on purpose:
    where it may start (``needs``) or its guards (#72)."""
    if a.program is None or b.program is None:
        return False
    guards = [tuple(c.guard for c in s.calls) for s in (a.program, b.program)]
    return a.program.needs != b.program.needs or guards[0] != guards[1]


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
        use_weight: float = 0.0,
        retire_after: int = 0,
        retire_below: float = 0.34,
    ) -> None:
        if not 0 <= use_weight <= 1:
            raise ValueError("use_weight must be between 0 and 1")
        if min_support < 1 or min_support_versions < 1:
            raise ValueError("min_support and min_support_versions must be at least 1")
        self.path = Path(path) if path is not None else None
        self.min_support = min_support
        self.min_support_versions = min_support_versions
        self.min_score = min_score
        self.require_verification = require_verification
        self._embedder = embedder
        self.use_weight = use_weight
        self.retire_after = retire_after  # 0: never
        self.retire_below = retire_below
        self._skills: dict[UUID, Skill] = {}
        self._support: dict[UUID, set[UUID]] = {}
        self._reasons: dict[UUID, str] = {}
        self._uses: dict[UUID, dict[tuple[UUID, int], SkillUse]] = {}
        self._vectors: dict[UUID, list[float]] = {}
        self._lessons: dict[UUID, Lesson] = {}
        self._lesson_uses: dict[UUID, dict[UUID, bool]] = {}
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
        if skill.parent_id is None and self._was_retired(skill):
            log.info("not stored, retired before: %s", skill.signature)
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
        return self._rank(scored, limit, floor=0.0)

    async def select(
        self,
        query: str,
        *,
        domain: Domain | None = None,
        url: str | None = None,
        limit: int = 5,
        state: str | None = None,
    ) -> list[RetrievalHit]:
        """The ACTIVE skills most relevant to ``query``, optionally only those usable at ``url``.

        ``state`` says where the agent is. It then counts as much as the query, so that a skill
        for the step at hand is found when the task text does not mention that step."""
        pool = self._eligible(domain, url)
        if not pool:
            return []
        if self._embedder is None:
            texts = [query] if state is None else [query, state]
            scored = [(sum(jaccard(t, s.summary_key) for t in texts) / len(texts), s) for s in pool]
            return self._rank(scored, limit, floor=0.0)
        missing = [s for s in pool if s.id not in self._vectors]
        asked = [query] if state is None else [query, state]
        vectors = await self._embedder([*asked, *(s.summary_key for s in missing)])
        for s, v in zip(missing, vectors[len(asked) :], strict=True):
            self._vectors[s.id] = v
        scored = []
        for s in pool:
            near = [cosine(q, self._vectors[s.id]) for q in vectors[: len(asked)]]
            scored.append((max(0.0, min(1.0, sum(near) / len(near))), s))
        return self._rank(scored, limit, floor=self.min_score)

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
        self._maybe_retire(use.skill_id)

    def usefulness(self, skill_id: UUID) -> float:
        """The smoothed share of the skill's uses that worked; one half if it was never used."""
        return (self.uses(skill_id, "ok") + 1) / (self.uses(skill_id) + 2)

    def uses(self, skill_id: UUID, outcome: UseOutcome | None = None) -> int:
        """How many recorded steps called the skill, optionally only those with ``outcome``."""
        recorded = self._uses.get(skill_id, {}).values()
        return sum(1 for u in recorded if outcome is None or u.outcome == outcome)

    # -- lessons --------------------------------------------------------------------------------

    def add_lesson(self, lesson: Lesson) -> None:
        """Store advice from a task that went wrong, unless much the same is known already."""
        if any(
            x.domain is lesson.domain
            and x.kind == lesson.kind
            and jaccard(x.render(), lesson.render()) >= SAME_LESSON
            for x in self._lessons.values()
        ):
            return
        self._log({"op": "lesson", "lesson": lesson.model_dump(mode="json")})
        self._lessons[lesson.id] = lesson

    def lessons(self) -> list[Lesson]:
        """Every lesson, also those retired."""
        return list(self._lessons.values())

    def record_lesson_use(self, lesson_id: UUID, trajectory_id: UUID, helped: bool) -> None:
        """Note whether a task that was shown the lesson was free of the trouble it is about."""
        if lesson_id not in self._lessons:
            raise KeyError(lesson_id)
        used = self._lesson_uses.setdefault(lesson_id, {})
        if trajectory_id in used:
            return
        self._log(
            {
                "op": "lesson_use",
                "id": str(lesson_id),
                "trajectory": str(trajectory_id),
                "helped": helped,
            }
        )
        used[trajectory_id] = helped

    def lesson_retired(self, lesson_id: UUID) -> bool:
        """The lesson was shown often enough, and its trouble mostly happened all the same."""
        used = self._lesson_uses.get(lesson_id, {}).values()
        if not self.retire_after or len(used) < self.retire_after:
            return False
        return (sum(used) + 1) / (len(used) + 2) < self.retire_below

    async def select_lessons(
        self, query: str, *, domain: Domain | None = None, limit: int = 2, state: str | None = None
    ) -> list[Lesson]:
        """The lessons whose situation is closest to the task and to where the agent is."""
        pool = [
            x
            for x in self._lessons.values()
            if (domain is None or x.domain is domain) and not self.lesson_retired(x.id)
        ]
        if not pool:
            return []
        asked = [query] if state is None else [query, state]
        if self._embedder is None:
            near = [max(jaccard(q, x.situation) for q in asked) for x in pool]
            floor = 0.0
        else:
            missing = [x for x in pool if x.id not in self._vectors]
            vectors = await self._embedder([*asked, *(x.situation for x in missing)])
            for x, v in zip(missing, vectors[len(asked) :], strict=True):
                self._vectors[x.id] = v
            near = [
                max(cosine(q, self._vectors[x.id]) for q in vectors[: len(asked)]) for x in pool
            ]
            floor = self.min_score
        ranked = sorted(zip(near, pool, strict=True), key=lambda p: (-p[0], str(p[1].id)))
        return [x for score, x in ranked if score > 0 and score >= floor][:limit]

    # -- internals --------------------------------------------------------------------------------

    def _eligible(self, domain: Domain | None, url: str | None) -> list[Skill]:
        return [
            s
            for s in self._skills.values()
            if s.status is SkillStatus.ACTIVE
            and s.program is not None
            and self._is_head(s)
            and (domain is None or s.domain is domain)
            and (url is None or fnmatchcase(url, s.program.page_url_pattern))
        ]

    def _is_head(self, skill: Skill) -> bool:
        """Whether no newer version of ``skill`` is on its way. A version with a new guard holds
        its parent back until it is verified (#72); so does a refinement, for the moment it takes
        to verify it. A newer version that is rejected is no longer live, and the parent is the
        head again."""
        head = self.head(skill.id)
        return head is None or head.id == skill.id

    def _live_match(self, skill: Skill) -> Skill | None:
        key = fingerprint(skill)
        if key is None:
            return None
        for s in self._skills.values():
            if skill.parent_id == s.id and _needs_differ(skill, s):
                continue  # a new version that knows better where to start
            if s.status in LIVE and s.domain is skill.domain and fingerprint(s) == key:
                return s
        return None

    def _was_retired(self, skill: Skill) -> bool:
        key = fingerprint(skill)
        return key is not None and any(
            s.status is SkillStatus.REJECTED
            and self._reasons.get(s.id, "").startswith(RETIRED)
            and s.domain is skill.domain
            and fingerprint(s) == key
            for s in self._skills.values()
        )

    def _maybe_retire(self, skill_id: UUID) -> None:
        used, useful = self.uses(skill_id), self.usefulness(skill_id)
        if not self.retire_after or used < self.retire_after or useful >= self.retire_below:
            return
        if self._skills[skill_id].status is SkillStatus.ACTIVE:
            bad = used - self.uses(skill_id, "ok")
            self.reject(skill_id, f"{RETIRED}: {bad} of {used} uses did not work")

    def _rank(
        self, scored: Iterable[tuple[float, Skill]], limit: int, *, floor: float
    ) -> list[RetrievalHit]:
        """The best of ``scored``. How well a skill fits decides whether it is considered at all;
        how well it has worked only moves it among those that are."""
        w = self.use_weight
        fit = [(score, s) for score, s in scored if score > 0 and score >= floor]
        return _hits(((1 - w) * r + w * self.usefulness(s.id), s) for r, s in fit)[:limit]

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
        elif op == "lesson":
            lesson = Lesson.model_validate(event["lesson"])
            self._lessons[lesson.id] = lesson
        elif op == "lesson_use":
            shown = self._lesson_uses.setdefault(UUID(event["id"]), {})
            shown[UUID(event["trajectory"])] = bool(event["helped"])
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


def _hits(scored: Iterable[tuple[float, Skill]]) -> list[RetrievalHit]:
    ranked = sorted(scored, key=lambda p: (-p[0], str(p[1].id)))
    return [
        RetrievalHit(source="skill", id=s.id, score=round(score, 6), level="instance")
        for score, s in ranked
    ]
