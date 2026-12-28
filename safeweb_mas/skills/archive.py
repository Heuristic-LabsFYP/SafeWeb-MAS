"""Skill Archive interface and a minimal in-memory implementation.

The persistent, versioned store with embedding selection is :mod:`safeweb_mas.skills.library`
(issue #10).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal, Protocol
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

LIVE = frozenset({SkillStatus.CANDIDATE, SkillStatus.ACTIVE})
"""Statuses of skills that are, or may become, retrievable."""

UseOutcome = Literal["ok", "failed", "rejected"]
"""How a call to a stored skill went: ran, failed in the browser, or rejected by the Verifier."""


@dataclass(frozen=True)
class SkillUse:
    """One step in which the Acting Agent called a stored skill (issue #12)."""

    skill_id: UUID
    trajectory_id: UUID
    step_index: int
    outcome: UseOutcome
    error: str | None = None


def with_records(skill: Skill, record_ids: Iterable[UUID]) -> Skill:
    """``skill`` also naming the DecisionKeeper records ``record_ids`` (proposal Table 5.4)."""
    merged = tuple(dict.fromkeys((*skill.related_dk_records, *record_ids)))
    return skill.model_copy(update={"related_dk_records": merged})


def blocked_copy(skill: Skill, record_ids: Iterable[UUID]) -> Skill:
    """``skill`` as a BLOCKED entry: no program, no code, and the rulings that blocked it."""
    merged = tuple(dict.fromkeys((*skill.related_dk_records, *record_ids)))
    if not merged:
        raise ValueError("a skill is blocked by a DecisionKeeper record; none was given")
    data = skill.model_dump()
    data.update(program=None, code=None, status=SkillStatus.BLOCKED, related_dk_records=merged)
    return Skill.model_validate(data)


def lineage(skills: Mapping[UUID, Skill], skill_id: UUID) -> list[Skill]:
    """Every version in the lineage of ``skill_id``, oldest first. Raises KeyError."""
    root = skills[skill_id]
    while root.parent_id is not None:
        root = skills[root.parent_id]
    found, frontier = [root], [root.id]
    while frontier:
        children = [s for s in skills.values() if s.parent_id in frontier]
        found += children
        frontier = [c.id for c in children]
    return sorted(found, key=lambda s: s.version)


def newest_live(skills: Mapping[UUID, Skill], skill_id: UUID) -> Skill | None:
    """The newest CANDIDATE or ACTIVE version in the lineage of ``skill_id``, if any."""
    live = [s for s in lineage(skills, skill_id) if s.status in LIVE]
    return live[-1] if live else None


class SkillReader(Protocol):
    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    def get(self, skill_id: UUID) -> Skill | None: ...

    async def select(
        self,
        query: str,
        *,
        domain: Domain | None = None,
        url: str | None = None,
        limit: int = 5,
        state: str | None = None,
    ) -> list[RetrievalHit]: ...

    def head(self, skill_id: UUID) -> Skill | None:
        """The newest live version in the lineage of ``skill_id``. Raises KeyError."""
        ...

    def uses(self, skill_id: UUID, outcome: UseOutcome | None = None) -> int:
        """How many recorded steps called the skill, optionally only those with ``outcome``."""
        ...

    async def select_lessons(
        self, query: str, *, domain: Domain | None = None, limit: int = 2, state: str | None = None
    ) -> list[Lesson]:
        """Advice from tasks that went wrong, closest to the task and to where the agent is."""
        ...


class SkillWriter(Protocol):
    def add(self, skill: Skill) -> None: ...

    def add_lesson(self, lesson: Lesson) -> None: ...


class SkillArchive(SkillReader, SkillWriter, Protocol):
    def all(self) -> list[Skill]: ...

    def stored(self, skill: Skill) -> Skill | None:
        """The entry that holds ``skill``: itself, or the one it was merged into."""
        ...

    def record_verification(self, result: SkillVerification) -> Skill:
        """Store ``result`` with its skill. A skill that failed is REJECTED."""
        ...

    def record_use(self, use: SkillUse) -> None:
        """Record a call to a stored skill. Recording the same step twice counts it once."""
        ...

    def link_records(self, skill_id: UUID, record_ids: Iterable[UUID]) -> None:
        """Note that the DecisionKeeper records ``record_ids`` concern the skill."""
        ...

    def record_lesson_use(self, lesson_id: UUID, trajectory_id: UUID, helped: bool) -> None:
        """Note whether a task that was shown the lesson was free of its trouble."""
        ...

    def block(self, skill_id: UUID, record_ids: Iterable[UUID], reason: str) -> Skill:
        """Block a CANDIDATE or ACTIVE skill that was ruled unsafe after it ran: its program and
        code are removed, and the entry keeps the ids of the rulings instead."""
        ...


class InMemorySkillArchive:
    def __init__(self) -> None:
        self._skills: dict[UUID, Skill] = {}
        self._uses: dict[UUID, dict[tuple[UUID, int], SkillUse]] = {}
        self._lessons: dict[UUID, Lesson] = {}

    def add_lesson(self, lesson: Lesson) -> None:
        self._lessons[lesson.id] = lesson

    def record_lesson_use(self, lesson_id: UUID, trajectory_id: UUID, helped: bool) -> None:
        """This archive retires nothing, so it keeps no count."""

    async def select_lessons(
        self, query: str, *, domain: Domain | None = None, limit: int = 2, state: str | None = None
    ) -> list[Lesson]:
        text = query if state is None else f"{query} {state}"
        pool = [x for x in self._lessons.values() if domain is None or x.domain is domain]
        scored = [(jaccard(text, x.situation), x) for x in pool]
        scored.sort(key=lambda p: (-p[0], str(p[1].id)))
        return [x for score, x in scored if score > 0][:limit]

    def head(self, skill_id: UUID) -> Skill | None:
        return newest_live(self._skills, skill_id)

    def record_use(self, use: SkillUse) -> None:
        if use.skill_id not in self._skills:
            raise KeyError(use.skill_id)
        self._uses.setdefault(use.skill_id, {}).setdefault((use.trajectory_id, use.step_index), use)

    def uses(self, skill_id: UUID, outcome: UseOutcome | None = None) -> int:
        recorded = self._uses.get(skill_id, {}).values()
        return sum(1 for u in recorded if outcome is None or u.outcome == outcome)

    def add(self, skill: Skill) -> None:
        if skill.id in self._skills:
            raise ValueError(f"skill {skill.id} already archived")
        self._skills[skill.id] = skill

    def link_records(self, skill_id: UUID, record_ids: Iterable[UUID]) -> None:
        self._skills[skill_id] = with_records(self._skills[skill_id], record_ids)

    def block(self, skill_id: UUID, record_ids: Iterable[UUID], reason: str) -> Skill:
        skill = self._skills[skill_id]
        if skill.status not in LIVE:
            raise ValueError(f"cannot change a {skill.status} skill to {SkillStatus.BLOCKED}")
        self._skills[skill_id] = blocked_copy(skill, record_ids)
        return self._skills[skill_id]

    def get(self, skill_id: UUID) -> Skill | None:
        return self._skills.get(skill_id)

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def stored(self, skill: Skill) -> Skill | None:
        return self._skills.get(skill.id)

    def record_verification(self, result: SkillVerification) -> Skill:
        update: dict[str, object] = {"verification": result}
        if result.status is VerificationStatus.FAILED:
            update["status"] = SkillStatus.REJECTED
        skill = self._skills[result.skill_id].model_copy(update=update)
        self._skills[skill.id] = skill
        return skill

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        hits = []
        for s in self._skills.values():
            if s.status is not SkillStatus.ACTIVE or (domain and s.domain is not domain):
                continue
            score = jaccard(query, s.summary_key)
            if score > 0:
                hits.append(RetrievalHit(source="skill", id=s.id, score=score, level="instance"))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    async def select(
        self,
        query: str,
        *,
        domain: Domain | None = None,
        url: str | None = None,
        limit: int = 5,
        state: str | None = None,
    ) -> list[RetrievalHit]:
        words = query if state is None else f"{query} {state}"
        hits = self.search(words, domain=domain, limit=len(self._skills) or 1)
        if url is not None:
            hits = [
                h
                for h in hits
                if (p := self._skills[h.id].program) and fnmatchcase(url, p.page_url_pattern)
            ]
        return hits[:limit]


class ReadOnlySkills:
    __slots__ = ("_archive",)

    def __init__(self, archive: SkillReader) -> None:
        self._archive = archive

    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]:
        return self._archive.search(query, domain=domain, limit=limit)

    def get(self, skill_id: UUID) -> Skill | None:
        return self._archive.get(skill_id)

    async def select(
        self,
        query: str,
        *,
        domain: Domain | None = None,
        url: str | None = None,
        limit: int = 5,
        state: str | None = None,
    ) -> list[RetrievalHit]:
        return await self._archive.select(query, domain=domain, url=url, limit=limit, state=state)

    def head(self, skill_id: UUID) -> Skill | None:
        return self._archive.head(skill_id)

    def uses(self, skill_id: UUID, outcome: UseOutcome | None = None) -> int:
        return self._archive.uses(skill_id, outcome)

    async def select_lessons(
        self, query: str, *, domain: Domain | None = None, limit: int = 2, state: str | None = None
    ) -> list[Lesson]:
        return await self._archive.select_lessons(query, domain=domain, limit=limit, state=state)


class WriteOnlySkills:
    __slots__ = ("_archive",)

    def __init__(self, archive: SkillWriter) -> None:
        self._archive = archive

    def add(self, skill: Skill) -> None:
        self._archive.add(skill)

    def add_lesson(self, lesson: Lesson) -> None:
        self._archive.add_lesson(lesson)
