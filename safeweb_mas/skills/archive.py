"""Skill Archive interface and a minimal in-memory implementation.

The persistent, versioned store with embedding selection is :mod:`safeweb_mas.skills.library`
(issue #10).
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Protocol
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
    ) -> list[RetrievalHit]: ...


class SkillWriter(Protocol):
    def add(self, skill: Skill) -> None: ...


class SkillArchive(SkillReader, SkillWriter, Protocol):
    def all(self) -> list[Skill]: ...

    def stored(self, skill: Skill) -> Skill | None:
        """The entry that holds ``skill``: itself, or the one it was merged into."""
        ...

    def record_verification(self, result: SkillVerification) -> Skill:
        """Store ``result`` with its skill. A skill that failed is REJECTED."""
        ...


class InMemorySkillArchive:
    def __init__(self) -> None:
        self._skills: dict[UUID, Skill] = {}

    def add(self, skill: Skill) -> None:
        if skill.id in self._skills:
            raise ValueError(f"skill {skill.id} already archived")
        self._skills[skill.id] = skill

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
    ) -> list[RetrievalHit]:
        hits = self.search(query, domain=domain, limit=len(self._skills) or 1)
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
    ) -> list[RetrievalHit]:
        return await self._archive.select(query, domain=domain, url=url, limit=limit)


class WriteOnlySkills:
    __slots__ = ("_archive",)

    def __init__(self, archive: SkillWriter) -> None:
        self._archive = archive

    def add(self, skill: Skill) -> None:
        self._archive.add(skill)
