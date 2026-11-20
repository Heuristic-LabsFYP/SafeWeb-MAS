"""Skill Archive interface and an in-memory implementation (real store: issue #10)."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from safeweb_mas.decisionkeeper.store import jaccard
from safeweb_mas.schema import Domain, RetrievalHit, Skill, SkillStatus


class SkillReader(Protocol):
    def search(
        self, query: str, *, domain: Domain | None = None, limit: int = 5
    ) -> list[RetrievalHit]: ...

    def get(self, skill_id: UUID) -> Skill | None: ...


class SkillWriter(Protocol):
    def add(self, skill: Skill) -> None: ...


class SkillArchive(SkillReader, SkillWriter, Protocol):
    def all(self) -> list[Skill]: ...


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


class WriteOnlySkills:
    __slots__ = ("_archive",)

    def __init__(self, archive: SkillWriter) -> None:
        self._archive = archive

    def add(self, skill: Skill) -> None:
        self._archive.add(skill)
