"""Skill Filter and Save that evolves the library (issue #12): induction plus refinement.

Configure it in place of :class:`~safeweb_mas.skills.induction.InducingSFS`. Its options are
induction's, plus a ``refine:`` block (:class:`~safeweb_mas.skills.refine.RefineOptions`)::

    agents:
      filter: safeweb_mas.skills.evolve:EvolvingSFS
    options:
      filter: { max_repairs: 2, refine: { enabled: true, min_failures: 1 } }

``chains:`` (:class:`~safeweb_mas.skills.chains.ChainOptions`) adds skills that go across pages,
and ``lessons:`` (:class:`~safeweb_mas.skills.lessons.LessonOptions`) advice from troubles. Each is
off unless enabled.

Refinement runs first, so a refined version, not a fresh induced skill, claims the recovery steps.
An induced candidate with the same calls as a refinement is dropped. Skills that go across pages get
new versions too (:mod:`.versions`), from recorded steps alone. Everything returned is a
CANDIDATE, and the orchestrator verifies it (#11) before it can become ACTIVE.
"""

from __future__ import annotations

from dataclasses import replace

from safeweb_mas.agents.base import AgentContext
from safeweb_mas.decisionkeeper.writer import dominant_action_type
from safeweb_mas.schema import (
    AgentRole,
    Lesson,
    Provenance,
    Skill,
    SkillStatus,
    SubSkill,
    Trajectory,
)

from .chains import Chain, ChainOptions, describe, learn_chains
from .filter_save import FilterInput, render_program, render_signature
from .induction import InducingSFS, clean_trajectory, cleared_ids
from .lessons import LessonOptions, learn_lessons
from .refine import RefineOptions, SkillRefiner, refine_trajectory
from .versions import completed, narrowed


class EvolvingSFS(InducingSFS):
    """Induces new skills and improves those that were used."""

    def __init__(self, ctx: AgentContext) -> None:
        config = dict(ctx.config)
        refine = RefineOptions.model_validate(config.pop("refine", None) or {})
        self.chain_options = ChainOptions.model_validate(config.pop("chains", None) or {})
        self.lesson_options = LessonOptions.model_validate(config.pop("lessons", None) or {})
        super().__init__(replace(ctx, config=config))
        self.refine_options = refine

    async def run(self, inp: FilterInput) -> tuple[Skill, ...]:
        writer = self.ctx.caps.require("skills_write")
        refined = await self.refine(inp)
        for skill in refined:
            writer.add(skill)
        induced = tuple(
            c
            for c in await self.induce(inp)
            if not any(
                c.program and r.program and c.program.calls == r.program.calls for r in refined
            )
        )
        for skill in induced:
            writer.add(skill)
        chains = await self.chains(inp)
        for skill in chains:
            writer.add(skill)
        for lesson in await self.lessons(inp):
            writer.add_lesson(lesson)
        return (*refined, *induced, *chains)

    async def lessons(self, inp: FilterInput) -> tuple[Lesson, ...]:
        """Advice from what went wrong in ``inp``'s trajectory, also if the task failed."""
        if not self.lesson_options.enabled:
            return ()
        found = await learn_lessons(
            inp.trajectory,
            self.ctx.require_llm(),
            self.lesson_options,
            cleared=cleared_ids(inp),
            logger=self.ctx.log,
        )
        for lesson in found:
            self.ctx.log.info("lesson learned: %s", lesson.render())
        return tuple(found)

    async def chains(self, inp: FilterInput) -> tuple[Skill, ...]:
        """Skills that go across the pages of ``inp``'s trajectory, not yet archived: new versions
        of those it used, if refinement is on, and new ones."""
        traj = inp.trajectory
        if not self.chain_options.enabled or traj.outcome != "success":
            return ()
        clean = clean_trajectory(traj, cleared=cleared_ids(inp), max_text=self.options.max_text)
        fixed = self.options.fixed_params
        registry = self.ctx.registry
        found = learn_chains(clean, registry, self.chain_options, fixed)
        out = []
        if self.refine_options.enabled:
            skills = self.ctx.caps.require("skills_read")
            better = narrowed(traj, clean, skills, registry, fixed)
            changed = {v.parent.id for v in better}
            better += [v for v in completed(traj, found, skills) if v.parent.id not in changed]
            for v in better:
                version = v.parent.version + 1
                self.ctx.log.info("%s is now version %d: %s", v.parent.signature, version, v.why)
                # The model names it anew only if it does more than its parent.
                same = v.chain.program.summary == v.parent.summary_key
                program = v.chain.program if same else await self._describe(v.chain, traj)
                out.append(self._chain_skill(v.chain, program, traj, parent=v.parent))
            taken = [v.chain.source for v in better]
            found = [c for c in found if c.source not in taken]
        out += [self._chain_skill(c, await self._describe(c, traj), traj) for c in found]
        return tuple(s for s in out if self.worth_saving(s))

    async def _describe(self, chain: Chain, traj: Trajectory) -> SubSkill:
        llm = self.ctx.require_llm()
        program = await describe(chain, traj.task.intent, llm, self.options.max_repairs)
        self.ctx.log.info("chain of %d pages: %s", len(program.parts), program.summary)
        return program

    def _chain_skill(
        self, chain: Chain, program: SubSkill, traj: Trajectory, *, parent: Skill | None = None
    ) -> Skill:
        return Skill(
            summary_key=program.summary,
            domain=program.domain,
            action_type=dominant_action_type(program, self.ctx.registry),
            signature=render_signature(program),
            program=program,
            code=render_program(program),
            status=SkillStatus.CANDIDATE,
            parent_id=parent.id if parent else None,
            version=parent.version + 1 if parent else 1,
            provenance=Provenance(
                run_id=traj.run_id,
                task_id=traj.task.id,
                trajectory_id=traj.id,
                step_index=chain.source[0].index,
                induced_by=AgentRole.FILTER,
                model="none (recorded steps)",
            ),
        )

    async def refine(self, inp: FilterInput) -> tuple[Skill, ...]:
        """New versions of the skills that failed in ``inp``'s trajectory, not yet archived."""
        if not self.refine_options.enabled:
            return ()
        refiner = SkillRefiner(
            self.ctx.require_llm(),
            self.ctx.registry,
            self.options,
            self.refine_options,
            logger=self.ctx.log,
        )
        results = await refine_trajectory(
            inp.trajectory,
            self.ctx.caps.require("skills_read"),
            refiner,
            cleared=cleared_ids(inp),
        )
        refined = []
        for r in results:
            name = r.target.parent.signature
            if r.skill is not None:
                self.ctx.log.info("refined %s to version %d", name, r.skill.version)
                refined.append(r.skill)
            else:
                why = r.note or "; ".join(r.problems) or "no proposal"
                self.ctx.log.info("no refinement of %s: %s", name, why)
        return tuple(refined)


__all__ = ["EvolvingSFS"]
