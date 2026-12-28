"""Skill Filter and Save that evolves the library (issue #12): induction plus refinement.

Configure it in place of :class:`~safeweb_mas.skills.induction.InducingSFS`. Its options are
induction's, plus a ``refine:`` block (:class:`~safeweb_mas.skills.refine.RefineOptions`)::

    agents:
      filter: safeweb_mas.skills.evolve:EvolvingSFS
    options:
      filter: { max_repairs: 2, refine: { enabled: true, min_failures: 1 } }

Refinement runs first, so a refined version, not a fresh induced skill, claims the recovery steps.
An induced candidate with the same calls as a refinement is dropped. Everything returned is a
CANDIDATE, and the orchestrator verifies it (#11) before it can become ACTIVE.
"""

from __future__ import annotations

from dataclasses import replace

from safeweb_mas.agents.base import AgentContext
from safeweb_mas.schema import Skill

from .filter_save import FilterInput
from .induction import InducingSFS, cleared_ids
from .refine import RefineOptions, SkillRefiner, refine_trajectory


class EvolvingSFS(InducingSFS):
    """Induces new skills and refines skills that failed in use."""

    def __init__(self, ctx: AgentContext) -> None:
        config = dict(ctx.config)
        refine = RefineOptions.model_validate(config.pop("refine", None) or {})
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
        return (*refined, *induced)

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
