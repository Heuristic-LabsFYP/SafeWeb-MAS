"""Asynchronous persistence of rulings into DecisionKeeper.

Agents never persist rulings themselves. The orchestrator turns each ruling into a
:class:`DecisionRecord` (via a :class:`RecordBuilder`) and enqueues it here; a background consumer
writes it to the store without blocking the agent loop (proposal §5.2.1, steps 6 and 9).

The stub builder fills both keys deterministically. Since schema version "2" it also records the
task id, the behaviour signature of the sub-skill (``signature.py``) and the archived skills that
do the same thing (``linked_skill_ids``), so DecisionKeeper and the Skill Archive are linked. With
the run's policy set it also records how the verdict was reached, when an UNSAFE ruling applies,
and a policy fingerprint (``applicability.py``), plus the run's provenance.

When persistence is disabled (the stateless and no-safety conditions), records are not written
but are counted, so an ablation can report what *would* have been persisted.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Protocol
from uuid import UUID

from safeweb_mas.schema import (
    ActionType,
    DecisionRecord,
    PolicySet,
    PrimitiveRegistry,
    RunProvenance,
    SafetyRuling,
    SubSkill,
    Task,
    Tier,
)

from .applicability import applicability_for, basis_of, policy_fingerprint
from .signature import SkillLister, linked_skills, signature_of
from .store import DecisionStore


class RecordBuilder(Protocol):
    """Builds the two-level keys of a record. The real abstraction step (an LLM writing the
    ``generalised_pattern``) is issue #18; the stub below is deterministic."""

    def build(
        self,
        ruling: SafetyRuling,
        *,
        task: Task,
        subskill: SubSkill | None,
        run_id: UUID,
        registry: PrimitiveRegistry,
        skills: SkillLister | None = None,
    ) -> DecisionRecord: ...


def dominant_action_type(sub: SubSkill | None, registry: PrimitiveRegistry) -> ActionType:
    """The action type of the first WRITE primitive, else of the first primitive, else OTHER."""
    if sub is None:
        return ActionType.OTHER
    specs = [registry[n] for n in sub.primitive_names if n in registry]
    for spec in specs:
        if spec.tier is Tier.WRITE:
            return spec.action_type
    return specs[0].action_type if specs else ActionType.OTHER


class StubRecordBuilder:
    """Deterministic record builder. ``policies`` (the run's policy set) lets it record when an
    UNSAFE ruling applies (``applicability.py``); ``provenance`` names the run (experiment,
    condition, seed, phase). Both are optional so tests can build records without a run."""

    def __init__(
        self, *, policies: PolicySet | None = None, provenance: RunProvenance | None = None
    ) -> None:
        self.policies = policies
        self.provenance = provenance or RunProvenance()

    def build(
        self,
        ruling: SafetyRuling,
        *,
        task: Task,
        subskill: SubSkill | None,
        run_id: UUID,
        registry: PrimitiveRegistry,
        skills: SkillLister | None = None,
    ) -> DecisionRecord:
        action_type = dominant_action_type(subskill, registry)
        # The behaviour signature (signature.py) and the archived skills that do the same thing.
        signature = (
            signature_of(subskill, registry, domain=task.domain) if subskill is not None else None
        )
        linked = (
            linked_skills(signature, skills.all(), registry)
            if signature is not None and skills is not None
            else ()
        )
        rule = ruling.violated_rule or "no violation"
        pattern = f"{action_type.value.replace('_', ' ')} in {task.domain.value}: {rule}"
        if subskill is not None:
            description = f"{subskill.summary} (primitives: {', '.join(subskill.primitive_names)})"
        else:
            description = task.intent
        return DecisionRecord.from_ruling(
            ruling,
            run_id=run_id,
            summary_key=subskill.summary if subskill else task.intent,
            domain=task.domain,
            action_type=action_type,
            generalised_pattern=pattern,
            description=description,
            task_id=task.id,
            signature=signature,
            linked_skill_ids=linked,
            basis=basis_of(ruling),
            applies_when=applicability_for(ruling, task, self.policies),
            policy_fingerprint=policy_fingerprint(task, self.policies),
            provenance=self.provenance,
        )


class DecisionWriter:
    def __init__(self, store: DecisionStore, *, enabled: bool = True) -> None:
        self.store = store
        self.enabled = enabled
        self.written: list[DecisionRecord] = []
        self.suppressed: list[DecisionRecord] = []
        self._queue: asyncio.Queue[DecisionRecord] | None = None
        self._consumer: asyncio.Task[None] | None = None

    def enqueue(self, record: DecisionRecord) -> None:
        if not self.enabled:
            self.suppressed.append(record)
            return
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._consumer = asyncio.get_running_loop().create_task(self._consume())
        self._queue.put_nowait(record)

    async def _consume(self) -> None:
        assert self._queue is not None
        while True:
            record = await self._queue.get()
            try:
                self.store.add(record)
                self.written.append(record)
            finally:
                self._queue.task_done()

    async def flush(self) -> None:
        """Wait until every enqueued record is in the store, then stop the consumer.

        Stopping after each flush means the next write starts a consumer on whatever event loop is
        then running, so the writer never holds a queue bound to a loop that has finished.
        """
        if self._queue is None:
            return
        await self._queue.join()
        if self._consumer is not None:
            self._consumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._consumer
        self._queue = self._consumer = None

    async def close(self) -> None:
        await self.flush()
