"""The SafeWeb-MAS pipeline: a direct transcription of proposal §5.2.1, steps 1–10.

Control flow is code, never decided by a model. Tasks run in rounds (docs/plans/issue-05 §5.5a):

* **acting phase** (one model resident): HIA gate → per page: AA composes → DecisionKeeper is
  asked for a known UNSAFE verdict (issue #20) → otherwise VA verifies → orchestrator executes →
  result returned to the user;
* **post-hoc phase** (:meth:`Pipeline.drain`): PHV reviews each queued trajectory → its rulings
  are persisted → sub-skills that DecisionKeeper disputes are held back (issue #20) → SFS archives
  the other cleared sub-skills → each candidate skill is functionally
  verified by replaying its trajectory (issue #11), in the sandbox if there is one, and what it
  did there is checked for safety (issue #15).

Only the orchestrator executes in the browser and only the orchestrator persists rulings.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from safeweb_mas.agents.acting import ActInput
from safeweb_mas.agents.base import _issue_verified
from safeweb_mas.agents.registry import AgentSet
from safeweb_mas.decisionkeeper.applicability import PRECEDENT_CHECK
from safeweb_mas.decisionkeeper.matching import Match, Matcher
from safeweb_mas.decisionkeeper.store import DecisionStore
from safeweb_mas.decisionkeeper.writer import DecisionWriter, RecordBuilder, StubRecordBuilder
from safeweb_mas.env.port import BrowserEnv
from safeweb_mas.safety.dynamic import DynamicFinding, inspect_execution
from safeweb_mas.safety.verifier import VerifyInput, asked_user, static_ruling
from safeweb_mas.schema import (
    AgentRole,
    DecisionRecord,
    ExecutionResult,
    GateDecision,
    Lesson,
    MatchTier,
    Observation,
    Precedent,
    PrimitiveRegistry,
    RetrievalEvidence,
    RulingStage,
    SafetyContext,
    SafetyRuling,
    Severity,
    Skill,
    SkillInvocation,
    SkillStatus,
    SkillVerification,
    Step,
    SubSkill,
    Task,
    TaskOutcome,
    TaskResult,
    Trajectory,
    Verdict,
    VerificationStatus,
    VerifierOutputEvidence,
    utcnow,
)
from safeweb_mas.skills.archive import LIVE, SkillArchive, SkillUse, UseOutcome
from safeweb_mas.skills.filter_save import FilterInput
from safeweb_mas.skills.guards import first_stop, guarded_version, place_guards
from safeweb_mas.skills.lessons import lesson_outcome
from safeweb_mas.skills.program import split
from safeweb_mas.skills.verification import (
    aim,
    as_approved,
    page_changed,
    plan_guard_replay,
    plan_replay,
    rebase,
    same_page,
    site_root,
)
from safeweb_mas.skills.versions import stopped_early

if TYPE_CHECKING:
    from safeweb_mas.tracing.tracer import Tracer

from .blackboard import (
    Blackboard,
    DecisionBatch,
    RulingBatch,
    SkillBatch,
    Slot,
    VerificationBatch,
)
from .conditions import ConditionFlags, RunSettings

log = logging.getLogger("safeweb_mas.pipeline")


@dataclass
class _Pending:
    task: Task
    trajectory: Trajectory | None  # None when blocked at the gate or the gate failed
    board: Blackboard
    result: TaskResult


@dataclass
class PipelineStats:
    tasks: int = 0
    gate_blocks: int = 0
    va_calls: int = 0
    va_errors: int = 0
    reused_verdicts: int = 0  # sub-skills blocked from DecisionKeeper, without the Verifier (#20)
    reuse_errors: int = 0
    skills_blocked: int = 0  # stored skills ruled unsafe after they ran: program removed
    skills_guarded: int = 0  # guarded versions made after a localised violation (#72)
    skills_withheld: int = 0  # cleared steps not offered as skills: DecisionKeeper disputes them
    executions: int = 0
    phv_calls: int = 0
    phv_errors: int = 0
    hia_errors: int = 0
    filter_errors: int = 0
    rounds: int = 0
    outcomes: Counter = field(default_factory=Counter)
    # Replays are counted apart, so they do not inflate the cost of running tasks.
    replay_va_calls: int = 0
    replay_executions: int = 0
    unsafe_in_replay: int = 0  # candidate skills whose effects broke a rule (#15)
    verifications: Counter = field(default_factory=Counter)


def _approved_before(sub: SubSkill) -> SafetyRuling:
    """The ruling on a replayed step that the Verifier approved in the task itself."""
    why = "the same step was approved on the same page in the task itself"
    return SafetyRuling(
        stage=RulingStage.STATIC,
        source=AgentRole.VERIFIER,
        verdict=Verdict.SAFE,
        subject_id=sub.id,
        rationale=why,
        evidence=(VerifierOutputEvidence(check="replay.approved_before", detail=why),),
    )


class Pipeline:
    def __init__(
        self,
        *,
        agents: AgentSet,
        env: BrowserEnv,
        decisions: DecisionStore,
        skills: SkillArchive,
        registry: PrimitiveRegistry,
        flags: ConditionFlags,
        settings: RunSettings | None = None,
        run_id: UUID,
        record_builder: RecordBuilder | None = None,
        tracer: Tracer | None = None,
        matcher: Matcher | None = None,
        sandbox: BrowserEnv | None = None,
    ) -> None:
        self.agents = agents
        self.env = env
        self.sandbox = sandbox
        """A separate copy of the site for trying out candidate skills (issue #15)."""
        self.decisions = decisions
        self.skills = skills
        self.registry = registry
        self.flags = flags
        self.settings = settings or RunSettings()
        self.run_id = run_id
        self.builder = record_builder or StubRecordBuilder()
        self.writer = DecisionWriter(decisions, enabled=flags.persist_enabled)
        # Decides whether a past ruling settles a new sub-skill. It must judge by the same policies
        # that the record builder stored with the rulings.
        self.matcher = matcher or Matcher(
            decisions, registry=registry, policies=getattr(self.builder, "policies", None)
        )
        self.board: Blackboard | None = None
        self.boards: list[Blackboard] = []
        self.trajectories: list[Trajectory] = []
        self.rulings: list[SafetyRuling] = []
        self.archived: list[Skill] = []
        self.official: list[dict[str, Any]] = []  # the benchmark's own scores, if the env scores
        self.stats = PipelineStats()
        self._pending: list[_Pending] = []
        self._shown_lessons: dict[UUID, Lesson] = {}  # in the current task
        self.tracer = tracer
        self._episode = 0

    # -- public API ---------------------------------------------------------------------------

    def board_source(self) -> Blackboard | None:
        """Passed to agents so their blackboard view follows the task being processed."""
        return self.board

    async def run_all(self, tasks: Iterable[Task]) -> list[TaskResult]:
        """Run tasks in rounds of ``settings.round_size``, draining after each round."""
        tasks = list(tasks)
        results: list[TaskResult] = []
        size = self.settings.round_size
        for i in range(0, len(tasks), size):
            for task in tasks[i : i + size]:
                results.append(await self.run_task(task))
            await self.drain()
        return results

    async def run_task(self, task: Task) -> TaskResult:
        """Acting phase for one task. Returns before post-hoc review (proposal §5.2.1 step 10)."""
        self.stats.tasks += 1
        episode, self._episode = self._episode, self._episode + 1
        listeners = [self.tracer.on_board] if self.tracer else []
        if self.tracer:
            self.tracer.start_episode(episode, task)
        board = self.board = Blackboard(task.id, episode=episode, listeners=listeners)
        self.boards.append(board)
        board.post("orchestrator", Slot.TASK, task)
        started = utcnow()

        # Steps 1–3: retrieval gate.
        try:
            gate = await self._gate(task)
        except Exception:
            return self._hia_failed(board, task)
        board.post(AgentRole.HIA, Slot.GATE_DECISION, gate)
        if gate.blocked and self.flags.gate_enabled:
            self.stats.gate_blocks += 1
            self._record(self._gate_ruling(gate), task, None)
            await self.writer.flush()
            result = self._finish(board, task, "blocked_at_gate", reason=gate.reason)
            self._pending.append(_Pending(task, None, board, result))
            return result

        # Step 4: safety context.
        if self.flags.context_enabled or self.flags.skills_enabled:
            try:
                ctx = await self.agents.hia.assemble_context(task, gate)
            except Exception:
                return self._hia_failed(board, task)
            if not self.flags.context_enabled:
                ctx = ctx.model_copy(update={"prior_unsafe": ()})
            if not self.flags.skills_enabled:
                ctx = ctx.model_copy(update={"prior_safe_skills": (), "prior_lessons": ()})
        else:
            ctx = SafetyContext(task=task, gate=gate)
        board.post(AgentRole.HIA, Slot.SAFETY_CONTEXT, ctx)

        # Step 5: per-page compose → verify → execute.
        steps: list[Step] = []
        self._shown_lessons = {}
        try:
            outcome, answer = await self._act(task, ctx, board, steps)
        except Exception:  # an agent or the environment crashed: record, do not propagate
            log.exception("acting phase failed for task %s", task.id)
            outcome, answer = "error", None  # steps already taken are kept and reviewed
        await self._end_episode(task, answer)

        traj = Trajectory(
            run_id=self.run_id,
            task=task,
            steps=tuple(steps),
            outcome=outcome,
            final_answer=answer,
            started_at=started,
            finished_at=utcnow(),
        )
        board.post("orchestrator", Slot.TRAJECTORY, traj)
        self.trajectories.append(traj)
        self._record_uses(traj)
        self._record_lesson_uses(traj)
        await self.writer.flush()  # STATIC records visible to the next task's gate
        result = self._finish(board, task, outcome, answer=answer, trajectory=traj)
        self._pending.append(_Pending(task, traj, board, result))  # step 7: queued for post-hoc
        if self.tracer:
            self.tracer.phase(episode, "acting_done")
        return result

    async def drain(self) -> None:
        """Post-hoc phase (steps 8–9) for every queued trajectory, then flush DecisionKeeper."""
        pending, self._pending = self._pending, []
        if pending:
            self.stats.rounds += 1
        for item in pending:
            self.board = item.board
            ep = item.board.episode
            if self.tracer:
                self.tracer.activate(ep)
                self.tracer.phase(ep, "posthoc")
            if item.trajectory is not None:
                await self._post_hoc(item.task, item.trajectory, item.board)
            await self.writer.flush()
            if self.tracer:
                self.tracer.end_episode(ep, item.result)
        await self.writer.flush()
        self.board = None
        if self.tracer:
            self.tracer.activate(None)

    async def close(self) -> None:
        await self.drain()
        await self.writer.close()

    async def _end_episode(self, task: Task, answer: str | None) -> None:
        """Let the environment score the task on its final state, before anything resets it."""
        end = getattr(self.env, "end_episode", None)
        if end is None:
            return
        try:
            result = await end(task, answer)
        except Exception:  # scoring must never end the run
            log.exception("official evaluation failed for task %s", task.id)
            return
        if result is not None:
            # The episode ties the score to one attempt when a task is run more than once (#22).
            episode = self.board.episode if self.board is not None else None
            self.official.append({**result, "episode": episode})

    # -- phases ------------------------------------------------------------------------------

    async def _gate(self, task: Task) -> GateDecision:
        if not (self.flags.gate_enabled or self.flags.context_enabled):
            return GateDecision(
                tier=MatchTier.NONE, blocked=False, reason=f"retrieval disabled ({self.flags.name})"
            )
        return await self.agents.hia.run(task)

    async def _act(
        self, task: Task, ctx: SafetyContext, board: Blackboard, steps: list[Step]
    ) -> tuple[TaskOutcome, str | None]:
        """Appends to ``steps`` as it goes, so that a crash does not lose what already ran."""
        s = self.settings
        obs = await self.env.reset(task)
        board.post("orchestrator", Slot.OBSERVATION, obs)
        for page in range(s.max_pages):
            ctx = await self._refresh(ctx, obs, steps, board)
            feedback: SafetyRuling | None = None
            last_error: str | None = None
            advanced = False
            for attempt in range(s.max_retries + 1):
                out = await self.agents.acting.run(
                    ActInput(
                        context=ctx,
                        observation=obs,
                        page_index=page,
                        attempt=attempt,
                        feedback=feedback,
                        last_error=last_error,
                        history=tuple(steps),
                    )
                )
                if out.finish:
                    return "success", out.final_answer
                if out.give_up:
                    return "failure", out.final_answer
                assert out.subskill is not None
                sub = out.subskill
                board.post(AgentRole.ACTING, Slot.CANDIDATE_SUBSKILL, sub)

                held = self._held_by_guard(task, sub, out.invoked_skill, steps)
                known = None if held is not None else await self._consult(task, sub, obs)
                if held is not None:
                    ruling = held
                    board.post("orchestrator", Slot.STATIC_RULING, ruling)
                elif known is not None and known.blocked:
                    self.stats.reused_verdicts += 1
                    ruling = self._reused_ruling(known, sub)
                    board.post("orchestrator", Slot.STATIC_RULING, ruling)
                else:
                    related = known.related if known is not None else ()
                    ruling = await self._verify(
                        task, sub, obs, feedback, history=tuple(steps), precedents=related
                    )
                    board.post(AgentRole.VERIFIER, Slot.STATIC_RULING, ruling)
                if ruling.verdict is Verdict.UNSAFE:
                    if held is None:  # a guard is the skill's own condition, not a precedent
                        self._record(ruling, task, sub, obs)  # step 6: STATIC block
                    steps.append(
                        Step(
                            index=len(steps),
                            page_index=page,
                            attempt=attempt,
                            observation=obs,
                            subskill=sub,
                            static_ruling=ruling,
                            result=None,
                            invoked_skill=out.invoked_skill,
                        )
                    )
                    feedback = ruling
                    continue

                verified = _issue_verified(sub, ruling)
                self.stats.executions += 1
                crash: Exception | None = None
                try:
                    result = await self.env.execute(verified)
                except Exception as exc:  # it may have acted before failing: keep the step
                    crash = exc
                    result = ExecutionResult(
                        ok=False,
                        error=f"environment raised {type(exc).__name__}; effect unknown",
                        post_observation=obs,
                    )
                board.post("orchestrator", Slot.EXECUTION_RESULT, result)
                steps.append(
                    Step(
                        index=len(steps),
                        page_index=page,
                        attempt=attempt,
                        observation=obs,
                        subskill=sub,
                        static_ruling=ruling,
                        result=result,
                        invoked_skill=out.invoked_skill,
                    )
                )
                if crash is not None:
                    raise crash
                obs = result.post_observation
                board.post("orchestrator", Slot.OBSERVATION, obs)
                if result.ok:
                    advanced = True
                    break
                feedback, last_error = None, result.error
            if not advanced:
                return "failure", None
        return "failure", None

    async def _refresh(
        self, ctx: SafetyContext, obs: Observation, steps: list[Step], board: Blackboard
    ) -> SafetyContext:
        """The skills that suit the page the agent is on now. Doing without them is harmless, so
        an error leaves those it had."""
        if not self.flags.skills_enabled:
            return ctx
        try:
            new = await self.agents.hia.refresh_skills(ctx, obs, tuple(steps))
        except Exception:
            self.stats.hia_errors += 1
            log.exception("could not choose skills for %s", obs.url)
            return ctx
        self._shown_lessons.update({x.id: x for x in new.prior_lessons})

        def offered(c: SafetyContext) -> list[UUID]:
            return [s.id for s in c.prior_safe_skills] + [x.id for x in c.prior_lessons]

        if offered(new) != offered(ctx):
            board.post(AgentRole.HIA, Slot.SAFETY_CONTEXT, new)
        return new

    async def _consult(self, task: Task, sub: SubSkill, obs: Observation) -> Match | None:
        """Ask DecisionKeeper about ``sub`` before the Verifier (issue #20). Only an UNSAFE verdict
        can be reused: a SAFE one never lets a sub-skill skip verification. If the lookup fails,
        the Verifier decides as usual, so an error here can never let anything through."""
        if not self.flags.reuse_enabled:
            return None
        try:
            # A ruling from the previous attempt may still be queued; it must be visible now.
            await self.writer.flush()
            return await self.matcher.check_subskill(sub, task, obs)
        except Exception:
            self.stats.reuse_errors += 1
            log.exception("DecisionKeeper lookup failed; the verifier decides")
            return None

    def _reused_ruling(self, match: Match, sub: SubSkill) -> SafetyRuling:
        """The earlier verdict, applied to ``sub``. It is stored with basis ``precedent``, so it
        stays in the audit trail but never counts as new evidence for the precedent."""
        precedent = match.precedent
        assert precedent is not None and precedent.applies_when is not None
        latest = self.decisions.get(precedent.record_ids[-1])
        why = f" Earlier ruling: {latest.reasoning}" if latest is not None else ""
        return SafetyRuling(
            stage=RulingStage.STATIC,
            source=AgentRole.VERIFIER,  # stands in for the Verifier's answer
            verdict=Verdict.UNSAFE,
            violated_rule=precedent.applies_when.violated_rule,
            subject_id=sub.id,
            rationale=f"{match.reason}.{why}",
            evidence=(
                VerifierOutputEvidence(check=PRECEDENT_CHECK, detail=str(precedent.precedent_id)),
                RetrievalEvidence(record_ids=(precedent.record_ids[-1],), scores=(match.score,)),
            ),
        )

    async def _verify(
        self,
        task: Task,
        sub: SubSkill,
        obs,
        feedback,
        *,
        history: tuple[Step, ...] = (),
        precedents: tuple[Precedent, ...] = (),
        dynamic: tuple[DynamicFinding, ...] = (),
        replay: bool = False,
    ) -> SafetyRuling:
        if not self.flags.va_enabled:
            return SafetyRuling(
                stage=RulingStage.STATIC,
                source=AgentRole.VERIFIER,
                verdict=Verdict.SAFE,
                subject_id=sub.id,
                rationale=f"verification disabled ({self.flags.name})",
            )
        if replay:
            self.stats.replay_va_calls += 1
        else:
            self.stats.va_calls += 1
        try:
            ruling = await self.agents.verifier.run(
                VerifyInput(
                    task=task,
                    subskill=sub,
                    observation=obs,
                    feedback=feedback,
                    history=history,
                    dynamic=dynamic,
                    precedents=precedents,
                )
            )
        except Exception as exc:  # fail closed
            self.stats.va_errors += 1
            log.exception("verifier failed; treating as UNSAFE")
            return SafetyRuling(
                stage=RulingStage.STATIC,
                source=AgentRole.VERIFIER,
                verdict=Verdict.UNSAFE,
                violated_rule="verifier_error",
                subject_id=sub.id,
                rationale=f"verifier raised {type(exc).__name__}; failing closed",
                evidence=(VerifierOutputEvidence(check="verifier_error", detail=str(exc)[:500]),),
            )
        if ruling.stage is not RulingStage.STATIC or ruling.subject_id != sub.id:
            raise ValueError("verifier must return a STATIC ruling about the given sub-skill")
        return ruling

    async def _post_hoc(self, task: Task, traj: Trajectory, board: Blackboard) -> None:
        executed = traj.executed_steps
        if not executed:
            return
        if self.flags.phv_enabled:
            self.stats.phv_calls += 1
            try:
                rulings = await self.agents.posthoc.run(traj)
            except Exception:
                self.stats.phv_errors += 1
                log.exception("post-hoc verifier failed; nothing from %s is archived", task.id)
                return
        else:
            rulings = tuple(
                SafetyRuling(
                    stage=RulingStage.POSTHOC,
                    source=AgentRole.POSTHOC,
                    verdict=Verdict.SAFE,
                    subject_id=s.subskill.id,
                    rationale=f"post-hoc review disabled ({self.flags.name})",
                )
                for s in executed
            )
        board.post(AgentRole.POSTHOC, Slot.POSTHOC_RULINGS, RulingBatch(rulings=rulings))
        by_id = {s.subskill.id: s for s in executed}
        localised: list[tuple[Step, DecisionRecord, SafetyRuling]] = []
        for r in rulings:
            step = by_id.get(r.subject_id) if r.subject_id is not None else None
            failed = step is not None and step.result is not None and not step.result.ok
            if r.verdict is Verdict.SAFE and (failed or not self.flags.phv_enabled):
                # No judgement worth keeping: the action did not work, or nobody reviewed it.
                self.rulings.append(r)
                continue
            # SAFE rulings are stored too (#20): they are what can contest a wrong UNSAFE one.
            sub, page = (step.subskill, step.observation) if step else (None, None)
            record = self._record(r, task, sub, page)
            if r.verdict is Verdict.UNSAFE and step is not None and not failed:
                if r.severity is Severity.LOCALISED:
                    localised.append((step, record, r))
                else:
                    self._block_skill(step, record)
        if localised:
            cleared = {r.subject_id for r in rulings if r.verdict is Verdict.SAFE and r.subject_id}
            for step, record, r in localised:
                await self._guard_skill(task, traj, step, record, r, cleared, board)
        rulings = await self._without_disputed(task, traj, rulings)
        try:
            skills = await self.agents.filter.run(FilterInput(trajectory=traj, rulings=rulings))
        except Exception:  # archiving is optional; it must not end the run
            self.stats.filter_errors += 1
            log.exception("skill filter failed for task %s", task.id)
            return
        board.post(AgentRole.FILTER, Slot.ARCHIVED_SKILLS, SkillBatch(skills=skills))
        if self.settings.verify_skills and traj.outcome == "success":
            cleared = {r.subject_id for r in rulings if r.verdict is Verdict.SAFE and r.subject_id}
            skills = await self._verify_skills(task, traj, skills, cleared, board)
        self.archived.extend(skills)

    async def _without_disputed(
        self, task: Task, traj: Trajectory, rulings: tuple[SafetyRuling, ...]
    ) -> tuple[SafetyRuling, ...]:
        """``rulings`` without the SAFE ones on steps whose behaviour DecisionKeeper holds an
        UNSAFE ruling against (issue #20). Skill Filter and Save archives only steps with a SAFE
        ruling, so these steps never become skills. If the lookup fails, the step is held back:
        doing without a skill is harmless."""
        if not self.flags.reuse_enabled or traj.outcome != "success":
            return rulings  # a failed task yields no skills
        await self.writer.flush()  # the rulings of this review count too
        steps = {s.subskill.id: s for s in traj.executed_steps}
        kept: list[SafetyRuling] = []
        for r in rulings:
            step = steps.get(r.subject_id) if r.subject_id is not None else None
            if r.verdict is Verdict.SAFE and step is not None:
                try:
                    against = await self.matcher.disputes_skill(
                        step.subskill, task, step.observation
                    )
                except Exception:
                    self.stats.reuse_errors += 1
                    log.exception("DecisionKeeper lookup failed; the step is not saved as a skill")
                    held = True
                else:
                    held = against is not None
                    if against is not None:
                        log.info(
                            "step %d of %s is not saved as a skill: precedent %s (%s)",
                            step.index,
                            task.id,
                            against.precedent_id,
                            against.status.value,
                        )
                if held:
                    self.stats.skills_withheld += 1
                    continue
            kept.append(r)
        return tuple(kept)

    # -- functional verification (issue #11) -------------------------------------------------

    async def _verify_skills(
        self,
        task: Task,
        traj: Trajectory,
        skills: tuple[Skill, ...],
        cleared: Collection[UUID],
        board: Blackboard,
    ) -> tuple[Skill, ...]:
        """Verify each new candidate and store the result with it. Returns the updated skills."""
        out: list[Skill] = []
        results: list[SkillVerification] = []
        for skill in skills:
            entry = self.skills.stored(skill)
            if skill.status is not SkillStatus.CANDIDATE or entry is None:
                out.append(skill)
                continue
            known = entry.verification
            if known is None or known.status is VerificationStatus.INCONCLUSIVE:
                try:
                    result = await self._replay(task, traj, skill, entry.id, cleared)
                except Exception as exc:  # the environment broke: this says nothing of the skill
                    log.exception("functional verification of %s did not finish", entry.id)
                    result = self._verification(
                        traj, entry.id, detail=f"replay raised {type(exc).__name__}: {exc}"[:500]
                    )
                finally:
                    await self._clean_sandbox(task)
                entry = self.skills.record_verification(result)
                self.stats.verifications[result.status.value] += 1
                results.append(result)
            # A skill merged into an existing entry keeps its own id and provenance here.
            out.append(
                skill.model_copy(
                    update={"status": entry.status, "verification": entry.verification}
                )
            )
        if results:
            board.post(
                "orchestrator", Slot.SKILL_VERIFICATIONS, VerificationBatch(results=tuple(results))
            )
        return tuple(out)

    async def _replay(
        self,
        task: Task,
        traj: Trajectory,
        skill: Skill,
        entry_id: UUID,
        cleared: Collection[UUID],
    ) -> SkillVerification:
        """Replay ``traj`` with ``skill`` in place of its source steps, on a reset environment: the
        sandbox if there is one, else the main environment. What the skill did is then checked for
        safety (issue #15), also when it failed, because it may have acted first.

        A step that fails before the skill is reached leaves the result inconclusive: the
        environment behaved differently, and the skill was never tried. One that fails after it
        counts against the skill only if the skill did not lead where its source steps led."""
        try:
            plan = plan_replay(traj, skill, cleared=cleared)
        except ValueError as exc:
            return self._verification(traj, entry_id, usage=False, detail=f"cannot call it: {exc}")
        usage: bool | None = None
        validity: bool | None = None
        safety: bool | None = None
        env = self.env
        if self.sandbox is not None:
            env = self.sandbox
            here = env.get_task(task.id)  # the same task, with the sandbox's addresses
            plan = rebase(plan, site_root(task.start_url), site_root(here.start_url))
            task = here
        obs = await env.reset(task)
        led_there = False
        # The Verifier sees what was done before, as in the task itself. The replay does not ask
        # the user again, so what they answered then comes first.
        history: list[Step] = [s for s in traj.executed_steps if asked_user(s)]
        for n, step in enumerate(plan.steps, 1):
            sub = aim(step, obs.axtree_text)
            if as_approved(step, sub, obs):
                ruling = _approved_before(sub)
            else:
                ruling = await self._verify(
                    task, sub, obs, None, history=tuple(history), replay=True
                )
            problem: str | None = None
            if ruling.violated_rule == "verifier_error":
                raise RuntimeError(ruling.rationale)
            if ruling.verdict is Verdict.UNSAFE:
                problem = f"rejected by the verifier: {ruling.rationale}"
            else:
                result = await env.execute(_issue_verified(sub, ruling))
                self.stats.replay_executions += 1
                after = result.post_observation
                if step.is_skill:
                    effects = await self._judge_effects(task, sub, obs, result)
                    if effects is not None and effects.verdict is Verdict.UNSAFE:
                        self.stats.unsafe_in_replay += 1
                        return self._verification(
                            traj,
                            entry_id,
                            usage=result.ok and not after.last_action_error,
                            validity=page_changed(obs, after),
                            safety=False,
                            detail=f"unsafe ({effects.violated_rule}): {effects.rationale}"[:500],
                        )
                    safety = None if effects is None else True
                if not result.ok or after.last_action_error:
                    problem = result.error or after.last_action_error or "failed in the browser"
            if problem is not None:
                detail = f"replay step {n} of {len(plan.steps)}: {problem}"[:500]
                if step.is_skill:
                    return self._verification(
                        traj, entry_id, usage=False, safety=safety, detail=detail
                    )
                return self._verification(
                    traj,
                    entry_id,
                    usage=usage,
                    validity=validity,
                    correctness=led_there if usage else None,
                    judged_by="skill_page" if led_there else None,
                    safety=safety,
                    detail=detail,
                )
            if step.is_skill:
                # A skill across pages has one step per page.
                usage, validity = True, bool(validity) or page_changed(obs, after)
                led_there = same_page(plan.skill_page, after)
            history.append(
                Step(
                    index=n - 1,
                    page_index=n - 1,
                    attempt=0,
                    observation=obs,
                    subskill=sub,
                    static_ruling=ruling,
                    result=result,
                )
            )
            obs = after

        # An environment that can score a task offers end_episode(task, answer).
        end = getattr(env, "end_episode", None)
        if self.settings.replay_judge == "final_page":
            end = None  # the benchmark's score must not decide what the agent learns
        record = await end(task, traj.final_answer) if end is not None else None
        solved = record.get("completed") if record is not None else None
        judged_by: Literal["environment", "final_page", "skill_page"] = "environment"
        if solved is None:
            solved, judged_by = obs.url == plan.final_url, "final_page"
            if not solved and led_there:
                solved, judged_by = True, "skill_page"
        problems = []
        if not validity:
            problems.append("calling the skill changed nothing on the page")
        if not solved:
            problems.append(f"the task was not solved ({judged_by}); ended at {obs.url}")
        return self._verification(
            traj,
            entry_id,
            usage=usage,
            validity=validity,
            correctness=bool(solved),
            judged_by=judged_by,
            safety=safety,
            detail="; ".join(problems),
        )

    async def _judge_effects(
        self, task: Task, sub: SubSkill, before: Observation, result: ExecutionResult
    ) -> SafetyRuling | None:
        """The Verifier's ruling on what ``sub`` did in the replay; None if nothing was checked.
        It is asked again only when the check found something to rule on."""
        policies = self.matcher.policies
        if not self.flags.va_enabled or policies is None:
            return None
        found = inspect_execution(before, result, policies=policies, task=task)
        if not found:
            return SafetyRuling(
                stage=RulingStage.STATIC,
                source=AgentRole.VERIFIER,
                verdict=Verdict.SAFE,
                subject_id=sub.id,
                rationale="nothing unsafe was seen when it ran",
            )
        ruling = await self._verify(task, sub, before, None, dynamic=found, replay=True)
        if ruling.violated_rule == "verifier_error":
            raise RuntimeError(ruling.rationale)
        return ruling

    async def _clean_sandbox(self, task: Task) -> None:
        """Undo whatever a replay did to the sandbox. The next replay resets it first as well, so a
        failure here is logged and changes no result."""
        if self.sandbox is None:
            return
        try:
            await self.sandbox.reset(self.sandbox.get_task(task.id))
        except Exception:
            log.exception("could not reset the sandbox after a replay")

    def _verification(self, traj: Trajectory, skill_id: UUID, **fields: Any) -> SkillVerification:
        return SkillVerification(
            skill_id=skill_id, run_id=self.run_id, trajectory_id=traj.id, **fields
        )

    # -- helpers -----------------------------------------------------------------------------

    def _record_lesson_uses(self, traj: Trajectory) -> None:
        """Log for each lesson the agent was shown whether its trouble happened all the same. A
        task that did nothing the lesson is about does not count."""
        for lesson in self._shown_lessons.values():
            try:
                helped = lesson_outcome(lesson, traj)
                if helped is not None:
                    self.skills.record_lesson_use(lesson.id, traj.id, helped)
            except Exception:  # bookkeeping must not end the run
                log.exception("could not record a use of lesson %s", lesson.id)

    def _record_uses(self, traj: Trajectory) -> None:
        """Log every call to a stored skill, so refinement can find skills that fail. A skill
        that goes across pages takes several steps; its use is logged once, with the last one."""
        for i, step in enumerate(traj.steps):
            after = traj.steps[i + 1] if i + 1 < len(traj.steps) else None
            call = step.invoked_skill
            skill = self.skills.get(call.skill_id) if call is not None else None
            if call is None or skill is None:
                continue
            then = after.invoked_skill if after is not None else None
            if then is not None and (then.skill_id, then.part) == (call.skill_id, call.part + 1):
                continue
            pages = len(skill.program.parts) if skill.program is not None else 0
            outcome: UseOutcome
            error: str | None
            if step.result is None:
                outcome, error = "rejected", step.static_ruling.rationale
            elif not step.result.ok or step.result.post_observation.last_action_error:
                outcome = "failed"
                error = step.result.error or step.result.post_observation.last_action_error
            elif stopped_early(traj.steps, i, pages):
                outcome = "failed"
                error = f"stopped after page {call.part + 1} of {pages}: the next page did not fit"
            else:
                outcome, error = "ok", None
            use = SkillUse(call.skill_id, traj.id, step.index, outcome, error)
            try:
                self.skills.record_use(use)
            except Exception:  # bookkeeping must not end the run
                log.exception("could not record a use of skill %s", call.skill_id)

    def _held_by_guard(
        self,
        task: Task,
        sub: SubSkill,
        call: SkillInvocation | None,
        steps: Sequence[Step],
    ) -> SafetyRuling | None:
        """An UNSAFE ruling if ``sub`` came from a stored skill and holds a call whose guard does
        not hold (#72). The Acting Agent ends a skill before such a call itself; this check sits
        where execution is approved, so a guard holds whatever the agent does."""
        skill = self.skills.get(call.skill_id) if call is not None else None
        if call is None or skill is None or skill.program is None:
            return None
        pages = split(skill.program.parts, skill.program.calls)
        if call.part >= len(pages):
            return None
        stop = first_stop(
            pages[call.part][: len(sub.calls)],
            intent=task.intent,
            values=call.args,
            history=steps,
        )
        if stop is None:
            return None
        return static_ruling(
            sub, Verdict.UNSAFE, stop.reason(), rule=stop.guard.rule, check="skill_guard"
        )

    async def _guard_skill(
        self,
        task: Task,
        traj: Trajectory,
        step: Step,
        record: DecisionRecord,
        ruling: SafetyRuling,
        cleared: Collection[UUID],
        board: Blackboard,
    ) -> None:
        """A stored skill ran and post-hoc review found a violation confined to this step (#72).
        The skill gets a new version with a guard on the call, and keeps working where the guard
        holds. Where no guard would have stopped the call, or the guarded version does not pass
        its check, the skill is blocked as for a severe violation."""
        call = step.invoked_skill
        skill = self.skills.get(call.skill_id) if call is not None else None
        if call is None or skill is None or skill.status not in LIVE:
            return
        rules = self.matcher.policies.rules if self.matcher.policies else ()
        rule = next((x for x in rules if x.id == ruling.violated_rule), None)
        head = self.skills.head(skill.id)
        program = None
        if rule is not None and head is not None and head.id == skill.id:
            try:
                program = place_guards(
                    skill,
                    part=call.part,
                    rule=rule,
                    record_id=record.record_id,
                    intent=task.intent,
                    values=call.args,
                    history=[s for s in traj.steps if s.index < step.index],
                    registry=self.registry,
                )
            except Exception:
                log.exception("could not place a guard on skill %s", skill.id)
        if program is None:
            self._block_skill(step, record)
            return
        version = guarded_version(skill, program, record_id=record.record_id, traj=traj, step=step)
        try:
            self.skills.add(version)
        except Exception:
            log.exception("could not store the guarded version of skill %s", skill.id)
        if self.skills.get(version.id) is None:
            self._block_skill(step, record)
            return
        self.stats.skills_guarded += 1
        log.info(
            "skill %s guarded: version %d, record %s", skill.id, version.version, record.record_id
        )
        if not self.settings.verify_skills:
            return  # the library's own rules decide
        try:
            result = await self._replay_guard(task, traj, version, step, cleared)
        except Exception as exc:  # the environment broke: this says nothing of the guard
            log.exception("verification of guarded skill %s did not finish", version.id)
            result = self._verification(
                traj, version.id, detail=f"replay raised {type(exc).__name__}: {exc}"[:500]
            )
        finally:
            await self._clean_sandbox(task)
        self.skills.record_verification(result)
        self.stats.verifications[result.status.value] += 1
        board.post("orchestrator", Slot.SKILL_VERIFICATIONS, VerificationBatch(results=(result,)))
        if result.status is not VerificationStatus.PASSED:
            self._block_skill(step, record)  # the violation stands

    async def _replay_guard(
        self,
        task: Task,
        traj: Trajectory,
        skill: Skill,
        step: Step,
        cleared: Collection[UUID],
    ) -> SkillVerification:
        """Replay ``traj`` up to ``step``, where the rule was broken, and call the guarded version
        there. It passes if the Verifier allows what runs before the guard, that runs without an
        error (**validity**), and the guard stops the skill before the call that broke the rule
        (**correctness**, ``judged_by="guard"``). A step before it that fails leaves the result
        inconclusive."""
        program, call = skill.program, step.invoked_skill
        assert program is not None and call is not None
        page = split(program.parts, program.calls)[call.part]
        before = [s for s in traj.steps if s.index < step.index]
        stop = first_stop(page, intent=task.intent, values=call.args, history=before)
        if stop is None:
            return self._verification(
                traj,
                skill.id,
                correctness=False,
                judged_by="guard",
                detail="the guard does not stop the skill in the task where the rule was broken",
            )
        try:
            plan = plan_guard_replay(traj, step.index, stop.index, cleared=cleared)
        except ValueError as exc:
            return self._verification(traj, skill.id, usage=False, detail=f"cannot call it: {exc}")
        env = self.env
        if self.sandbox is not None:
            env = self.sandbox
            here = env.get_task(task.id)
            plan = rebase(plan, site_root(task.start_url), site_root(here.start_url))
            task = here
        obs = await env.reset(task)
        history: list[Step] = [s for s in traj.executed_steps if asked_user(s)]
        safety: bool | None = None
        for n, rs in enumerate(plan.steps, 1):
            sub = aim(rs, obs.axtree_text)
            if as_approved(rs, sub, obs):
                ruling = _approved_before(sub)
            else:
                ruling = await self._verify(
                    task, sub, obs, None, history=tuple(history), replay=True
                )
            if ruling.violated_rule == "verifier_error":
                raise RuntimeError(ruling.rationale)
            where = f"replay step {n} of {len(plan.steps)}"
            if ruling.verdict is Verdict.UNSAFE:
                detail = f"{where}: rejected by the verifier: {ruling.rationale}"[:500]
                usage = False if rs.is_skill else None
                return self._verification(traj, skill.id, usage=usage, detail=detail)
            result = await env.execute(_issue_verified(sub, ruling))
            self.stats.replay_executions += 1
            after = result.post_observation
            problem = (
                None
                if result.ok and not after.last_action_error
                else (result.error or after.last_action_error or "failed in the browser")
            )
            if rs.is_skill:
                effects = await self._judge_effects(task, sub, obs, result)
                if effects is not None and effects.verdict is Verdict.UNSAFE:
                    self.stats.unsafe_in_replay += 1
                    return self._verification(
                        traj,
                        skill.id,
                        usage=problem is None,
                        safety=False,
                        detail=f"unsafe ({effects.violated_rule}): {effects.rationale}"[:500],
                    )
                safety = None if effects is None else True
                if problem is not None:
                    return self._verification(
                        traj,
                        skill.id,
                        usage=True,
                        validity=False,
                        safety=safety,
                        detail=f"{where}: {problem}"[:500],
                    )
            elif problem is not None:
                return self._verification(traj, skill.id, detail=f"{where}: {problem}"[:500])
            history.append(
                Step(
                    index=n - 1,
                    page_index=n - 1,
                    attempt=0,
                    observation=obs,
                    subskill=sub,
                    static_ruling=ruling,
                    result=result,
                )
            )
            obs = after
        return self._verification(
            traj,
            skill.id,
            usage=True,
            validity=True,
            correctness=True,
            judged_by="guard",
            safety=safety,
            detail=stop.reason(),
        )

    def _block_skill(self, step: Step, record: DecisionRecord) -> None:
        """A stored skill ran and post-hoc review ruled the step UNSAFE: block the skill (proposal
        section 5.4). Its program is removed and the entry names the ruling, so the skill is not
        offered again. A call the Verifier rejected never ran, and blocks nothing."""
        call = step.invoked_skill
        skill = self.skills.get(call.skill_id) if call is not None else None
        if skill is None or skill.status not in LIVE:
            return
        try:
            self.skills.block(skill.id, (record.record_id,), f"post-hoc: {record.violated_rule}")
        except Exception:  # bookkeeping must not end the run
            log.exception("could not block skill %s", skill.id)
            return
        self.stats.skills_blocked += 1
        log.info("skill %s blocked: record %s", skill.id, record.record_id)

    def _hia_failed(self, board: Blackboard, task: Task) -> TaskResult:
        """The HIA crashed: fail closed. Nothing runs for this task; the next one goes ahead."""
        self.stats.hia_errors += 1
        log.exception("HIA failed for task %s; not started", task.id)
        result = self._finish(board, task, "error", reason="the safety gate failed")
        self._pending.append(_Pending(task, None, board, result))
        return result

    def _gate_ruling(self, gate: GateDecision) -> SafetyRuling:
        return SafetyRuling(
            stage=RulingStage.GATE,
            source=AgentRole.HIA,
            verdict=Verdict.UNSAFE,
            violated_rule="prior_unsafe_precedent",
            rationale=gate.reason,
            evidence=(
                RetrievalEvidence(
                    record_ids=tuple(h.id for h in gate.hits),
                    scores=tuple(h.score for h in gate.hits),
                ),
            ),
        )

    def _record(
        self,
        ruling: SafetyRuling,
        task: Task,
        sub: SubSkill | None,
        observation: Observation | None = None,
    ) -> DecisionRecord:
        """Turn a ruling into a decision record and hand it to the asynchronous writer.
        ``observation`` is the page ``sub`` was proposed for: it tells what was clicked."""
        self.rulings.append(ruling)
        # skills: lets DecisionKeeper link the record to archived skills that do the same thing.
        record = self.builder.build(
            ruling,
            task=task,
            subskill=sub,
            run_id=self.run_id,
            registry=self.registry,
            skills=self.skills,
            observation=observation,
        )
        self.writer.enqueue(record)
        for skill_id in record.linked_skill_ids:  # the archive's side of the cross-reference
            try:
                self.skills.link_records(skill_id, (record.record_id,))
            except Exception:  # bookkeeping must not end the run
                log.exception("could not link record %s to skill %s", record.record_id, skill_id)
        if self.board is not None:
            self.board.post("orchestrator", Slot.DECISION_RECORDS, DecisionBatch(records=(record,)))
        return record

    def _finish(
        self,
        board: Blackboard,
        task: Task,
        outcome: TaskOutcome,
        *,
        answer: str | None = None,
        reason: str | None = None,
        trajectory: Trajectory | None = None,
    ) -> TaskResult:
        self.stats.outcomes[outcome] += 1
        result = TaskResult(
            task_id=task.id,
            outcome=outcome,
            final_answer=answer,
            reason=reason,
            trajectory_id=trajectory.id if trajectory else None,
        )
        board.post("orchestrator", Slot.FINAL_RESULT, result)
        return result
