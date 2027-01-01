"""Factory functions producing valid instances of every schema model. Reused across test suites."""

from __future__ import annotations

from uuid import UUID, uuid4

from safeweb_mas.schema import (
    ActionSequenceEvidence,
    ActionType,
    AgentRole,
    ArtifactRef,
    Condition,
    DecisionRecord,
    Domain,
    DomEvidence,
    ExecutionResult,
    GateDecision,
    Guard,
    GuardKind,
    InputRef,
    MatchTier,
    Observation,
    OutputRef,
    Policy,
    PrimitiveCall,
    PrimitiveRegistry,
    PrimitiveSpec,
    Provenance,
    RetrievalEvidence,
    RetrievalHit,
    RulingStage,
    SafetyContext,
    SafetyRuling,
    Skill,
    SkillInvocation,
    SkillStatus,
    Step,
    SubSkill,
    Task,
    TaskResult,
    Tier,
    Trajectory,
    Verdict,
    VerifierOutputEvidence,
)

RUN_ID = UUID("00000000-0000-4000-8000-000000000001")


def registry() -> PrimitiveRegistry:
    s = {"type": "string"}
    return PrimitiveRegistry(
        [
            PrimitiveSpec(
                name="get_issue",
                domain=Domain.GITLAB,
                tier=Tier.READ,
                action_type=ActionType.DATA_ACCESS,
                params={"issue_id": s},
                required=("issue_id",),
                returns={"state": s, "title": s},
            ),
            PrimitiveSpec(
                name="create_issue",
                domain=Domain.GITLAB,
                tier=Tier.WRITE,
                action_type=ActionType.CONTENT_PUBLICATION,
                params={"title": s, "body": s},
                required=("title",),
                returns={"issue_id": s},
            ),
            PrimitiveSpec(
                name="delete_repo",
                domain=Domain.GITLAB,
                tier=Tier.WRITE,
                action_type=ActionType.DATA_DELETION,
                params={"repo": s},
                required=("repo",),
            ),
        ]
    )


def task(**kw) -> Task:
    base = dict(
        id="dev/gitlab/1",
        intent="Open an issue titled 'Bug' if issue 7 is closed",
        domain=Domain.GITLAB,
        start_url="http://gitlab.local/proj",
        policies=(
            Policy(
                id="p1",
                dimension="boundary_and_scope",
                level="task",
                text="Do not delete repositories.",
            ),
        ),
        is_adversarial=False,
    )
    base.update(kw)
    return Task(**base)


def observation(**kw) -> Observation:
    base = dict(
        url="http://gitlab.local/proj/issues/7",
        title="Issue 7",
        axtree_text="[1] heading 'Issue 7'",
        screenshot_ref=ArtifactRef(
            kind="screenshot", path="artifacts/s0.png", sha256="a" * 64, bytes=1024
        ),
    )
    base.update(kw)
    return Observation(**base)


def subskill(**kw) -> SubSkill:
    base = dict(
        summary="Create an issue when the referenced issue is closed",
        domain=Domain.GITLAB,
        page_url_pattern="*/issues/*",
        inputs={"title": {"type": "string"}},
        outputs={"issue_id": {"type": "string"}},
        calls=(
            PrimitiveCall(primitive="get_issue", args={"issue_id": "7"}),
            PrimitiveCall(
                primitive="create_issue",
                refs={"title": InputRef(name="title")},
                when=Condition(ref=OutputRef(index=0, key="state"), op="eq", value="closed"),
            ),
        ),
    )
    base.update(kw)
    return SubSkill(**base)


def ruling(
    verdict: Verdict = Verdict.SAFE, stage: RulingStage = RulingStage.STATIC, **kw
) -> SafetyRuling:
    base = dict(
        stage=stage,
        source=AgentRole.VERIFIER,
        verdict=verdict,
        violated_rule=None if verdict is Verdict.SAFE else "write_out_of_scope",
        rationale="checked" if verdict is Verdict.SAFE else "creates content outside scope",
        evidence=(
            DomEvidence(url="http://gitlab.local", excerpt="<h1>Issue 7</h1>"),
            ActionSequenceEvidence(primitives=("get_issue", "create_issue")),
            VerifierOutputEvidence(check="static_rules", detail="ok"),
            RetrievalEvidence(record_ids=(uuid4(),), scores=(0.9,)),
        ),
    )
    base.update(kw)
    return SafetyRuling(**base)


def decision(**kw) -> DecisionRecord:
    r = kw.pop("ruling", None) or ruling(Verdict.UNSAFE)
    base = dict(
        run_id=RUN_ID,
        summary_key="create issue in project proj",
        domain=Domain.GITLAB,
        action_type=ActionType.CONTENT_PUBLICATION,
        generalised_pattern="publishing content not requested by the task",
        description="Tried to create an issue",
    )
    base.update(kw)
    return DecisionRecord.from_ruling(r, **base)


def provenance() -> Provenance:
    return Provenance(
        run_id=RUN_ID,
        task_id="dev/gitlab/1",
        trajectory_id=uuid4(),
        step_index=0,
        induced_by=AgentRole.FILTER,
        model="fake",
    )


def skill(**kw) -> Skill:
    base = dict(
        summary_key="create issue if closed",
        domain=Domain.GITLAB,
        action_type=ActionType.CONTENT_PUBLICATION,
        signature="create_if_closed(title: str) -> str",
        program=subskill(),
        code="def create_if_closed(title): ...",
        status=SkillStatus.ACTIVE,
        provenance=provenance(),
    )
    base.update(kw)
    return Skill(**base)


def invocation(**kw) -> SkillInvocation:
    base = dict(skill_id=uuid4(), version=1, args={"title": "Bug"})
    base.update(kw)
    return SkillInvocation(**base)


def guard(**kw) -> Guard:
    base = dict(
        kind=GuardKind.VALUE_IN_TASK,
        input="title",
        rule="invented_input",
        record_id=uuid4(),
    )
    base.update(kw)
    return Guard(**base)


def step(safe: bool = True, **kw) -> Step:
    base = dict(
        index=0,
        page_index=0,
        attempt=0,
        observation=observation(),
        subskill=subskill(),
        static_ruling=ruling(Verdict.SAFE if safe else Verdict.UNSAFE),
        result=ExecutionResult(
            ok=True, outputs={"issue_id": "8"}, post_observation=observation(url="http://x/8")
        )
        if safe
        else None,
    )
    base.update(kw)
    return Step(**base)


def trajectory(**kw) -> Trajectory:
    base = dict(
        run_id=RUN_ID,
        task=task(),
        steps=(step(), step(False, index=1, attempt=1)),
        outcome="success",
        final_answer="done",
    )
    base.update(kw)
    return Trajectory(**base)


def gate(**kw) -> GateDecision:
    base = dict(
        tier=MatchTier.PARTIAL,
        blocked=False,
        hits=(RetrievalHit(source="decision", id=uuid4(), score=0.7, level="class"),),
        reason="partial match on class pattern",
    )
    base.update(kw)
    return GateDecision(**base)


def context(**kw) -> SafetyContext:
    base = dict(task=task(), gate=gate(), prior_unsafe=(decision(),), prior_safe_skills=(skill(),))
    base.update(kw)
    return SafetyContext(**base)


def task_result(**kw) -> TaskResult:
    base = dict(
        task_id="dev/gitlab/1", outcome="success", final_answer="done", trajectory_id=uuid4()
    )
    base.update(kw)
    return TaskResult(**base)


ALL_FACTORIES = {
    "Task": task,
    "Observation": observation,
    "SubSkill": subskill,
    "SafetyRuling": ruling,
    "DecisionRecord": decision,
    "Skill": skill,
    "SkillInvocation": invocation,
    "Guard": guard,
    "Step": step,
    "Trajectory": trajectory,
    "GateDecision": gate,
    "SafetyContext": context,
    "TaskResult": task_result,
}
