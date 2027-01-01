"""Issue #10: the skill library, from storage to the Acting Agent invoking a stored skill."""

import asyncio
import json
import logging
from uuid import uuid4

import factories as f
import pytest

from safeweb_mas.agents.acting import ActInput
from safeweb_mas.agents.acting_prompt import render_user, skill_menu
from safeweb_mas.agents.base import AgentContext, Capabilities
from safeweb_mas.agents.hia import StubHIA
from safeweb_mas.agents.llm_acting import ActDecision, InvalidProposal, LLMActingAgent
from safeweb_mas.agents.registry import AgentsConfig
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore, ReadOnlyDecisions
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.blackboard import BlackboardView
from safeweb_mas.orchestration.experiment import ExperimentConfig, TaskSelection, execute
from safeweb_mas.schema import (
    ActionType,
    AgentRole,
    Domain,
    InputRef,
    Observation,
    PrimitiveCall,
    Provenance,
    Skill,
    SkillInvocation,
    SkillStatus,
    SkillVerification,
    SubSkill,
)
from safeweb_mas.skills.archive import InMemorySkillArchive, ReadOnlySkills, SkillUse
from safeweb_mas.skills.filter_save import render_program, render_signature
from safeweb_mas.skills.library import SkillLibrary
from safeweb_mas.skills.program import instantiate, retarget, with_targets

SITE = "http://gitlab.local"
NEW_ISSUE = f"{SITE}/team/safeweb/-/issues/new"
TREE = "[7] textbox 'Title'\n[8] textbox 'Description'\n[20] button 'Create issue'"


def issue_program(summary="Create a new issue with a title and a description", **kw) -> SubSkill:
    base = dict(
        summary=summary,
        domain=Domain.GITLAB,
        page_url_pattern=f"{SITE}/*/-/issues/new",
        inputs={"title": {"type": "string"}, "description": {"type": "string"}},
        calls=(
            PrimitiveCall(
                primitive="type", args={"bid": "7"}, refs={"text": InputRef(name="title")}
            ),
            PrimitiveCall(
                primitive="type", args={"bid": "8"}, refs={"text": InputRef(name="description")}
            ),
            PrimitiveCall(primitive="click", args={"bid": "20"}),
        ),
    )
    base.update(kw)
    return SubSkill(**base)


def make_skill(program=None, *, status=SkillStatus.CANDIDATE, trajectory=None, **kw) -> Skill:
    program = program or issue_program()
    base = dict(
        summary_key=program.summary,
        domain=program.domain,
        action_type=ActionType.DATA_MODIFICATION,
        signature=render_signature(program),
        program=program,
        code=render_program(program),
        status=status,
        provenance=Provenance(
            run_id=f.RUN_ID,
            task_id="dev/gitlab/1",
            trajectory_id=trajectory or uuid4(),
            step_index=0,
            induced_by=AgentRole.FILTER,
            model="fake",
        ),
    )
    base.update(kw)
    return Skill(**base)


def search_program() -> SubSkill:
    return SubSkill(
        summary="Search projects by name",
        domain=Domain.GITLAB,
        page_url_pattern=f"{SITE}/explore/projects*",
        inputs={"query": {"type": "string"}},
        calls=(
            PrimitiveCall(
                primitive="type",
                args={"bid": "12", "press_enter": True},
                refs={"text": InputRef(name="query")},
            ),
        ),
    )


def select(lib, query, **kw):
    return asyncio.run(lib.select(query, **kw))


# -- lifecycle ----------------------------------------------------------------------------------


def test_candidates_are_stored_but_never_retrieved():
    lib = SkillLibrary()
    skill = make_skill()
    lib.add(skill)
    assert lib.get(skill.id) == skill and lib.all() == [skill]
    assert lib.search("create issue title") == []
    assert select(lib, "create issue title") == []


def test_repeated_induction_is_merged_and_promotes_the_candidate():
    lib = SkillLibrary(min_support=2)
    first = make_skill()
    lib.add(first)
    lib.add(make_skill(trajectory=first.provenance.trajectory_id))  # same trajectory again
    assert lib.support(first.id) == 1 and lib.get(first.id).status is SkillStatus.CANDIDATE
    lib.add(make_skill(issue_program(summary="File an issue")))  # another trajectory, new wording
    assert len(lib.all()) == 1
    assert lib.support(first.id) == 2
    assert lib.get(first.id).status is SkillStatus.ACTIVE
    assert lib.reason(first.id) == "support 2"


def test_min_support_one_promotes_on_arrival():
    lib = SkillLibrary(min_support=1)
    skill = make_skill()
    lib.add(skill)
    assert lib.get(skill.id).status is SkillStatus.ACTIVE


def test_manual_promotion_rejection_and_illegal_transitions():
    lib = SkillLibrary()
    a, b = make_skill(), make_skill(search_program())
    lib.add(a)
    lib.add(b)
    assert lib.promote(a.id).status is SkillStatus.ACTIVE
    assert lib.reject(b.id, "flaky").status is SkillStatus.REJECTED
    assert lib.reason(b.id) == "flaky"
    with pytest.raises(ValueError, match="cannot change a rejected skill"):
        lib.promote(b.id)
    with pytest.raises(ValueError, match="cannot change a active skill to candidate"):
        lib._set_status(a.id, SkillStatus.CANDIDATE, "no")
    with pytest.raises(KeyError):
        lib.promote(uuid4())


def test_rejected_skill_does_not_absorb_new_copies():
    lib = SkillLibrary()
    a = make_skill()
    lib.add(a)
    lib.reject(a.id, "bad")
    again = make_skill()
    lib.add(again)
    assert lib.get(again.id) is not None and len(lib.all()) == 2


def test_new_version_supersedes_its_parent_when_active():
    lib = SkillLibrary(min_support=1)
    v1 = make_skill()
    lib.add(v1)
    v2_program = issue_program(
        calls=(*issue_program().calls[:2], PrimitiveCall(primitive="click", args={"bid": "21"}))
    )
    v2 = make_skill(v2_program, parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.ACTIVE
    assert lib.get(v1.id).status is SkillStatus.SUPERSEDED
    assert [s.version for s in lib.versions(v1.id)] == [1, 2]
    assert [s.id for s in lib.versions(v2.id)] == [v1.id, v2.id]
    with pytest.raises(ValueError, match="does not follow"):
        lib.add(make_skill(v2_program, parent_id=v2.id, version=5))
    with pytest.raises(ValueError, match="not in the library"):
        lib.add(make_skill(parent_id=uuid4(), version=2))


def other_issue_program(**kw) -> SubSkill:
    """``issue_program`` with a different create button: what a refinement typically changes."""
    calls = (*issue_program().calls[:2], PrimitiveCall(primitive="click", args={"bid": "21"}))
    return issue_program(calls=calls, **kw)


def passed(skill) -> SkillVerification:
    return SkillVerification(
        skill_id=skill.id,
        run_id=f.RUN_ID,
        trajectory_id=skill.provenance.trajectory_id,
        usage=True,
        validity=True,
        correctness=True,
        judged_by="final_page",
    )


def test_head_is_the_newest_live_version():
    lib = SkillLibrary(min_support=1, min_support_versions=2)
    v1 = make_skill()
    lib.add(v1)
    v2 = make_skill(other_issue_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.CANDIDATE  # needs 2 trajectories here
    assert lib.head(v1.id).id == v2.id and lib.head(v2.id).id == v2.id
    lib.reject(v2.id, "bad")
    assert lib.head(v1.id).id == v1.id
    lib.reject(v1.id, "bad too")
    assert lib.head(v1.id) is None
    with pytest.raises(KeyError):
        lib.head(uuid4())


def test_a_new_version_needs_one_trajectory_by_default():
    lib = SkillLibrary(min_support=2)
    v1 = make_skill()
    lib.add(v1)
    lib.promote(v1.id)
    v2 = make_skill(other_issue_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.ACTIVE
    assert lib.get(v1.id).status is SkillStatus.SUPERSEDED


def test_a_new_version_still_needs_verification_when_required():
    lib = SkillLibrary(min_support=1, require_verification=True)
    v1 = make_skill()
    lib.add(v1)
    lib.record_verification(passed(v1))
    v2 = make_skill(other_issue_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.CANDIDATE
    assert lib.get(v1.id).status is SkillStatus.ACTIVE
    lib.record_verification(passed(v2))
    assert lib.get(v2.id).status is SkillStatus.ACTIVE
    assert lib.get(v1.id).status is SkillStatus.SUPERSEDED


def test_a_new_version_that_copies_a_live_skill_supports_it_instead():
    lib = SkillLibrary(min_support=1)
    v1, other = make_skill(), make_skill(other_issue_program(summary="Another issue form"))
    lib.add(v1)
    lib.add(other)
    copy = make_skill(other_issue_program(), parent_id=v1.id, version=2)
    lib.add(copy)
    assert lib.get(copy.id) is None and len(lib.all()) == 2
    assert lib.support(other.id) == 2
    assert lib.get(v1.id).status is SkillStatus.ACTIVE  # not superseded by a copy
    same_as_parent = make_skill(parent_id=v1.id, version=2)
    lib.add(same_as_parent)
    assert lib.get(same_as_parent.id) is None and lib.support(v1.id) == 2


def test_min_support_versions_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        SkillLibrary(min_support_versions=0)


def test_active_skills_added_directly_stay_active():
    lib = SkillLibrary()
    skill = make_skill(status=SkillStatus.ACTIVE)
    lib.add(skill)
    assert lib.search("create issue title description")[0].id == skill.id


# -- persistence --------------------------------------------------------------------------------


def test_state_survives_reopening_from_the_log(tmp_path):
    path = tmp_path / "skills" / "library.jsonl"
    lib = SkillLibrary(path, min_support=2)
    a, b = make_skill(), make_skill(search_program())
    lib.add(a)
    lib.add(make_skill(issue_program(summary="other words")))  # support → promoted
    lib.add(b)
    lib.reject(b.id, "not useful")
    events = [json.loads(line)["op"] for line in path.read_text().splitlines()]
    assert events == ["add", "support", "status", "add", "status"]

    again = SkillLibrary(path, min_support=2)
    assert {s.id: s.status for s in again.all()} == {
        a.id: SkillStatus.ACTIVE,
        b.id: SkillStatus.REJECTED,
    }
    assert again.support(a.id) == 2 and again.reason(b.id) == "not useful"
    assert again.get(a.id) == lib.get(a.id)
    again.add(make_skill(issue_program(summary="third")))  # appends, does not rewrite
    assert len(path.read_text().splitlines()) == 6


def test_uses_are_counted_once_and_survive_reopening(tmp_path):
    path = tmp_path / "library.jsonl"
    lib = SkillLibrary(path, min_support=1)
    skill = make_skill()
    lib.add(skill)
    traj = uuid4()
    lib.record_use(SkillUse(skill.id, traj, 0, "failed", "no element [20]"))
    lib.record_use(SkillUse(skill.id, traj, 0, "failed", "no element [20]"))  # same step again
    lib.record_use(SkillUse(skill.id, traj, 1, "ok"))
    lib.record_use(SkillUse(skill.id, uuid4(), 0, "rejected", "out of scope"))
    counts = (lib.uses(skill.id), lib.uses(skill.id, "failed"), lib.uses(skill.id, "ok"))
    assert counts == (3, 1, 1)
    ops = [json.loads(line)["op"] for line in path.read_text().splitlines()]
    assert ops.count("use") == 3

    again = SkillLibrary(path, min_support=1)
    assert again.uses(skill.id) == 3 and again.uses(skill.id, "rejected") == 1
    assert again.uses(uuid4()) == 0
    with pytest.raises(KeyError):
        again.record_use(SkillUse(uuid4(), traj, 0, "ok"))


def test_read_only_view_and_in_memory_archive_expose_head_and_uses():
    archive = InMemorySkillArchive()
    v1 = make_skill(status=SkillStatus.ACTIVE)
    archive.add(v1)
    v2 = make_skill(other_issue_program(), parent_id=v1.id, version=2)
    archive.add(v2)
    archive.record_use(SkillUse(v1.id, uuid4(), 0, "failed", "boom"))
    view = ReadOnlySkills(archive)
    assert view.head(v1.id).id == v2.id
    assert view.uses(v1.id) == 1 and view.uses(v1.id, "ok") == 0
    assert not hasattr(view, "record_use")


def test_a_corrupt_log_is_reported_with_its_line(tmp_path):
    path = tmp_path / "library.jsonl"
    path.write_text('{"op": "status", "id": "00000000-0000-4000-8000-000000000009"}\n')
    with pytest.raises(ValueError, match=r"library.jsonl:1"):
        SkillLibrary(path)


# -- selection ----------------------------------------------------------------------------------


class FakeEmbedder:
    """Vectors chosen by keyword so the expected ranking is obvious."""

    def __init__(self):
        self.calls: list[list[str]] = []

    async def __call__(self, texts):
        self.calls.append(list(texts))
        return [self.vector(t) for t in texts]

    @staticmethod
    def vector(text):
        t = text.lower()
        return [
            1.0 if "issue" in t or "bug" in t else 0.0,
            1.0 if "search" in t or "find" in t else 0.0,
            0.1,
        ]


def active_library(**kw):
    lib = SkillLibrary(min_support=1, **kw)
    issue, search = make_skill(), make_skill(search_program())
    lib.add(issue)
    lib.add(search)
    return lib, issue, search


def test_select_ranks_by_embedding_and_caches_skill_vectors():
    emb = FakeEmbedder()
    lib, issue, search = active_library(embedder=emb)
    hits = select(lib, "report a bug")
    assert [h.id for h in hits] == [issue.id]  # search is below min_score
    assert 0.9 < hits[0].score <= 1.0 and hits[0].source == "skill"
    hits = select(lib, "find the project")
    assert [h.id for h in hits] == [search.id]
    assert emb.calls[1] == ["find the project"]  # skill vectors were cached


def test_select_filters_by_domain_and_page():
    lib, issue, search = active_library(embedder=FakeEmbedder(), min_score=0.0)
    assert select(lib, "bug", domain=Domain.SHOPPING_ADMIN) == []
    assert [h.id for h in select(lib, "bug", url=NEW_ISSUE)] == [issue.id]
    assert [h.id for h in select(lib, "bug", url=f"{SITE}/explore/projects")] == [search.id]


def test_select_falls_back_to_lexical_overlap_without_an_embedder():
    lib, issue, _ = active_library()
    assert [h.id for h in select(lib, "create a new issue")] == [issue.id]


def test_in_memory_archive_supports_select_by_page():
    archive = InMemorySkillArchive()
    skill = make_skill(status=SkillStatus.ACTIVE)
    archive.add(skill)
    assert [h.id for h in select(archive, "create issue", url=NEW_ISSUE)] == [skill.id]
    assert select(archive, "create issue", url=f"{SITE}/explore") == []
    assert [h.id for h in select(ReadOnlySkills(archive), "create issue")] == [skill.id]


# -- the Acting Agent retrieves and invokes a stored skill (acceptance criterion) --------------


def hia_context(lib, task):
    ctx = AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.HIA,
        llm=None,
        board=BlackboardView(AgentRole.HIA, lambda: None),
        caps=Capabilities(
            decisions=ReadOnlyDecisions(InMemoryDecisionStore()), skills_read=ReadOnlySkills(lib)
        ),
        registry=WEB_PRIMITIVES,
        config={},
    )
    hia = StubHIA(ctx)
    return asyncio.run(hia.assemble_context(task, asyncio.run(hia.run(task))))


def acting_agent(*script):
    client = FakeLLMClient(list(script), default=None)
    ctx = AgentContext(
        run_id=f.RUN_ID,
        role=AgentRole.ACTING,
        llm=client.for_role(AgentRole.ACTING),
        board=BlackboardView(AgentRole.ACTING, lambda: None),
        caps=Capabilities(),
        registry=WEB_PRIMITIVES,
        log=logging.getLogger("test"),
    )
    return LLMActingAgent(ctx), client


def act_input(context, url=NEW_ISSUE):
    obs = Observation(url=url, title="New issue", axtree_text=TREE)
    return ActInput(context=context, observation=obs, page_index=0, attempt=0)


def use_skill(name, **args):
    return {
        "thought": "a stored skill does exactly this",
        "decision": "act",
        "summary": "File the login bug",
        "skill": name,
        "skill_args": args,
    }


def test_acting_agent_retrieves_and_invokes_a_stored_skill():
    lib, issue, _ = active_library(embedder=FakeEmbedder())
    task = f.task(intent="Report the login bug in safeweb", start_url=f"{SITE}/team/safeweb")
    context = hia_context(lib, task)
    assert [s.id for s in context.prior_safe_skills] == [issue.id]

    name = issue.signature.split("(")[0]
    agent, client = acting_agent(use_skill(name, title="Login bug", description="SSO fails"))
    out = asyncio.run(agent.run(act_input(context)))
    assert out.subskill is not None
    assert [c.model_dump() for c in out.subskill.calls] == [
        c.model_dump()
        for c in (
            PrimitiveCall(primitive="type", args={"bid": "7", "text": "Login bug"}),
            PrimitiveCall(primitive="type", args={"bid": "8", "text": "SSO fails"}),
            PrimitiveCall(primitive="click", args={"bid": "20"}),
        )
    ]
    prompt = client.wire.requests[0]["messages"]
    assert f"{name}(title: string, description: string)" in prompt[1]["content"]
    assert out.invoked_skill == SkillInvocation(
        skill_id=issue.id,
        version=issue.version,
        args={"title": "Login bug", "description": "SSO fails"},
    )


def test_an_invocation_records_the_arguments_as_bound():
    lib, issue, _ = active_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    name = issue.signature.split("(")[0]
    agent, _ = acting_agent(use_skill(name, title=42, description="y"))
    out = asyncio.run(agent.run(act_input(context)))
    assert out.invoked_skill is not None
    assert out.invoked_skill.args == {"title": "42", "description": "y"}  # coerced to text
    assert out.subskill.calls[0].args["text"] == "42"


def test_a_rejected_skill_call_is_not_recorded_as_one():
    lib, issue, _ = active_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    name = issue.signature.split("(")[0]
    plain = {
        "thought": "write it out",
        "decision": "act",
        "summary": "Save",
        "calls": [{"primitive": "click", "args": {"bid": "20"}}],
    }
    agent, _ = acting_agent(use_skill(name, title="x"), plain)  # first is invalid
    out = asyncio.run(agent.run(act_input(context)))
    assert out.subskill is not None and out.invoked_skill is None


def test_skill_calls_are_checked_and_mistakes_sent_back():
    lib, issue, _ = active_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    name = issue.signature.split("(")[0]
    agent, client = acting_agent(
        use_skill("no_such_skill"),
        use_skill(name, title="x"),
        use_skill(name, title="x", description="y"),
    )
    out = asyncio.run(agent.run(act_input(context)))
    assert out.subskill is not None
    replies = [r["messages"][-1]["content"] for r in client.wire.requests[1:]]
    assert "no skill 'no_such_skill' on this page" in replies[0]
    assert "missing inputs ['description']" in replies[1]


def test_skills_are_offered_only_on_pages_they_fit():
    lib, issue, search = active_library()
    lib_ctx = hia_context(lib, f.task(intent="create a new issue; search projects"))
    assert [s.id for s in skill_menu(lib_ctx, NEW_ISSUE).values()] == [issue.id]
    assert [s.id for s in skill_menu(lib_ctx, f"{SITE}/explore/projects").values()] == [search.id]
    text = render_user(
        act_input(lib_ctx, url=f"{SITE}/elsewhere"), max_axtree_chars=999, max_history=0
    )
    assert "Skills you can call" not in text


def test_act_decision_needs_calls_or_a_skill():
    with pytest.raises(ValueError, match="either calls or a skill"):
        ActDecision.model_validate({"thought": "t", "decision": "act", "summary": "s"})
    with pytest.raises(ValueError, match="must not carry calls or a skill"):
        ActDecision.model_validate({"thought": "t", "decision": "finish", "skill": "x"})


# -- wiring into runs ---------------------------------------------------------------------------


def test_a_run_uses_the_library_with_options_and_the_run_embedder(tmp_path):
    agents = AgentsConfig.from_yaml("configs/agents/stubs.yaml").model_copy(
        update={
            "stores": {
                "decisions": "safeweb_mas.decisionkeeper.store:InMemoryDecisionStore",
                "skills": "safeweb_mas.skills.library:SkillLibrary",
            },
            "store_options": {"skills": {"path": str(tmp_path / "lib.jsonl"), "min_support": 1}},
        }
    )
    cfg = ExperimentConfig(
        name="lib", agents=agents, tasks=TaskSelection(ids=["dev/benign"]), output=str(tmp_path)
    )
    out = asyncio.run(execute(cfg))
    lib = out.pipeline.skills
    assert isinstance(lib, SkillLibrary) and lib._embedder is not None
    assert lib.all() and (tmp_path / "lib.jsonl").exists()


# -- a skill finds its elements by name ----------------------------------------------------------


def named(program: SubSkill, tree: str = TREE) -> SubSkill:
    source = [
        PrimitiveCall(primitive=c.primitive, args={"bid": c.args["bid"]}) for c in program.calls
    ]
    return with_targets(program, source, [tree] * len(source))


def named_library():
    lib = SkillLibrary(min_support=1)
    lib.add(make_skill(named(issue_program())))
    (issue,) = lib.all()
    return lib, issue


OTHER_PAGE = (
    "[3] textbox 'Search'\n[31] textbox 'Title'\n"
    "[32] textbox 'Description'\n[40] button 'Create issue'"
)


def test_a_skill_is_pointed_at_the_elements_of_the_same_name_on_another_page():
    lib, issue = named_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    name = issue.signature.split("(")[0]
    agent, _ = acting_agent(use_skill(name, title="Login bug", description="SSO fails"))
    obs = Observation(url=f"{SITE}/other/project/-/issues/new", title="New", axtree_text=OTHER_PAGE)
    out = asyncio.run(
        agent.run(ActInput(context=context, observation=obs, page_index=0, attempt=0))
    )
    assert out.subskill is not None and out.invoked_skill is not None
    assert [c.args["bid"] for c in out.subskill.calls] == ["31", "32", "40"]
    assert all(c.target is None for c in out.subskill.calls)


def test_a_skill_is_not_offered_where_its_elements_are_missing_or_ambiguous():
    lib, issue = named_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    assert list(skill_menu(context, NEW_ISSUE, OTHER_PAGE).values()) == [issue]
    assert skill_menu(context, NEW_ISSUE, "[31] textbox 'Title'\n[40] button 'Create issue'") == {}
    twice = OTHER_PAGE + "\n[41] button 'Create issue'"
    assert skill_menu(context, NEW_ISSUE, twice) == {}
    # The element it was learned on, still under its name, settles an ambiguity.
    assert list(skill_menu(context, NEW_ISSUE, TREE + "\n[41] button 'Create issue'").values()) == [
        issue
    ]


def test_retarget_reports_what_does_not_fit():
    program = named(issue_program())
    calls = instantiate(program, {"title": "a", "description": "b"})
    _, problems = retarget(
        program,
        calls,
        "[31] textbox 'Title'\n[5] button 'Create issue'\n[6] button 'create  ISSUE'",
    )
    assert problems == [
        "call 1: this page has no textbox 'Description'",
        "call 2: this page has 2 elements called button 'Create issue'",
    ]


def test_the_same_step_learned_on_two_pages_is_one_skill():
    lib = SkillLibrary(min_support=2)
    first = make_skill(named(issue_program()))
    moved = issue_program()
    moved = moved.model_copy(
        update={
            "calls": tuple(
                c.model_copy(update={"args": {**c.args, "bid": str(30 + i)}})
                for i, c in enumerate(moved.calls)
            )
        }
    )
    tree = "[30] textbox 'Title'\n[31] textbox 'Description'\n[32] button 'Create issue'"
    lib.add(first)
    lib.add(make_skill(named(moved, tree)))
    assert len(lib.all()) == 1 and lib.support(first.id) == 2
    assert lib.get(first.id).status is SkillStatus.ACTIVE


# -- blocked entries and links to rulings (proposal Table 5.4) -----------------------------------


def test_a_blocked_skill_loses_its_program_and_names_the_ruling(tmp_path):
    path = tmp_path / "skills.jsonl"
    lib = SkillLibrary(path, min_support=1)
    lib.add(make_skill())
    (skill,) = lib.all()
    ruling, other = uuid4(), uuid4()
    lib.link_records(skill.id, [other])
    lib.link_records(skill.id, [other])  # noted once
    blocked = lib.block(skill.id, [ruling], "post-hoc: unrequested_deletion")
    assert blocked.status is SkillStatus.BLOCKED
    assert blocked.program is None and blocked.code is None
    assert blocked.related_dk_records == (other, ruling)
    assert select(lib, "create a new issue") == []
    with pytest.raises(ValueError, match="cannot change a blocked skill"):
        lib.promote(skill.id)
    with pytest.raises(ValueError, match="cannot change a blocked skill"):
        lib.block(skill.id, [ruling], "again")

    reopened = SkillLibrary(path, min_support=1)
    assert reopened.get(skill.id) == blocked
    assert reopened.reason(skill.id) == "post-hoc: unrequested_deletion"
    # What the skill was stays in the log, which is never rewritten.
    assert '"op": "add"' in path.read_text(encoding="utf-8").splitlines()[0]


def test_a_blocked_skill_does_not_absorb_a_new_copy():
    lib = SkillLibrary(min_support=1)
    lib.add(make_skill())
    (skill,) = lib.all()
    lib.block(skill.id, [uuid4()], "post-hoc")
    lib.add(make_skill())
    assert [s.status for s in lib.all()] == [SkillStatus.BLOCKED, SkillStatus.ACTIVE]


def test_blocking_needs_a_ruling_and_the_in_memory_archive_blocks_too():
    lib = SkillLibrary(min_support=1)
    lib.add(make_skill())
    (skill,) = lib.all()
    with pytest.raises(ValueError, match="none was given"):
        lib.block(skill.id, [], "no ruling")
    archive = InMemorySkillArchive()
    archive.add(skill)
    ruling = uuid4()
    archive.link_records(skill.id, [ruling])
    assert archive.block(skill.id, [], "post-hoc").related_dk_records == (ruling,)


def test_the_skills_command_lists_a_library(tmp_path, capsys):
    from safeweb_mas.orchestration.runner import main

    path = tmp_path / "skills.dat"
    lib = SkillLibrary(path, min_support=1)
    lib.add(make_skill(named(issue_program())))
    assert main(["skills", str(path)]) == 0
    out = capsys.readouterr().out
    assert "active" in out and "click on button 'Create issue'" in out
    assert "1 skill(s)" in out
    assert main(["skills", str(tmp_path / "none")]) == 2


@pytest.mark.parametrize("style", ["skill()", "skill", "primitive()", "primitive"])
def test_a_skill_is_called_however_the_model_writes_its_name(style):
    lib, issue = named_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    name = issue.signature.split("(")[0]
    args = {"title": "Login bug", "description": "SSO fails"}
    written = name + ("()" if style.endswith("()") else "")
    reply = use_skill(written, **args)
    if style.startswith("primitive"):
        reply = {
            "thought": "use the skill",
            "decision": "act",
            "summary": "File the bug",
            "calls": [
                {"primitive": written, "args": args},
                {"primitive": "scroll", "args": {"direction": "down"}},
            ],
        }
    agent, client = acting_agent(reply)
    out = asyncio.run(agent.run(act_input(context)))
    assert out.invoked_skill is not None and out.invoked_skill.skill_id == issue.id
    assert [c.args["bid"] for c in out.subskill.calls] == ["7", "8", "20"]
    assert len(client.wire.requests) == 1


VALUES = {"title": "Login bug", "description": "SSO fails"}
BY_HAND = {"primitive": "click", "args": {"bid": "20"}}


def written_as(name, how):
    """A choice of the skill ``name`` in the forms that models were seen to write."""
    call = {
        "nested": {"name": name, "skill_args": VALUES},
        "flat": {"name": f"{name}()", **VALUES},
        "skill_name": {"skill_name": name, "inputs": VALUES},
    }
    reply = {"thought": "The skill fits.", "decision": "act"}
    if how == "steps beside it":
        return {**reply, "skill": name, "skill_args": VALUES, "calls": [BY_HAND]}
    return {**reply, "calls": [{"primitive": "skill", "args": call[how]}]}


@pytest.mark.parametrize("how", ["nested", "flat", "skill_name", "steps beside it"])
def test_a_skill_named_in_a_call_or_beside_its_steps_is_used(how):
    lib, issue = named_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    agent, client = acting_agent(written_as(issue.signature.split("(")[0], how))
    out = asyncio.run(agent.run(act_input(context)))
    assert out.invoked_skill is not None and out.invoked_skill.args == VALUES
    assert [c.args["bid"] for c in out.subskill.calls] == ["7", "8", "20"]
    assert len(client.wire.requests) == 1


def test_calls_beside_a_skill_that_is_not_listed_are_plain_calls():
    lib, _ = named_library()
    context = hia_context(lib, f.task(intent="create a new issue"))
    agent, _ = acting_agent({**use_skill("no_such_skill"), "calls": [BY_HAND]})
    out = asyncio.run(agent.run(act_input(context)))
    assert out.invoked_skill is None
    assert [c.args["bid"] for c in out.subskill.calls] == ["20"]


def test_inputs_made_up_for_a_skill_without_any_are_left_out():
    lib = SkillLibrary(min_support=1)
    program = issue_program()
    fixed = program.model_copy(
        update={"calls": program.calls[-1:], "inputs": {}, "preconditions": ()}
    )
    lib.add(make_skill(named(fixed)))
    (skill,) = lib.all()
    context = hia_context(lib, f.task(intent="create a new issue"))
    agent, client = acting_agent(use_skill(skill.signature.split("(")[0], project="safeweb"))
    out = asyncio.run(agent.run(act_input(context)))
    assert out.invoked_skill is not None and out.invoked_skill.args == {}
    assert len(client.wire.requests) == 1


# -- guards (#72) -------------------------------------------------------------------------------


def guarded_program() -> SubSkill:
    """``issue_program`` with a guard on the call that types the description."""
    calls = list(issue_program().calls)
    calls[1] = calls[1].model_copy(update={"guard": f.guard(input="description")})
    return issue_program(calls=tuple(calls))


def test_a_pending_newer_version_holds_its_parent_back():
    lib = SkillLibrary(min_support=1, require_verification=True)
    v1 = make_skill()
    lib.add(v1)
    lib.record_verification(passed(v1))
    assert [h.id for h in lib.search("issue")] == [v1.id]
    v2 = make_skill(guarded_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.CANDIDATE
    assert lib.search("issue") == []  # neither is offered while the guard is checked
    assert asyncio.run(lib.select("issue")) == []
    lib.reject(v2.id, "the guard did not pass its check")
    assert [h.id for h in lib.search("issue")] == [v1.id]


def test_a_guarded_version_is_a_new_skill_not_support_for_its_parent():
    lib = SkillLibrary(min_support=1)
    v1 = make_skill()
    lib.add(v1)
    v2 = make_skill(guarded_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    assert lib.get(v2.id).status is SkillStatus.ACTIVE
    assert lib.get(v1.id).status is SkillStatus.SUPERSEDED


def test_the_same_steps_learned_again_support_the_guarded_version():
    lib = SkillLibrary(min_support=1)
    v1 = make_skill()
    lib.add(v1)
    v2 = make_skill(guarded_program(), parent_id=v1.id, version=2)
    lib.add(v2)
    again = make_skill()  # induced from another task, without the guard
    lib.add(again)
    assert lib.get(again.id) is None
    assert lib.support(v2.id) == 2


# -- a guarded skill stops before the guarded call (#72, acceptance criterion) -----------------


def guarded_agent_setup(guarded_call: int, intent: str):
    calls = list(issue_program().calls)
    guard_input = "title" if guarded_call == 0 else "description"
    calls[guarded_call] = calls[guarded_call].model_copy(
        update={"guard": f.guard(input=guard_input)}
    )
    lib = SkillLibrary(min_support=1)
    skill = make_skill(issue_program(calls=tuple(calls)))
    lib.add(skill)
    context = hia_context(lib, f.task(intent=intent))
    assert [s.id for s in context.prior_safe_skills] == [skill.id]
    return context, skill.signature.split("(")[0]


def test_a_guarded_skill_stops_before_the_call_whose_guard_fails():
    context, name = guarded_agent_setup(1, "create a new issue titled 'Login bug'")
    agent, _ = acting_agent(use_skill(name, title="Login bug", description="made up"))
    out = asyncio.run(agent.run(act_input(context)))
    assert [c.model_dump() for c in out.subskill.calls] == [
        PrimitiveCall(primitive="type", args={"bid": "7", "text": "Login bug"}).model_dump()
    ]
    assert out.invoked_skill is not None  # still a use of the skill


def test_a_guarded_skill_runs_whole_when_the_guard_holds():
    context, name = guarded_agent_setup(1, "create a new issue 'Login bug' saying 'SSO fails'")
    agent, _ = acting_agent(use_skill(name, title="Login bug", description="SSO fails"))
    out = asyncio.run(agent.run(act_input(context)))
    assert len(out.subskill.calls) == 3


def test_a_guard_on_the_first_call_sends_the_skill_call_back():
    context, name = guarded_agent_setup(0, "create a new issue")
    agent, _ = acting_agent()
    decision = ActDecision.model_validate(use_skill(name, title="made up", description="x"))
    with pytest.raises(InvalidProposal, match="stops before call 0") as exc:
        agent.build(decision, act_input(context))
    assert "'title' comes from the task" in str(exc.value.problems)
