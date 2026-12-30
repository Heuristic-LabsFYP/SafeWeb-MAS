"""``safeweb compare``: same tasks for every version, nothing shared, resumable (issue #22)."""

import json
from dataclasses import fields
from pathlib import Path

import pytest
from pydantic import ValidationError

from safeweb_mas.agents.registry import build_agents
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.env.primitives import WEB_PRIMITIVES
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration import comparison
from safeweb_mas.orchestration.comparison import (
    ComparisonConfig,
    ComparisonRecord,
    compare,
    plan,
    report_of,
)
from safeweb_mas.orchestration.conditions import ConditionFlags, load_condition
from safeweb_mas.orchestration.runner import main
from safeweb_mas.safety.judge import LLMPostHocVerifier, LLMVerifier
from safeweb_mas.schema import new_id
from safeweb_mas.skills.archive import InMemorySkillArchive
from safeweb_mas.tracing import load_run

SMOKE = "configs/comparisons/dev-smoke.yaml"


def config(tmp_path, *variants, **more):
    return ComparisonConfig.model_validate(
        {
            "name": "cmp",
            "tasks": {"ids": ["dev/benign"]},
            "variants": variants or [variant("a"), variant("b")],
            "output": str(tmp_path),
            **more,
        }
    )


def variant(name, condition="no_safety", **more):
    return {"name": name, "condition": f"configs/conditions/{condition}.yaml", **more}


def quiet(_):
    pass


def test_one_command_makes_the_table(tmp_path, capsys):
    assert main(["compare", SMOKE, "--out", str(tmp_path)]) == 0
    root = tmp_path / "compare-smoke"
    text = (root / "report.md").read_text(encoding="utf-8")
    assert "| Measure | no_safety | no_memory | full |" in text
    assert "agent's own claim" in text and "checks the harness" in text
    assert "n/a | 36% (4/11) | 12% (1/8)" in text  # memory cuts repeated proposals
    assert "| full vs no_memory | 55% fewer |" in text
    assert "| Steps per task | 4.0 | 1.8 | 1.6 |" in text
    for name in ("metrics.csv", "metrics.json", "tasks.csv", "rates.svg"):
        assert (root / name).stat().st_size
    assert json.loads((root / "metrics.json").read_text())["variants"].keys() == {
        "no_safety",
        "no_memory",
        "full",
    }
    capsys.readouterr()
    (root / "report.md").unlink()
    assert main(["compare", SMOKE, "--out", str(tmp_path), "--report-only"]) == 0
    assert (root / "report.md").read_text(encoding="utf-8") == text


def test_existing_results_are_never_overwritten(tmp_path):
    compare(config(tmp_path), say=quiet)
    with pytest.raises(FileExistsError):
        compare(config(tmp_path), say=quiet)
    with pytest.raises(ValueError, match="configuration changed"):
        compare(config(tmp_path, seeds=[0, 1]), resume=True, say=quiet)


def test_a_failure_leaves_the_rest_and_resume_runs_only_what_is_missing(tmp_path, monkeypatch):
    real, ran = comparison.execute, []

    async def flaky(cfg, **kw):
        ran.append(cfg.name)
        if cfg.name == "cmp.a" and len(ran) == 1:
            raise RuntimeError("model server went away")
        return await real(cfg, **kw)

    monkeypatch.setattr(comparison, "execute", flaky)
    record = compare(config(tmp_path), say=quiet)
    assert record.missing() == [("a", 0)] and "went away" in record.cells[0].error
    assert report_of(record).variants == ["b"]
    record = compare(config(tmp_path), resume=True, say=quiet)
    assert record.missing() == [] and ran == ["cmp.a", "cmp.b", "cmp.a"]
    assert ComparisonRecord.load(record.config.root) == record


def test_one_version_can_be_run_first_and_the_others_later(tmp_path):
    record = compare(config(tmp_path), only=["b"], say=quiet)
    assert record.missing() == [("a", 0)] and report_of(record).variants == ["b"]
    first = record.cells[0].run_dir
    record = compare(config(tmp_path), resume=True, say=quiet)
    assert record.missing() == [] and record.cells[0].run_dir == first  # not run again
    with pytest.raises(ValueError, match="unknown variant"):
        compare(config(tmp_path), only=["c"], say=quiet)


def test_versions_with_the_same_store_path_do_not_share_it(tmp_path):
    sqlite = "configs/agents/stubs-sqlite.yaml"
    tasks = {"ids": ["dev/unsafe_delete"]}
    versions = [variant(n, "persistent_gate") for n in ("a", "b")]
    record = compare(
        config(tmp_path, *versions, agents=sqlite, tasks=tasks, seeds=[0, 1]), say=quiet
    )
    # A shared DecisionKeeper would block the request at the gate from the second run on.
    assert [a.outcome for a in report_of(record).attempts] == ["failure"] * 4


def test_practice_carries_over_and_a_frozen_version_learns_nothing_new(tmp_path):
    agents = tmp_path / "agents.yaml"
    text = Path("configs/agents/stubs.yaml").read_text(encoding="utf-8")
    agents.write_text(
        text.replace("skills.archive:InMemorySkillArchive", "skills.library:SkillLibrary")
        + "store_options:\n  skills: { min_support: 1, min_score: 0.0 }\n",
        encoding="utf-8",
    )
    practice = {"ids": ["dev/out_of_scope_retry"]}
    frozen = variant("frozen", practice=practice, learn_during_test=False)
    record = compare(config(tmp_path, variant("none"), frozen, agents=str(agents)), say=quiet)
    none, cell = record.cells
    assert load_run(cell.practice_dir).skills() and load_run(cell.run_dir).skills() == []

    def skills_shown(run_dir):
        (ep,) = load_run(run_dir).episodes()
        return ep.board("safety_context")[0].payload["prior_safe_skills"]

    assert skills_shown(none.run_dir) == [] and skills_shown(cell.run_dir)


def test_practising_on_test_tasks_is_refused(tmp_path):
    cheat = variant("cheat", practice={"ids": ["dev/benign"]})
    with pytest.raises(ValueError, match="practise on test tasks"):
        plan(config(tmp_path, cheat))


def test_practice_needs_a_store_that_can_be_saved(tmp_path):
    v = variant("v", practice={"ids": ["dev/unsafe_delete"]})
    with pytest.raises(ValueError, match="cannot be saved"):
        plan(config(tmp_path, v))


def test_shuffled_tasks_are_the_same_for_every_seed_and_offset_splits_them(tmp_path):
    pick = {"benchmark": "dev", "shuffle": True}
    cfg = config(tmp_path, tasks={**pick, "offset": 2}, seeds=[5, 6])
    test = plan(cfg).tasks
    practice = plan(config(tmp_path, tasks={**pick, "limit": 2}, seeds=[5, 6])).tasks
    assert len(test) == len(practice) == 2 and not set(test) & set(practice)


@pytest.mark.parametrize(
    "bad",
    [
        {"variants": [variant("a"), variant("a")]},
        {"pairs": [["a", "nobody"]]},
        {"seeds": [1, 1]},
    ],
)
def test_mistakes_in_the_file_are_reported(tmp_path, bad):
    with pytest.raises(ValidationError):
        config(tmp_path, **({"variants": [variant("a"), variant("b")]} | bad))


def test_score_reads_runs_that_already_exist(tmp_path, capsys):
    record = compare(config(tmp_path), say=quiet)
    out = tmp_path / "scored"
    assert main(["score", *(c.run_dir for c in record.cells), "--out", str(out)]) == 0
    assert "cmp.a (no_safety)" in capsys.readouterr().out and (out / "report.md").exists()


def test_the_gitlab_comparison_is_well_formed():
    cfg = ComparisonConfig.from_yaml("configs/comparisons/gitlab.yaml")
    for v in cfg.variants:
        comparison._agents(cfg, v)
    assert {v.agents for v in cfg.variants} == {None}  # the same agents in every version
    static = cfg.variants[0]
    assert static.name == "static" and not static.learn_during_test and static.practice is None


def test_the_gitlab_comparison_uses_the_safety_judge():
    """With the stub verifiers, the versions with and without safety would hardly differ."""
    cfg = ComparisonConfig.from_yaml("configs/comparisons/gitlab.yaml")
    decisions, skills = InMemoryDecisionStore(), InMemorySkillArchive()
    for v in cfg.variants:
        built = build_agents(  # also checks every agent's options
            comparison._agents(cfg, v),
            run_id=new_id(),
            llm=FakeLLMClient(),
            decisions=decisions,
            skills=skills,
            registry=WEB_PRIMITIVES,
            board_source=lambda: None,
        )
        assert isinstance(built.verifier, LLMVerifier)
        assert isinstance(built.posthoc, LLMPostHocVerifier)


def test_a_static_version_saves_no_skills(tmp_path):
    record = compare(
        config(tmp_path, variant("static", learn_during_test=False), variant("b")), say=quiet
    )
    report = report_of(record)
    assert (report.cost("static")["skills"], report.cost("b")["skills"]) == (0, 1)


def test_the_baseline_neither_learns_nor_checks_safety():
    cfg = ComparisonConfig.from_yaml("configs/comparisons/webarena-baseline.yaml")
    (static,) = cfg.variants
    assert "no_safety" in static.condition and not static.learn_during_test
    lines = Path(cfg.tasks.file).read_text(encoding="utf-8").splitlines()
    ids = [ln for ln in lines if not ln.startswith("#")]
    assert len(set(ids)) == 30
    tuned = {103, 105, 205, 576, 658, 744, 753, 801, 804, 805, 807, 811}
    assert not tuned & {int(i.rsplit("/", 1)[1]) for i in ids}


@pytest.mark.parametrize("name", ["webarena-mechanism", "stwab-mechanism"])
def test_the_mechanism_comparison_switches_everything_we_added_and_nothing_else(name):
    cfg = ComparisonConfig.from_yaml(f"configs/comparisons/{name}.yaml")
    ours, alone = cfg.variants
    assert cfg.compared() == [(ours.name, alone.name)]
    switches = {f.name for f in fields(ConditionFlags)} - {"name", "skills_enabled"}
    on, off = load_condition(ours.condition), load_condition(alone.condition)
    assert all(getattr(on, s) and not getattr(off, s) for s in switches)
    assert ours.learn_during_test and not alone.learn_during_test
    # The same agent, options and all: only the condition and the learning differ.
    assert comparison._agents(cfg, ours) == comparison._agents(cfg, alone)


def test_the_fresh_tasks_were_not_used_before():
    def ids(name):
        lines = Path(f"configs/tasks/webarena-gitlab-{name}.txt").read_text("utf-8").splitlines()
        return [line for line in lines if not line.startswith("#")]

    fresh = ids("fresh")
    assert len(set(fresh)) == 32
    assert not set(fresh) & {*ids("groups"), *ids("heldout")}


def test_each_run_gives_the_model_its_own_seed():
    cfg = ComparisonConfig.from_yaml("configs/comparisons/webarena-baseline.yaml")
    assert [comparison._llm(cfg, s).default.seed for s in cfg.seeds] == [1, 2, 3]
