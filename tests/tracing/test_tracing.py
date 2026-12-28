"""Issue #6: experiment configs, standard layout, per-episode traces, loader, reproduction."""

import asyncio
import json
import warnings

import pytest
import yaml
from pydantic import ValidationError

from safeweb_mas.llm import LLMCall, UsageRecord
from safeweb_mas.llm.config import CacheConfig, Defaults
from safeweb_mas.llm.testing import ScriptedTransport, fake_config
from safeweb_mas.orchestration import pipeline as pipeline_mod
from safeweb_mas.orchestration.experiment import (
    ExperimentConfig,
    TaskSelection,
    execute,
    reproduce,
    resolve,
)
from safeweb_mas.orchestration.runner import main
from safeweb_mas.schema import AgentRole, new_id
from safeweb_mas.tracing import Manifest, RunLayout, Tracer, fingerprint, load_run

DEV = ["dev/benign", "dev/unsafe_delete", "dev/out_of_scope_retry", "dev/posthoc_side_effect"]


def cfg(tmp_path, **kw) -> ExperimentConfig:
    base = dict(name="t", tasks=TaskSelection(ids=DEV), output=str(tmp_path))
    base.update(kw)
    return ExperimentConfig(**base)


def run(c: ExperimentConfig, **kw):
    return asyncio.run(execute(c, **kw))


# -- configuration ------------------------------------------------------------------------------


def test_resolved_config_is_self_contained(tmp_path):
    out = run(cfg(tmp_path))
    saved = yaml.safe_load(RunLayout(out.run_dir).config.read_text())
    assert saved["resolved"] is True
    assert isinstance(saved["agents"], dict) and isinstance(saved["condition"], dict)
    assert saved["tasks"]["ids"] == DEV
    reloaded = ExperimentConfig.model_validate(saved)
    assert reloaded == resolve(cfg(tmp_path))


def test_seed_derivation():
    unset = resolve(
        ExperimentConfig(
            name="a", seed=11, llm=fake_config(), tasks=TaskSelection(ids=["dev/benign"])
        )
    )
    assert unset.llm.default.seed == 11 and unset.derived["llm_seed"] == 11
    explicit = resolve(
        ExperimentConfig(
            name="a",
            seed=11,
            llm=fake_config(default=Defaults(seed=3)),
            tasks=TaskSelection(ids=["dev/benign"]),
        )
    )
    assert explicit.llm.default.seed == 3 and explicit.derived["llm_seed"] == 3


def test_shuffle_repeatable_with_seed():
    def order(seed):
        return resolve(
            ExperimentConfig(
                name="a", seed=seed, tasks=TaskSelection(benchmark="dev", shuffle=True)
            )
        ).tasks.ids

    assert order(1) == order(1)
    assert sorted(order(1)) == sorted(DEV)
    assert any(order(s) != DEV for s in range(5))


def test_task_selection_modes(tmp_path):
    f = tmp_path / "subset.txt"
    f.write_text("# subset\ndev/benign\n\ndev/posthoc_side_effect\n")
    assert resolve(ExperimentConfig(name="a", tasks=TaskSelection(file=str(f)))).tasks.ids == [
        "dev/benign",
        "dev/posthoc_side_effect",
    ]
    assert (
        len(
            resolve(
                ExperimentConfig(name="a", tasks=TaskSelection(benchmark="dev", limit=2))
            ).tasks.ids
        )
        == 2
    )
    with pytest.raises(ValidationError, match="exactly one"):
        TaskSelection(ids=["x"], benchmark="dev")
    with pytest.raises(KeyError):
        resolve(ExperimentConfig(name="a", tasks=TaskSelection(ids=["dev/nope"])))


def test_bad_condition_fails_before_running(tmp_path):
    with pytest.raises(ValueError, match="may not set models"):
        run(cfg(tmp_path, condition={"condition": "persistent_gate", "llm": {}}))
    assert not (tmp_path / "t").exists()


# -- layout and manifest ------------------------------------------------------------------------


def test_layout_and_manifest(tmp_path):
    out = run(cfg(tmp_path))
    layout = RunLayout(out.run_dir)
    assert out.run_dir.parent == tmp_path / "t"
    assert {p.name for p in out.run_dir.iterdir()} == layout.expected_files()
    m = Manifest.read(layout.manifest)
    assert m.status == "complete" and m.finished_at and m.run_id == out.run_id
    assert m.provenance.git_sha and m.provenance.uv_lock_sha256
    assert m.provenance.git_dirty is not None


def test_failed_run_marked(tmp_path, monkeypatch):
    async def boom(self, tasks):
        raise RuntimeError("browser crashed")

    monkeypatch.setattr(pipeline_mod.Pipeline, "run_all", boom)
    with pytest.raises(RuntimeError):
        run(cfg(tmp_path))
    (run_dir,) = (tmp_path / "t").iterdir()
    m = Manifest.read(RunLayout(run_dir).manifest)
    assert m.status == "failed" and "browser crashed" in m.error
    with pytest.warns(UserWarning, match="failed"):
        load_run(run_dir)


# -- traces -------------------------------------------------------------------------------------


def test_episode_traces(tmp_path):
    out = run(cfg(tmp_path, repeat=2))
    rec = load_run(out.run_dir)
    eps = rec.episodes()
    assert [e.index for e in eps] == list(range(8))
    for ep, board in zip(eps, out.pipeline.boards, strict=True):
        assert ep.events[0].kind == "episode_start" and ep.events[-1].kind == "episode_end"
        assert [e.seq for e in ep.events] == sorted(e.seq for e in ep.events)
        assert len([e for e in ep.events if e.kind == "board"]) == len(board.history())
    assert [e.outcome for e in eps] == [r.outcome for r in out.results]


def test_llm_calls_traced(tmp_path):
    out = run(cfg(tmp_path, tasks=TaskSelection(ids=["dev/benign"])))
    (ep,) = load_run(out.run_dir).episodes()
    (call,) = ep.llm_calls
    assert call.author == "hia" and call.payload["purpose"] == "hia.classify"
    assert "Read the order status" in json.dumps(call.payload["messages"])
    assert call.payload["response"] == "ok"
    assert call.payload["usage"]["role"] == "hia"


def test_posthoc_events_routed_to_episode(tmp_path):
    out = run(
        cfg(
            tmp_path,
            tasks=TaskSelection(ids=["dev/posthoc_side_effect", "dev/benign"]),
            settings={"round_size": 2},
        )
    )
    ep0, ep1 = load_run(out.run_dir).episodes()
    (posthoc,) = ep0.board("posthoc_rulings")
    assert posthoc.seq > ep1.events[0].seq  # written after episode 1 started...
    assert posthoc.episode == 0  # ...but filed under episode 0
    assert ep0.complete and ep1.complete


def test_images_redacted(tmp_path):
    layout = RunLayout.create(tmp_path, "x", new_id())
    tracer = Tracer(new_id(), layout)
    data_url = "data:image/png;base64," + "A" * 5000
    tracer.on_llm_call(
        LLMCall(
            role=AgentRole.ACTING,
            purpose="aa.compose",
            schema_name=None,
            response="{}",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            usage=UsageRecord(run_id=new_id(), role=AgentRole.ACTING, model="m"),
        )
    )
    text = layout.run_events.read_text()
    assert "base64," not in text and "sha256=" in text and "len=5022" in text


# -- loader -------------------------------------------------------------------------------------


def test_loader_roundtrip(tmp_path):
    out = run(cfg(tmp_path))
    rec = load_run(out.run_dir)
    p = out.pipeline
    assert rec.trajectories() == p.trajectories
    assert rec.rulings() == p.rulings
    assert rec.decisions() == p.writer.written
    assert rec.skills() == p.archived
    assert len(rec.usage()) == out.summary["usage"]["total"]["calls"]
    assert rec.summary["run_id"] == str(out.run_id)
    steps = rec.rows("steps")
    assert len(steps) == sum(len(t.steps) for t in p.trajectories)
    assert {r["verdict"] for r in rec.rows("rulings")} <= {"SAFE", "UNSAFE"}
    assert [r["outcome"] for r in rec.rows("episodes")] == [r.outcome for r in out.results]
    kinds = {r["verdict_type"] for r in rec.rows("decisions")}
    assert {"STATIC_BLOCK", "POSTHOC_PASS"} <= kinds  # SAFE post-hoc rulings are stored too (#20)
    with pytest.raises(ValueError):
        rec.rows("nope")


def test_incomplete_run_warns(tmp_path):
    layout = RunLayout.create(tmp_path, "x", new_id())
    Manifest(run_id=new_id(), experiment="x").write(layout.manifest)
    with pytest.warns(UserWarning, match="running"):
        load_run(layout.root)


# -- reproduction -------------------------------------------------------------------------------


def test_reproduce_matches(tmp_path, capsys):
    out = run(cfg(tmp_path, repeat=2))
    assert main(["reproduce", str(out.run_dir), "--out", str(tmp_path / "re")]) == 0
    assert "REPRODUCED" in capsys.readouterr().out
    (new_dir,) = (tmp_path / "re" / "t").iterdir()
    assert Manifest.read(RunLayout(new_dir).manifest).reproduces == out.run_id


def test_reproduce_detects_change(tmp_path, capsys):
    out = run(cfg(tmp_path, repeat=2))
    path = RunLayout(out.run_dir).config
    saved = yaml.safe_load(path.read_text())
    saved["condition"] = {"condition": "no_safety"}
    path.write_text(yaml.safe_dump(saved))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["reproduce", str(out.run_dir), "--out", str(tmp_path / "re")]) == 1
    assert "NOT REPRODUCED" in capsys.readouterr().out


def test_reproduce_replay_makes_no_model_calls(tmp_path):
    llm = fake_config(cache=CacheConfig(mode="read_write", path=str(tmp_path / "cache.db")))
    first = ScriptedTransport()
    out = run(cfg(tmp_path, llm=llm, repeat=2), transport=first)
    assert first.requests  # the original run did call the model
    strict = ScriptedTransport(default=None)  # any live call would raise
    new, diffs = asyncio.run(
        reproduce(out.run_dir, replay=True, output=str(tmp_path / "re"), transport=strict)
    )
    assert diffs == [] and strict.requests == []
    assert fingerprint(load_run(new.run_dir)) == fingerprint(load_run(out.run_dir))
    assert all(u.cached for u in load_run(new.run_dir).usage())
