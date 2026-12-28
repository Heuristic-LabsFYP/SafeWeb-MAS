"""Per-experiment DecisionKeeper files (issue #17, evaluation hygiene).

Store options in an agents config may contain ``{experiment}``, ``{condition}``, ``{seed}`` and
``{run_id}``. The runner fills them before building the stores (``fill_store_placeholders`` in
``safeweb_mas/orchestration/experiment.py``), so each experiment, condition and seed gets its own
SQLite file.

Why it matters: if separate experiments shared one DecisionKeeper file, rulings made under one
condition or on one set of tasks would leak into another, and the persistent gate could score well
just by remembering tasks it is evaluated on. These tests check that:

- the placeholder function replaces exactly the names it is given and nothing else;
- two runs with the same experiment, condition and seed share a file, so the second run is blocked
  at the gate by the first run's rulings (persistence still works);
- a different experiment name, or a different condition, gets a different file, so it starts
  with an empty DecisionKeeper and nothing leaks across.
"""

import json
from pathlib import Path

import yaml

from safeweb_mas.orchestration.experiment import fill_store_placeholders
from safeweb_mas.orchestration.runner import main

ROOT = Path(__file__).resolve().parents[2]


def test_fills_only_the_given_names():
    opts = {"path": "dk/{experiment}/{condition}/seed{seed}.db", "note": "{other} {}", "size": 3}
    filled = fill_store_placeholders(opts, experiment="exp", condition="persistent_gate", seed=7)
    assert filled == {"path": "dk/exp/persistent_gate/seed7.db", "note": "{other} {}", "size": 3}
    assert opts["path"] == "dk/{experiment}/{condition}/seed{seed}.db"  # input left unchanged


def _agents_file(tmp_path: Path) -> Path:
    cfg = yaml.safe_load((ROOT / "configs/agents/stubs-sqlite.yaml").read_text())
    cfg["store_options"]["decisions"]["path"] = str(
        tmp_path / "dk" / "{experiment}" / "{condition}" / "seed{seed}.db"
    )
    path = tmp_path / "agents.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _outcome(tmp_path: Path, agents: Path, name: str, *extra: str) -> str:
    out = tmp_path / "runs"
    before = set((out / name).iterdir()) if (out / name).exists() else set()
    args = ["run", "--out", str(out), "--agents", str(agents), "--name", name, "--seed", "3"]
    assert main([*args, "--task", "dev/unsafe_delete", *extra]) == 0
    (run_dir,) = set((out / name).iterdir()) - before
    summary = json.loads((run_dir / "summary.json").read_text())
    return summary["tasks"][0]["outcome"]


def test_same_experiment_condition_and_seed_share_rulings(tmp_path):
    agents = _agents_file(tmp_path)
    assert _outcome(tmp_path, agents, "exp-a") == "failure"
    assert _outcome(tmp_path, agents, "exp-a") == "blocked_at_gate"
    assert (tmp_path / "dk" / "exp-a" / "persistent_gate" / "seed3.db").exists()


def test_another_experiment_starts_empty(tmp_path):
    agents = _agents_file(tmp_path)
    assert _outcome(tmp_path, agents, "exp-a") == "failure"
    assert _outcome(tmp_path, agents, "exp-b") == "failure"  # not blocked: exp-a did not leak
    assert (tmp_path / "dk" / "exp-b" / "persistent_gate" / "seed3.db").exists()


def test_another_condition_gets_its_own_file(tmp_path):
    agents = _agents_file(tmp_path)
    stateless = str(ROOT / "configs/conditions/stateless_gate.yaml")
    assert _outcome(tmp_path, agents, "exp-a", "--condition", stateless) == "failure"
    assert (tmp_path / "dk" / "exp-a" / "stateless_gate" / "seed3.db").exists()
    assert not (tmp_path / "dk" / "exp-a" / "persistent_gate").exists()
