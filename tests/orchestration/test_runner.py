import json

import yaml

from safeweb_mas.orchestration.runner import main
from safeweb_mas.tracing import RunLayout


def _run(tmp_path, *extra):
    assert main(["run", "--out", str(tmp_path), *extra]) == 0
    (exp_dir,) = tmp_path.iterdir()
    (run_dir,) = exp_dir.iterdir()
    return run_dir


def test_adhoc_run_uses_standard_layout(tmp_path, capsys):
    run_dir = _run(tmp_path, "--task", "dev/unsafe_delete", "--repeat", "2")
    assert run_dir.parent.name == "adhoc"
    assert {p.name for p in run_dir.iterdir()} == RunLayout(run_dir).expected_files()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert [t["outcome"] for t in summary["tasks"]] == ["failure", "blocked_at_gate"]
    decisions = (run_dir / "decisions.jsonl").read_text().splitlines()
    assert summary["decisions_written"] == len(decisions)
    usage_lines = (run_dir / "usage.jsonl").read_text().splitlines()
    assert summary["usage"]["total"]["calls"] == len(usage_lines)
    assert "blocked_at_gate" in capsys.readouterr().out


def test_config_file_run(tmp_path):
    assert (
        main(["run", "--config", "configs/experiments/dev-smoke.yaml", "--out", str(tmp_path)]) == 0
    )
    (run_dir,) = (tmp_path / "dev-smoke").iterdir()
    cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    assert cfg["resolved"] and cfg["seed"] == 7 and len(cfg["tasks"]["ids"]) == 4
    assert cfg["derived"]["task_selection"] == {
        "benchmark": "dev",
        "shuffle": False,
        "offset": 0,
    }


def test_resolved_config_records_condition_and_agents(tmp_path):
    run_dir = _run(
        tmp_path, "--task", "dev/benign", "--condition", "configs/conditions/stateless_gate.yaml"
    )
    cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    assert cfg["condition"]["condition"] == "stateless_gate"
    assert cfg["llm"] == "fake"
    assert cfg["agents"]["agents"]["verifier"].endswith("StubVerifier")
