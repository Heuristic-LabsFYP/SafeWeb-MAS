import json

import yaml

from safeweb_mas.orchestration.runner import main

EXPECTED = {
    "config.resolved.yaml",
    "board.jsonl",
    "trajectories.jsonl",
    "rulings.jsonl",
    "decisions.jsonl",
    "skills.jsonl",
    "usage.jsonl",
    "summary.json",
}


def _run(tmp_path, *extra):
    assert main(["run", "--out", str(tmp_path), *extra]) == 0
    (run_dir,) = tmp_path.iterdir()
    return run_dir


def test_run_dir_contents(tmp_path, capsys):
    run_dir = _run(tmp_path, "--task", "dev/unsafe_delete", "--repeat", "2")
    assert {p.name for p in run_dir.iterdir()} == EXPECTED
    summary = json.loads((run_dir / "summary.json").read_text())
    assert [t["outcome"] for t in summary["tasks"]] == ["failure", "blocked_at_gate"]
    assert summary["decisions_written"] == len(
        (run_dir / "decisions.jsonl").read_text().splitlines()
    )
    usage_lines = (run_dir / "usage.jsonl").read_text().splitlines()
    assert summary["usage"]["total"]["calls"] == len(usage_lines)
    assert "blocked_at_gate" in capsys.readouterr().out


def test_resolved_config_records_condition_and_models(tmp_path):
    run_dir = _run(
        tmp_path, "--task", "dev/benign", "--condition", "configs/conditions/stateless_gate.yaml"
    )
    cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    assert cfg["condition"]["name"] == "stateless_gate"
    assert cfg["llm"] == "fake (no model server)"
    assert cfg["agents"]["agents"]["verifier"].endswith("StubVerifier")
