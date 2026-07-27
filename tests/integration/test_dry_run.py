from __future__ import annotations

import subprocess
import sys
import importlib.util
import json
from pathlib import Path

import yaml


def _run_dry(tmp_path: Path, *extra: str):
    return subprocess.run(
        [
            sys.executable,
            "scripts/run_experiment.py",
            "--config",
            "configs/default.yaml",
            "--dry-run",
            "--output-dir",
            str(tmp_path),
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_dry_run_exits_zero(tmp_path):
    result = _run_dry(tmp_path)
    assert result.returncode == 0, result.stderr


def test_dry_run_writes_artifacts(tmp_path):
    result = _run_dry(tmp_path)
    assert result.returncode == 0, result.stderr
    files = list(tmp_path.rglob("*"))
    assert any(path.name == "config_source.yaml" for path in files)
    assert any(path.name == "config_resolved.yaml" for path in files)
    assert any(path.name == "run_metadata.json" for path in files)


def test_dry_run_prints_summary(tmp_path):
    result = _run_dry(tmp_path)
    assert result.returncode == 0, result.stderr
    stdout = result.stdout
    for expected in [
        "experiment",
        "dataset",
        "teacher_selection",
        "resource_allocation",
        "csi_mode",
        "output_directory",
        "config_hash",
        "validation_status",
    ]:
        assert expected in stdout
    assert '"output_directory":' in stdout
    assert "/dry_run/" in stdout


def test_dry_run_no_training_side_effects(tmp_path):
    result = _run_dry(tmp_path)
    assert result.returncode == 0, result.stderr
    names = {path.name for path in tmp_path.rglob("*")}
    assert "checkpoint" not in names
    assert "raw_metrics.csv" not in names
    assert "figures" not in names
    assert "processed_results" not in names


def test_dry_run_no_dataset_side_effects(tmp_path):
    result = _run_dry(tmp_path)
    assert result.returncode == 0, result.stderr
    names = {path.name for path in tmp_path.rglob("*")}
    assert "CIFAR10" not in names
    assert "FEMNIST" not in names
    assert "data" not in names


def test_output_dir_collision_fails_without_resume_or_overwrite(tmp_path):
    first = _run_dry(tmp_path)
    assert first.returncode == 0, first.stderr
    second = _run_dry(tmp_path)
    assert second.returncode != 0
    assert "already exists" in second.stderr


def test_cli_set_override_visible_in_resolved_config(tmp_path):
    result = _run_dry(tmp_path, "--set", "training.rounds=3")
    assert result.returncode == 0, result.stderr
    resolved_paths = list(tmp_path.rglob("config_resolved.yaml"))
    assert len(resolved_paths) == 1
    with resolved_paths[0].open("r", encoding="utf-8") as handle:
        resolved = yaml.safe_load(handle)
    assert resolved["training"]["rounds"] == 3


def test_cli_seed_updates_all_reproducibility_streams(tmp_path):
    result = _run_dry(tmp_path, "--seed", "2027")
    assert result.returncode == 0, result.stderr
    resolved_path = next(tmp_path.rglob("config_resolved.yaml"))
    with resolved_path.open("r", encoding="utf-8") as handle:
        resolved = yaml.safe_load(handle)
    assert resolved["experiment"]["seeds"] == [2027]
    assert set(resolved["randomness"].values()) == {2027}


def test_expected_runtime_failure_is_persisted(monkeypatch, tmp_path):
    script_path = Path("scripts/run_experiment.py").resolve()
    spec = importlib.util.spec_from_file_location("run_experiment_test", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    def fail_solver(*args, **kwargs):
        raise RuntimeError("All SCA convex subproblem solvers failed: test context")

    monkeypatch.setattr(module, "run_synchronous_experiment", fail_solver)
    return_code = module.main(
        [
            "--config",
            "configs/default.yaml",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert return_code == 1
    metadata_path = next(tmp_path.rglob("run_metadata.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["error_type"] == "RuntimeError"
    assert "All SCA" in metadata["error_message"]
    assert metadata["started_at_utc"] <= metadata["finished_at_utc"]
    assert (metadata_path.parent / "stderr.log").exists()
