from __future__ import annotations

import csv
import json
import threading
from types import SimpleNamespace
from pathlib import Path

import yaml

from src.experiments.aggregation import aggregate_manifest
from src.experiments.plotting import plot_figure
from src.experiments.publication import build_publication_plan
from src.experiments.sweep import SweepJob, execute_jobs, expand_sweep


def test_all_figure_configs_expand_to_unique_valid_jobs(tmp_path):
    expected_counts = {
        "fig01_teacher_training": 15,
        "fig02_resource_training": 21,
        "fig03_utility": 33,
        "fig04_bandwidth": 126,
        "fig05_latency": 105,
        "fig06_data_heterogeneity": 60,
        "fig07_worst_clients": 15,
        "fig08_model_heterogeneity": 45,
    }
    for config_path in sorted(Path("configs/figures").glob("*.yaml")):
        manifest, jobs = expand_sweep(config_path, output_root=tmp_path)
        assert len(jobs) == expected_counts[manifest["figure_id"]]
        assert len({job.config_hash for job in jobs}) == len(jobs)
        assert len({job.expected_run_dir for job in jobs}) == len(jobs)


def test_publication_plan_deduplicates_all_eight_figure_matrices(tmp_path):
    figure_configs = sorted(Path("configs/figures").glob("*.yaml"))
    publication = build_publication_plan(
        figure_configs,
        output_root=tmp_path / "raw",
        plan_root=tmp_path / "plan",
    )
    assert publication["total_figure_jobs"] == 420
    assert publication["unique_training_jobs"] == 297
    assert publication["saved_training_jobs"] == 123
    assert len(publication["figure_manifests"]) == 8
    expected_paths = {
        job["expected_run_dir"] for job in publication["unique_jobs"]
    }
    assert len(expected_paths) == 297
    assert max(job["consumer_count"] for job in publication["unique_jobs"]) >= 5
    for manifest_path in publication["figure_manifests"].values():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        assert manifest["jobs"]
        assert all(job["expected_run_dir"] in expected_paths for job in manifest["jobs"])
        assert all(Path(job["config_path"]).exists() for job in manifest["jobs"])


def _write_metrics(path: Path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["round_idx", "avg_local_acc"],
        )
        writer.writeheader()
        for round_idx, value in enumerate(values):
            writer.writerow({"round_idx": round_idx, "avg_local_acc": value})


def test_aggregation_averages_variants_within_seed_before_confidence_interval(
    tmp_path,
):
    base = {
        "evaluation": {"confidence_level": 0.95, "final_round_window": 2}
    }
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    figure = {
        "figure": {
            "id": "fig_test",
            "panels": [
                {
                    "metric": "avg_local_acc",
                    "aggregation": "final",
                    "xlabel": "x",
                    "ylabel": "Accuracy (%)",
                    "percent": True,
                }
            ],
        },
        "methods": [{"id": "proposed_teacher", "label": "Proposed"}],
    }
    figure_path = tmp_path / "figure.yaml"
    figure_path.write_text(yaml.safe_dump(figure), encoding="utf-8")

    jobs = []
    values = {
        (1, "small"): [0.1, 0.3],
        (1, "tiny"): [0.3, 0.5],
        (2, "small"): [0.5, 0.7],
        (2, "tiny"): [0.7, 0.9],
    }
    for index, ((seed, case_id), records) in enumerate(values.items()):
        config_path = tmp_path / f"config_{index}.yaml"
        config_path.write_text(
            yaml.safe_dump({"wireless": {"csi_mode": "instantaneous"}}),
            encoding="utf-8",
        )
        run_dir = tmp_path / f"run_{index}"
        _write_metrics(run_dir / "metrics_round.csv", records)
        jobs.append(
            {
                "index": index,
                "method_id": "proposed_teacher",
                "method_label": "Proposed",
                "seed": seed,
                "sweep_parameter": "models.num_architectures",
                "sweep_value": 1,
                "case_id": case_id,
                "config_path": str(config_path),
                "expected_run_dir": str(run_dir),
            }
        )
    manifest = {
        "figure_config": str(figure_path),
        "base_config": str(base_path),
        "figure_id": "fig_test",
        "output_root": str(tmp_path / "raw"),
        "jobs": jobs,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    metadata = aggregate_manifest(
        manifest_path, processed_root=tmp_path / "processed"
    )
    with Path(metadata["curves_csv"]).open(encoding="utf-8") as handle:
        curve_rows = list(csv.DictReader(handle))
    round_zero = next(row for row in curve_rows if row["round_idx"] == "0")
    assert int(round_zero["n_seeds"]) == 2
    assert abs(float(round_zero["mean"]) - 0.4) < 1.0e-12

    with Path(metadata["finals_csv"]).open(encoding="utf-8") as handle:
        final = next(csv.DictReader(handle))
    # seed 1 final mean is 0.3; seed 2 final mean is 0.7.
    assert int(final["n_seeds"]) == 2
    assert abs(float(final["mean"]) - 0.5) < 1.0e-12
    assert float(final["ci_low"]) < float(final["mean"]) < float(final["ci_high"])

    outputs = plot_figure(
        figure_path,
        processed_root=tmp_path / "processed",
        output_root=tmp_path / "figures",
    )
    assert Path(outputs["pdf"]).stat().st_size > 0
    assert Path(outputs["png"]).stat().st_size > 0


def test_sweep_resumes_partial_checkpoint_and_skips_only_success(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "checkpoint_last.pt").write_bytes(b"checkpoint")
    (run_dir / "metrics_round.csv").write_text("partial", encoding="utf-8")
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"status": "failed"}), encoding="utf-8"
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("experiment: {}\n", encoding="utf-8")
    job = SweepJob(
        index=0,
        figure_id="fig",
        method_id="method",
        method_label="Method",
        seed=1,
        sweep_parameter=None,
        sweep_value=None,
        case_id="default",
        config_hash="hash",
        config_path=str(config_path),
        expected_run_dir=str(run_dir),
    )
    commands = []

    def fake_run(command, check):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.experiments.sweep.subprocess.run", fake_run)
    outcome = execute_jobs(
        [job], dry_run=False, overwrite=False, download=False
    )
    assert outcome[0]["status"] == "success"
    assert "--resume" in commands[0]

    (run_dir / "run_metadata.json").write_text(
        json.dumps({"status": "success"}), encoding="utf-8"
    )
    outcome = execute_jobs(
        [job], dry_run=False, overwrite=False, download=False
    )
    assert outcome == [{"index": 0, "status": "skipped_complete"}]
    assert len(commands) == 1

    (run_dir / "run_metadata.json").write_text(
        json.dumps({"status": "failed"}), encoding="utf-8"
    )
    (run_dir / "checkpoint_last.pt").unlink()
    outcome = execute_jobs(
        [job], dry_run=False, overwrite=False, download=False
    )
    assert outcome[0]["status"] == "success"
    assert "--overwrite" in commands[-1]
    assert "--resume" not in commands[-1]


def _test_job(tmp_path: Path, index: int) -> SweepJob:
    config_path = tmp_path / f"config_{index}.yaml"
    config_path.write_text("experiment: {}\n", encoding="utf-8")
    return SweepJob(
        index=index,
        figure_id="fig",
        method_id=f"method_{index}",
        method_label=f"Method {index}",
        seed=1,
        sweep_parameter=None,
        sweep_value=None,
        case_id="default",
        config_hash=f"hash_{index}",
        config_path=str(config_path),
        expected_run_dir=str(tmp_path / f"run_{index}"),
    )


def test_sweep_runs_two_gpu_workers_with_isolated_visible_devices(
    monkeypatch, tmp_path
):
    jobs = [_test_job(tmp_path, index) for index in range(2)]
    barrier = threading.Barrier(2)
    visible_devices = []
    result_lock = threading.Lock()

    def fake_run(command, check, env):
        with result_lock:
            visible_devices.append(env["CUDA_VISIBLE_DEVICES"])
        barrier.wait(timeout=2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.experiments.sweep.subprocess.run", fake_run)
    outcomes = execute_jobs(
        jobs,
        dry_run=False,
        overwrite=False,
        download=False,
        gpu_ids=["0", "1"],
        max_parallel=2,
    )

    assert [item["status"] for item in outcomes] == ["success", "success"]
    assert {item["gpu_id"] for item in outcomes} == {"0", "1"}
    assert set(visible_devices) == {"0", "1"}
    assert not list(tmp_path.glob("**/*.lock"))


def test_sweep_prepares_one_shared_warmup_for_compatible_jobs(monkeypatch, tmp_path):
    _, jobs = expand_sweep(
        "configs/pilots/teacher_p1.yaml", output_root=tmp_path / "results"
    )
    commands = []

    def fake_run(command, check, env):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.experiments.sweep.subprocess.run", fake_run)
    outcomes = execute_jobs(
        jobs[:2],
        dry_run=False,
        overwrite=False,
        download=False,
        warmup_cache_root=tmp_path / "warmup",
        gpu_ids=["0"],
    )

    prepare_commands = [command for command in commands if "prepare_warmup.py" in command[1]]
    run_commands = [command for command in commands if "run_experiment.py" in command[1]]
    assert len(prepare_commands) == 1
    assert len(run_commands) == 2
    assert len(outcomes) == 2
