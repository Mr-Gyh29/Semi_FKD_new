import csv
import json
from pathlib import Path

import numpy as np

from src.experiments.pilot_analysis import analyze_resource_pilot


def _write_run(path: Path, scheduled, success, channel):
    path.mkdir(parents=True)
    with (path / "metrics_round.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["round_idx", "utility_realized", "avg_local_acc"],
        )
        writer.writeheader()
        for round_idx in range(len(scheduled)):
            writer.writerow(
                {
                    "round_idx": round_idx,
                    "utility_realized": round_idx + 1,
                    "avg_local_acc": 0.2 + 0.1 * round_idx,
                }
            )
    np.savez_compressed(
        path / "resource_decisions.npz",
        scheduled=np.asarray(scheduled, dtype=bool),
        success=np.asarray(success, dtype=bool),
        channel_gain=np.asarray(channel, dtype=float),
        bandwidth_ratio=np.asarray(scheduled, dtype=float) / 4.0,
    )


def test_resource_pilot_reports_success_target_and_schedule_difference(tmp_path):
    channel = [[1, 2, 3, 4], [4, 3, 2, 1]]
    proposed_dir = tmp_path / "proposed"
    greedy_dir = tmp_path / "greedy"
    _write_run(
        proposed_dir,
        [[1, 1, 1, 0], [1, 1, 0, 0]],
        [[1, 1, 1, 0], [1, 1, 0, 0]],
        channel,
    )
    _write_run(
        greedy_dir,
        [[1, 1, 0, 0], [1, 0, 1, 0]],
        [[1, 1, 0, 0], [1, 0, 1, 0]],
        channel,
    )
    manifest = {
        "jobs": [
            {
                "index": 0,
                "method_id": "proposed_instantaneous",
                "seed": 2026,
                "expected_run_dir": str(proposed_dir),
            },
            {
                "index": 1,
                "method_id": "instantaneous_channel_greedy",
                "seed": 2026,
                "expected_run_dir": str(greedy_dir),
            },
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = analyze_resource_pilot(manifest_path)
    assert result["completed_methods"] == 2
    assert result["shared_channel_samples"] is True
    assert result["methods"]["proposed_instantaneous"]["mean_success_ratio"] == 0.625
    assert result["meets_calibration_target"] is True
    comparison = result["comparison_to_proposed"]["instantaneous_channel_greedy"]
    assert comparison["rounds_with_different_schedule"] == 2
    assert comparison["mean_scheduled_hamming_ratio"] > 0
    assert (manifest_path.parent / "pilot_analysis.json").exists()
