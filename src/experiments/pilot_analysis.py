"""Diagnostics for short resource-allocation publication pilots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_round_metrics(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def analyze_resource_pilot(
    manifest_path: str | Path,
    *,
    output_path: str | Path | None = None,
    proposed_success_target: tuple[float, float] = (0.5, 0.75),
) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    methods = {}
    missing = []
    for job in manifest["jobs"]:
        run_dir = Path(job["expected_run_dir"])
        metrics_path = run_dir / "metrics_round.csv"
        resource_path = run_dir / "resource_decisions.npz"
        if not metrics_path.exists() or not resource_path.exists():
            missing.append(int(job["index"]))
            continue
        metrics = _read_round_metrics(metrics_path)
        resource = np.load(resource_path)
        num_clients = int(len(resource["success"][0]))
        success_ratio = resource["success"].sum(axis=1) / num_clients
        scheduled_ratio = resource["scheduled"].sum(axis=1) / num_clients
        methods[str(job["method_id"])] = {
            "seed": int(job["seed"]),
            "num_clients": num_clients,
            "num_rounds": len(metrics),
            "mean_success_ratio": float(success_ratio.mean()),
            "min_success_ratio": float(success_ratio.min()),
            "max_success_ratio": float(success_ratio.max()),
            "all_success_round_fraction": float(np.mean(success_ratio == 1.0)),
            "mean_scheduled_ratio": float(scheduled_ratio.mean()),
            "mean_allocated_bandwidth": float(
                resource["bandwidth_ratio"].sum(axis=1).mean()
            ),
            "mean_realized_utility": float(
                np.mean([row["utility_realized"] for row in metrics])
            ),
            "final_avg_local_acc": float(metrics[-1]["avg_local_acc"]),
            "scheduled": resource["scheduled"].astype(bool),
            "success": resource["success"].astype(bool),
            "channel_gain": resource["channel_gain"],
        }

    proposed_id = "proposed_instantaneous"
    pairwise = {}
    shared_channel_samples = True
    if proposed_id in methods:
        proposed = methods[proposed_id]
        for method_id, values in methods.items():
            if method_id == proposed_id:
                continue
            same_shape = values["scheduled"].shape == proposed["scheduled"].shape
            pairwise[method_id] = {
                "mean_scheduled_hamming_ratio": float(
                    np.mean(values["scheduled"] != proposed["scheduled"])
                )
                if same_shape
                else None,
                "rounds_with_different_schedule": int(
                    np.any(values["scheduled"] != proposed["scheduled"], axis=1).sum()
                )
                if same_shape
                else None,
                "mean_success_hamming_ratio": float(
                    np.mean(values["success"] != proposed["success"])
                )
                if same_shape
                else None,
            }
            shared_channel_samples = shared_channel_samples and np.array_equal(
                values["channel_gain"], proposed["channel_gain"]
            )

    reasons = []
    target_low, target_high = proposed_success_target
    proposed_summary = methods.get(proposed_id)
    if proposed_summary is None:
        reasons.append("Proposed I-CSI result is missing.")
    else:
        ratio = proposed_summary["mean_success_ratio"]
        if not target_low <= ratio <= target_high:
            reasons.append(
                f"Proposed mean success ratio {ratio:.3f} is outside "
                f"[{target_low:.2f}, {target_high:.2f}]."
            )
        if proposed_summary["all_success_round_fraction"] >= 1.0:
            reasons.append("Every Proposed round successfully includes all clients.")
    if methods and not shared_channel_samples:
        reasons.append("Resource methods did not reuse identical channel samples.")

    serializable_methods = {
        method_id: {
            key: value
            for key, value in values.items()
            if key not in {"scheduled", "success", "channel_gain"}
        }
        for method_id, values in methods.items()
    }
    result = {
        "manifest": str(manifest_file),
        "completed_methods": len(methods),
        "missing_job_indices": missing,
        "proposed_success_target": [target_low, target_high],
        "shared_channel_samples": shared_channel_samples,
        "methods": serializable_methods,
        "comparison_to_proposed": pairwise,
        "meets_calibration_target": not reasons and not missing,
        "calibration_reasons": reasons,
    }
    destination = Path(output_path) if output_path else manifest_file.parent / "pilot_analysis.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
