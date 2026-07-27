"""Replay resource schedulers on one shared trained trajectory."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.config.loader import load_yaml
from src.resource_allocation.base import ResourceProblem
from src.resource_allocation.registry import build_resource_strategy
from src.wireless.channel import InstantaneousCSI
from src.wireless.computation import generate_computation_profile
from src.wireless.latency import realize_resource_outcome
from src.wireless.payload import compute_logit_payload_bits


def replay_resource_schedulers(
    run_dir: str | Path,
    config_path: str | Path,
    method_ids: Iterable[str],
    *,
    output_path: str | Path | None = None,
    proposed_success_target: tuple[float, float] = (0.5, 0.75),
) -> dict[str, Any]:
    run = Path(run_dir).resolve()
    base_config = load_yaml(config_path)
    partition = json.loads((run / "partition.json").read_text(encoding="utf-8"))
    architecture_artifact = json.loads(
        (run / "architecture_mapping.json").read_text(encoding="utf-8")
    )
    num_clients = int(base_config["data"]["num_clients"])
    architectures = [
        architecture_artifact["client_architectures"][str(client_id)]
        for client_id in range(num_clients)
    ]
    computation = generate_computation_profile(
        architectures,
        base_config["computation"],
        int(base_config["randomness"]["seed_channel"]),
    )
    class_present = np.asarray(partition["class_present"], dtype=bool)
    payload = compute_logit_payload_bits(
        class_present,
        int(base_config["data"]["num_classes"]),
        int(base_config["distillation"]["quantization_bits"]),
        int(base_config["distillation"]["protocol_overhead_bits"]),
    )
    num_samples = np.asarray(partition["train_class_counts"], dtype=float).sum(axis=1)
    teacher = np.load(run / "teacher_assignments.npz")
    resource = np.load(run / "resource_decisions.npz")
    xi_by_round = np.asarray(teacher["xi_proxy"], dtype=float)
    channel_by_round = np.asarray(resource["channel_gain"], dtype=float)
    average_by_round = np.asarray(resource["average_channel_gain"], dtype=float)
    if not (
        len(xi_by_round) == len(channel_by_round) == len(average_by_round)
    ):
        raise ValueError("Saved trajectory arrays have inconsistent round counts.")

    method_results = {}
    arrays = {}
    for method_id in method_ids:
        config = copy.deepcopy(base_config)
        config["wireless"]["csi_mode"] = "instantaneous"
        config["resource_allocation"]["method"] = str(method_id)
        strategy = build_resource_strategy(config)
        scheduled_rounds = []
        success_rounds = []
        bandwidth_rounds = []
        utility_rounds = []
        for round_idx, xi_proxy in enumerate(xi_by_round):
            problem = ResourceProblem(
                num_samples=num_samples,
                cycles_per_sample=computation.cycles_per_sample,
                cpu_frequency_hz=computation.cpu_frequency_hz,
                logit_payload_bits=payload,
                utility=xi_proxy,
                candidate_mask=np.ones(num_clients, dtype=bool),
                local_epochs=int(config["training"]["local_epochs"]),
                total_bandwidth_hz=float(config["wireless"]["total_bandwidth_hz"]),
                latency_threshold_s=float(config["wireless"]["latency_threshold_s"]),
                normalized_transmit_power=float(
                    config["wireless"]["normalized_transmit_power"]
                ),
                normalized_noise_variance=float(
                    config["wireless"]["normalized_noise_variance"]
                ),
                downlink_latency_s=float(config["wireless"]["downlink_latency_s"]),
            )
            csi = InstantaneousCSI(
                average_by_round[round_idx], channel_by_round[round_idx]
            )
            decision = strategy.allocate(problem, csi, round_idx)
            outcome = realize_resource_outcome(
                problem, decision, csi.channel_gain
            )
            scheduled_rounds.append(decision.scheduled)
            success_rounds.append(outcome.success)
            bandwidth_rounds.append(decision.bandwidth_ratio)
            utility_rounds.append(float(xi_proxy[outcome.success].sum()))
        scheduled = np.asarray(scheduled_rounds, dtype=bool)
        success = np.asarray(success_rounds, dtype=bool)
        bandwidth = np.asarray(bandwidth_rounds, dtype=float)
        success_ratio = success.sum(axis=1) / num_clients
        method_results[str(method_id)] = {
            "mean_success_ratio": float(success_ratio.mean()),
            "min_success_ratio": float(success_ratio.min()),
            "max_success_ratio": float(success_ratio.max()),
            "all_success_round_fraction": float(np.mean(success_ratio == 1.0)),
            "mean_scheduled_ratio": float(scheduled.mean()),
            "mean_allocated_bandwidth": float(bandwidth.sum(axis=1).mean()),
            "mean_realized_utility": float(np.mean(utility_rounds)),
            "success_count_by_round": success.sum(axis=1).astype(int).tolist(),
            "scheduled_count_by_round": scheduled.sum(axis=1).astype(int).tolist(),
        }
        arrays[f"{method_id}__scheduled"] = scheduled
        arrays[f"{method_id}__success"] = success
        arrays[f"{method_id}__bandwidth_ratio"] = bandwidth

    proposed_id = "proposed_instantaneous"
    comparisons = {}
    if f"{proposed_id}__scheduled" in arrays:
        proposed_scheduled = arrays[f"{proposed_id}__scheduled"]
        proposed_success = arrays[f"{proposed_id}__success"]
        for method_id in method_results:
            if method_id == proposed_id:
                continue
            scheduled = arrays[f"{method_id}__scheduled"]
            success = arrays[f"{method_id}__success"]
            comparisons[method_id] = {
                "mean_scheduled_hamming_ratio": float(
                    np.mean(scheduled != proposed_scheduled)
                ),
                "rounds_with_different_schedule": int(
                    np.any(scheduled != proposed_scheduled, axis=1).sum()
                ),
                "mean_success_hamming_ratio": float(
                    np.mean(success != proposed_success)
                ),
            }

    reasons = []
    target_low, target_high = proposed_success_target
    proposed = method_results.get(proposed_id)
    if proposed is None:
        reasons.append("Proposed I-CSI replay is missing.")
    else:
        ratio = proposed["mean_success_ratio"]
        if not target_low <= ratio <= target_high:
            reasons.append(
                f"Proposed mean success ratio {ratio:.3f} is outside "
                f"[{target_low:.2f}, {target_high:.2f}]."
            )
        if proposed["all_success_round_fraction"] >= 1.0:
            reasons.append("Every Proposed round successfully includes all clients.")
    result = {
        "source_run": str(run),
        "source_config": str(Path(config_path).resolve()),
        "num_clients": num_clients,
        "num_rounds": len(xi_by_round),
        "methods": method_results,
        "comparison_to_proposed": comparisons,
        "proposed_success_target": [target_low, target_high],
        "meets_calibration_target": not reasons,
        "calibration_reasons": reasons,
    }
    destination = Path(output_path) if output_path else run / "resource_replay.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(destination.with_suffix(".npz"), **arrays)
    return result
