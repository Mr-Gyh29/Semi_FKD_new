"""Post-hoc diagnostics for teacher-selection pilot runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


METHODS = (
    "independent_local",
    "random_teacher",
    "average_logits",
    "shared_teacher_per_class",
    "proposed_teacher",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _run_dir(scenario_root: Path, method: str) -> Path:
    matches = list((scenario_root / "run").glob(f"*/{method}/**/metrics_round.csv"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one completed {method} run under {scenario_root}, "
            f"found {len(matches)}."
        )
    return matches[0].parent


def _selected_teacher(weights: np.ndarray) -> np.ndarray:
    selected = np.argmax(weights, axis=2).astype(np.int64)
    selected[np.sum(weights, axis=2) <= 0] = -1
    return selected


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _percentile(selected_value: float, candidate_values: np.ndarray) -> float:
    return float(np.mean(candidate_values <= selected_value))


def analyze_teacher_scenario(scenario_root: str | Path) -> dict[str, Any]:
    root = Path(scenario_root).resolve()
    runs = {method: _run_dir(root, method) for method in METHODS}
    method_summary: dict[str, dict[str, float]] = {}
    round_rows: dict[str, list[dict[str, str]]] = {}
    resource: dict[str, Any] = {}
    for method, run in runs.items():
        rows = _read_csv(run / "metrics_round.csv")
        round_rows[method] = rows
        accuracy = np.asarray([float(row["avg_local_acc"]) for row in rows])
        supervised = np.asarray(
            [float(row["mean_train_supervised_loss"]) for row in rows]
        )
        kd = np.asarray([float(row["mean_train_kd_loss"]) for row in rows])
        method_summary[method] = {
            "final_accuracy": float(accuracy[-1]),
            "run_mean_accuracy": float(accuracy.mean()),
            "last5_accuracy": float(accuracy[-5:].mean()),
            "round0_xi_proxy_sum": float(rows[0]["xi_proxy_sum"]),
            "mean_xi_proxy_sum": float(
                np.mean([float(row["xi_proxy_sum"]) for row in rows])
            ),
            "mean_train_supervised_loss": float(supervised.mean()),
            "mean_train_kd_loss": float(kd.mean()),
            "kd_to_supervised_ratio": float(
                kd.mean() / supervised.mean() if supervised.mean() else 0.0
            ),
            "total_successful_updates": int(
                sum(int(row["num_successful"]) for row in rows)
            ),
        }
        resource[method] = np.load(run / "resource_decisions.npz")

    proposed_run = runs["proposed_teacher"]
    teacher = np.load(proposed_run / "teacher_assignments.npz")
    weights = teacher["teacher_weights"]
    has_teacher = teacher["has_teacher"].astype(bool)
    selected = _selected_teacher(weights)
    rounds, clients, _, classes = weights.shape

    partition = json.loads((proposed_run / "partition.json").read_text())
    present = np.asarray(partition["class_present"], dtype=bool)
    class_counts = np.asarray(partition["train_class_counts"], dtype=float)
    total_counts = class_counts.sum(axis=1)
    domains = np.asarray(partition["domain_groups"])
    architecture_payload = json.loads(
        (proposed_run / "architecture_mapping.json").read_text()
    )
    architectures = np.asarray(
        [architecture_payload["client_architectures"][str(k)] for k in range(clients)]
    )

    candidate_counts = []
    same_domain = []
    same_domain_baseline = []
    same_architecture = []
    same_architecture_baseline = []
    class_quantity_percentiles = []
    class_quantity_ratios = []
    total_quantity_percentiles = []
    unique_teacher_counts = []
    max_teacher_load_shares = []
    teacher_load_hhi = []
    personalized_unique_ratios = []
    teacher_accuracy_percentiles = []
    teacher_accuracy_advantages = []

    client_rows = _read_csv(proposed_run / "metrics_client_round.csv")
    local_accuracy = np.zeros((rounds, clients), dtype=float)
    for row in client_rows:
        local_accuracy[int(row["round_idx"]), int(row["client_id"])] = float(
            row["local_accuracy"]
        )

    for round_idx in range(rounds):
        round_selected = selected[round_idx][has_teacher[round_idx]]
        load = np.bincount(round_selected, minlength=clients).astype(float)
        load /= max(load.sum(), 1.0)
        unique_teacher_counts.append(float(np.count_nonzero(load)))
        max_teacher_load_shares.append(float(load.max()))
        teacher_load_hhi.append(float(np.square(load).sum()))
        for class_id in range(classes):
            students = np.flatnonzero(has_teacher[round_idx, :, class_id])
            if students.size:
                unique = np.unique(selected[round_idx, students, class_id]).size
                personalized_unique_ratios.append(float(unique / students.size))
        for student_id, class_id in np.argwhere(has_teacher[round_idx]):
            teacher_id = int(selected[round_idx, student_id, class_id])
            candidates = np.flatnonzero(present[:, class_id])
            candidates = candidates[candidates != student_id]
            candidate_counts.append(float(candidates.size))
            same_domain.append(float(domains[teacher_id] == domains[student_id]))
            same_domain_baseline.append(
                float(np.mean(domains[candidates] == domains[student_id]))
            )
            same_architecture.append(
                float(architectures[teacher_id] == architectures[student_id])
            )
            same_architecture_baseline.append(
                float(np.mean(architectures[candidates] == architectures[student_id]))
            )
            candidate_class_counts = class_counts[candidates, class_id]
            selected_class_count = class_counts[teacher_id, class_id]
            class_quantity_percentiles.append(
                _percentile(selected_class_count, candidate_class_counts)
            )
            class_quantity_ratios.append(
                float(selected_class_count / candidate_class_counts.mean())
            )
            total_quantity_percentiles.append(
                _percentile(total_counts[teacher_id], total_counts[candidates])
            )
            if round_idx > 0:
                candidate_accuracy = local_accuracy[round_idx - 1, candidates]
                selected_accuracy = local_accuracy[round_idx - 1, teacher_id]
                teacher_accuracy_percentiles.append(
                    _percentile(selected_accuracy, candidate_accuracy)
                )
                teacher_accuracy_advantages.append(
                    float(selected_accuracy - candidate_accuracy.mean())
                )

    assignment_change = []
    for round_idx in range(1, rounds):
        valid = has_teacher[round_idx] & has_teacher[round_idx - 1]
        assignment_change.extend(
            (selected[round_idx][valid] != selected[round_idx - 1][valid])
            .astype(float)
            .tolist()
        )

    random_teacher = np.load(runs["random_teacher"] / "teacher_assignments.npz")
    random_selected = _selected_teacher(random_teacher["teacher_weights"])
    comparable = has_teacher & random_teacher["has_teacher"].astype(bool)
    agreement_all = float(np.mean(selected[comparable] == random_selected[comparable]))
    comparable_round0 = comparable[0]
    agreement_round0 = float(
        np.mean(selected[0][comparable_round0] == random_selected[0][comparable_round0])
    )

    proposed_success = resource["proposed_teacher"]["success"].astype(bool)
    stale_ages = []
    stale_fraction = []
    last_success = np.full(clients, -1, dtype=int)
    for round_idx in range(rounds):
        round_ages = []
        for student_id, class_id in np.argwhere(has_teacher[round_idx]):
            teacher_id = selected[round_idx, student_id, class_id]
            round_ages.append(max(0, round_idx - 1 - last_success[teacher_id]))
        stale_ages.extend(round_ages)
        stale_fraction.extend(float(age > 0) for age in round_ages)
        last_success[proposed_success[round_idx]] = round_idx

    schedule_comparison = {}
    proposed_schedule = resource["proposed_teacher"]["scheduled"].astype(bool)
    proposed_outcome = resource["proposed_teacher"]["success"].astype(bool)
    for method in METHODS[:-1]:
        schedule = resource[method]["scheduled"].astype(bool)
        outcome = resource[method]["success"].astype(bool)
        schedule_comparison[method] = {
            "scheduled_disagreement_rate": float(np.mean(schedule != proposed_schedule)),
            "success_disagreement_rate": float(np.mean(outcome != proposed_outcome)),
        }

    kd_methods = ("random_teacher", "average_logits", "shared_teacher_per_class")
    round0_kd_xi = {
        method: method_summary[method]["round0_xi_proxy_sum"]
        for method in (*kd_methods, "proposed_teacher")
    }
    best_baseline_xi = max(round0_kd_xi[method] for method in kd_methods)

    return {
        "scenario_root": str(root),
        "methods": method_summary,
        "round0_surrogate_check": {
            "xi_proxy_sum": round0_kd_xi,
            "proposed_minus_best_kd_baseline": float(
                round0_kd_xi["proposed_teacher"] - best_baseline_xi
            ),
            "proposed_is_maximum": bool(
                round0_kd_xi["proposed_teacher"] >= best_baseline_xi - 1.0e-8
            ),
        },
        "proposed_assignment": {
            "teacher_coverage": float(has_teacher.sum() / np.broadcast_to(present, has_teacher.shape).sum()),
            "mean_candidate_count": _mean(candidate_counts),
            "mean_unique_teachers_per_round": _mean(unique_teacher_counts),
            "mean_max_teacher_load_share": _mean(max_teacher_load_shares),
            "mean_teacher_load_hhi": _mean(teacher_load_hhi),
            "mean_personalized_unique_ratio": _mean(personalized_unique_ratios),
            "assignment_change_rate": _mean(assignment_change),
            "agreement_with_random_round0": agreement_round0,
            "agreement_with_random_all_rounds": agreement_all,
            "same_domain_rate": _mean(same_domain),
            "candidate_same_domain_rate": _mean(same_domain_baseline),
            "same_architecture_rate": _mean(same_architecture),
            "candidate_same_architecture_rate": _mean(same_architecture_baseline),
            "selected_class_quantity_percentile": _mean(class_quantity_percentiles),
            "selected_class_quantity_to_candidate_mean": _mean(class_quantity_ratios),
            "selected_total_quantity_percentile": _mean(total_quantity_percentiles),
            "selected_previous_local_accuracy_percentile": _mean(teacher_accuracy_percentiles),
            "selected_previous_local_accuracy_advantage": _mean(teacher_accuracy_advantages),
            "mean_selected_teacher_staleness_rounds": _mean(stale_ages),
            "stale_teacher_fraction": _mean(stale_fraction),
        },
        "schedule_comparison_to_proposed": schedule_comparison,
        "instrumentation_gaps": [
            "candidate_scores were not serialized, so per-round score dispersion cannot be reconstructed",
            "per-client per-class validation accuracy was not serialized, so true class-wise teacher quality is unavailable",
            "classwise_predictions are currently copied from raw classwise logits and are not an independent prediction signal",
        ],
    }


def write_teacher_diagnostics(result: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "teacher_diagnostics.json"
    markdown_path = output / "teacher_diagnostics.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    methods = result["methods"]
    assignment = result["proposed_assignment"]
    surrogate = result["round0_surrogate_check"]
    lines = [
        "# Teacher Selection Diagnostics",
        "",
        f"Scenario: `{result['scenario_root']}`",
        "",
        "## Method Outcomes",
        "",
        "| Method | Final acc. | Run mean | Last-5 | Mean KD loss | KD/supervised | Updates |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = methods[method]
        lines.append(
            f"| {method} | {100*item['final_accuracy']:.3f}% | "
            f"{100*item['run_mean_accuracy']:.3f}% | {100*item['last5_accuracy']:.3f}% | "
            f"{item['mean_train_kd_loss']:.4f} | {item['kd_to_supervised_ratio']:.3f} | "
            f"{item['total_successful_updates']} |"
        )
    lines.extend(
        [
            "",
            "## Surrogate Check",
            "",
            f"- Proposed is round-0 maximum: `{surrogate['proposed_is_maximum']}`.",
            f"- Proposed minus best KD baseline xi sum: `{surrogate['proposed_minus_best_kd_baseline']:.6f}`.",
            "",
            "## Proposed Assignment",
            "",
        ]
    )
    for key, value in assignment.items():
        lines.append(f"- `{key}`: `{value:.6f}`")
    lines.extend(["", "## Instrumentation Gaps", ""])
    lines.extend(f"- {item}." for item in result["instrumentation_gaps"])
    markdown_path.write_text("\n".join(lines) + "\n")
    return {"json": str(json_path), "markdown": str(markdown_path)}
