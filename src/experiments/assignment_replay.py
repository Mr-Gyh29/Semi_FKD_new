"""Frozen-state replay of complete multi-class teacher assignments."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from torch.nn import functional

from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.distillation.logits_cache import LogitsCache
from src.experiments.candidate_replay import (
    _evaluate_detailed,
    _restore_runtime,
    _select_pairs,
    _snapshot_runtime,
    _train_one_epoch,
)
from src.federation.server import _build_clients, _runtime_device, _seed_runtime
from src.logging.checkpoint import load_checkpoint
from src.metrics.tracker import MetricsTracker
from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.registry import build_teacher_strategy


METHODS = (
    "independent_local",
    "random_teacher",
    "average_logits",
    "shared_teacher_per_class",
    "proposed",
)


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.flatten().to(torch.float64)
    right = right.flatten().to(torch.float64)
    denominator = float(left.norm() * right.norm())
    if denominator <= 1.0e-18:
        return float("nan")
    return float(torch.dot(left, right) / denominator)


def _add_flat_gradients(
    destination: torch.Tensor,
    gradients: tuple[Optional[torch.Tensor], ...],
    parameters: list[torch.nn.Parameter],
) -> None:
    offset = 0
    for gradient, parameter in zip(gradients, parameters):
        size = parameter.numel()
        if gradient is not None:
            destination[offset : offset + size].add_(gradient.detach().reshape(-1))
        offset += size


def _gradient_alignment(
    client,
    teacher_logits: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    distillation_weight: float,
    max_batches: int,
) -> dict[str, float]:
    """Measure full-objective and class-wise gradient alignment on fixed batches."""

    if max_batches < 1:
        raise ValueError("max_gradient_batches must be positive.")
    parameters = [parameter for parameter in client.model.parameters() if parameter.requires_grad]
    dimension = sum(parameter.numel() for parameter in parameters)
    supervised_gradient = torch.zeros(dimension, device=client.device)
    class_gradients = {
        class_id: torch.zeros(dimension, device=client.device)
        for class_id in range(client.num_classes)
        if teacher_logits is not None and bool(has_teacher[class_id])
    }
    samples = 0
    batches = 0
    was_training = client.model.training
    client.model.train()
    try:
        for inputs, labels in client.train_loader:
            inputs = inputs.to(client.device)
            labels = torch.as_tensor(labels, device=client.device, dtype=torch.long)
            logits = client.model(inputs)
            targets = functional.one_hot(labels, num_classes=client.num_classes).to(
                logits.dtype
            )
            objectives = [("supervised", (logits - targets).square().sum())]
            for class_id in class_gradients:
                mask = labels == class_id
                if mask.any():
                    objectives.append(
                        (
                            class_id,
                            (
                                logits[mask] - teacher_logits[class_id]
                            ).square().sum(),
                        )
                    )
            for objective_index, (name, objective) in enumerate(objectives):
                gradients = torch.autograd.grad(
                    objective,
                    parameters,
                    retain_graph=objective_index + 1 < len(objectives),
                    allow_unused=True,
                )
                destination = (
                    supervised_gradient
                    if name == "supervised"
                    else class_gradients[int(name)]
                )
                _add_flat_gradients(destination, gradients, parameters)
            samples += int(inputs.shape[0])
            batches += 1
            if batches >= max_batches:
                break
    finally:
        client.model.train(was_training)
        client.optimizer.zero_grad()
    if samples == 0:
        raise ValueError("Gradient diagnostic loader is empty.")

    supervised_gradient.div_(samples)
    for gradient in class_gradients.values():
        gradient.div_(samples)
    nonzero_class_gradients = [
        gradient for gradient in class_gradients.values() if float(gradient.norm()) > 0
    ]
    if nonzero_class_gradients:
        kd_gradient = torch.stack(nonzero_class_gradients).sum(dim=0)
        class_supervised_cosines = [
            cosine_similarity(gradient, supervised_gradient)
            for gradient in nonzero_class_gradients
        ]
        pairwise_cosines = [
            cosine_similarity(nonzero_class_gradients[left], nonzero_class_gradients[right])
            for left in range(len(nonzero_class_gradients))
            for right in range(left + 1, len(nonzero_class_gradients))
        ]
        class_norm_sum = sum(float(gradient.norm()) for gradient in nonzero_class_gradients)
        coherence = float(kd_gradient.norm()) / class_norm_sum if class_norm_sum else float("nan")
    else:
        kd_gradient = torch.zeros_like(supervised_gradient)
        class_supervised_cosines = []
        pairwise_cosines = []
        coherence = float("nan")
    total_gradient = supervised_gradient + float(distillation_weight) * kd_gradient

    def safe_mean(values: list[float]) -> float:
        return float(np.nanmean(values)) if values else float("nan")

    def safe_min(values: list[float]) -> float:
        return float(np.nanmin(values)) if values else float("nan")

    return {
        "gradient_batches": batches,
        "gradient_samples": samples,
        "supervised_grad_norm": float(supervised_gradient.norm()),
        "kd_grad_norm": float(kd_gradient.norm()),
        "kd_to_supervised_norm_ratio": float(kd_gradient.norm())
        / max(float(supervised_gradient.norm()), 1.0e-18),
        "kd_supervised_cosine": cosine_similarity(kd_gradient, supervised_gradient),
        "total_supervised_cosine": cosine_similarity(total_gradient, supervised_gradient),
        "mean_class_kd_supervised_cosine": safe_mean(class_supervised_cosines),
        "min_class_kd_supervised_cosine": safe_min(class_supervised_cosines),
        "mean_pairwise_class_kd_cosine": safe_mean(pairwise_cosines),
        "min_pairwise_class_kd_cosine": safe_min(pairwise_cosines),
        "negative_pairwise_class_kd_fraction": float(
            np.mean([value < 0 for value in pairwise_cosines])
        )
        if pairwise_cosines
        else float("nan"),
        "class_kd_coherence": coherence,
        "num_class_kd_gradients": len(nonzero_class_gradients),
    }


def _strategy(config: Mapping[str, Any], method: str):
    method_config = copy.deepcopy(dict(config))
    method_config["teacher_selection"] = copy.deepcopy(
        dict(config["teacher_selection"])
    )
    method_config["teacher_selection"]["method"] = method
    return build_teacher_strategy(method_config)


def _assignment_sources(weights: torch.Tensor, local_classes: list[int]) -> dict[str, Any]:
    sources = {}
    for class_id in local_classes:
        teacher_ids = torch.nonzero(weights[:, class_id] > 0, as_tuple=False).flatten()
        sources[str(class_id)] = [
            [int(teacher_id), float(weights[teacher_id, class_id])]
            for teacher_id in teacher_ids
        ]
    return sources


def _aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for distillation_weight in sorted({float(record["lambda"]) for record in records}):
        for method in METHODS:
            selected = [
                record
                for record in records
                if float(record["lambda"]) == distillation_weight
                and record["method"] == method
            ]
            if not selected:
                continue
            numeric_keys = (
                "post_accuracy",
                "post_supervised_loss",
                "accuracy_benefit_vs_supervised",
                "loss_benefit_vs_supervised",
                "train_kd_loss",
                "kd_supervised_cosine",
                "total_supervised_cosine",
                "mean_class_kd_supervised_cosine",
                "mean_pairwise_class_kd_cosine",
                "negative_pairwise_class_kd_fraction",
                "class_kd_coherence",
            )
            summary = {
                "lambda": distillation_weight,
                "method": method,
                "student_count": len(selected),
            }
            for key in numeric_keys:
                values = np.asarray([float(record[key]) for record in selected])
                summary[f"mean_{key}"] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
            summaries.append(summary)
    return summaries


def run_assignment_replay(
    config: Mapping[str, Any],
    warmup_checkpoint: str | Path,
    *,
    lambdas: list[float],
    max_students: int = 4,
    student_indices: Optional[list[int]] = None,
    max_gradient_batches: int = 8,
    download: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    if not lambdas or any(weight <= 0 for weight in lambdas):
        raise ValueError("lambdas must be a nonempty list of positive values.")
    if len(set(lambdas)) != len(lambdas):
        raise ValueError("lambdas must be unique.")

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    seed = int(config["experiment"]["seeds"][0])
    _seed_runtime(seed)
    device = _runtime_device(config)
    data_config = config["data"]
    bundle = load_datasets(
        data_config["dataset"],
        data_config["root"],
        download=download,
        debug_subset=bool(data_config["debug_subset"]),
        debug_train_samples=int(data_config["debug_train_samples"]),
        debug_test_samples=int(data_config["debug_test_samples"]),
        seed_data=int(config["randomness"]["seed_data"]),
    )
    partition = generate_mixed_partition(
        bundle.train_targets,
        bundle.test_targets,
        PartitionConfig.from_mapping(
            data_config, int(config["randomness"]["seed_data"])
        ),
    )
    clients, architectures = _build_clients(config, bundle, partition, device)
    expected_present = torch.as_tensor(partition.class_present, dtype=torch.bool)
    cache = LogitsCache(len(clients), int(data_config["num_classes"]), expected_present)
    tracker = MetricsTracker()
    resumed = load_checkpoint(
        warmup_checkpoint, clients, cache, tracker, architectures
    )
    if resumed.completed_rounds != 0:
        raise ValueError("Assignment replay requires a zero-round warm-up checkpoint.")

    replay_pairs = _select_pairs(
        partition.class_present,
        partition.train_class_counts,
        partition.test_class_counts,
        partition.domain_groups,
        architectures,
        max_students,
    )
    students = [
        {
            "student_id": pair.student_id,
            "domain_group": pair.domain_group,
            "architecture": pair.architecture,
            "local_classes": np.flatnonzero(
                partition.class_present[pair.student_id]
            ).tolist(),
        }
        for pair in replay_pairs
    ]
    if student_indices is None:
        selected_indices = list(range(len(students)))
    else:
        if not student_indices or len(set(student_indices)) != len(student_indices):
            raise ValueError("student_indices must be a nonempty unique list.")
        if min(student_indices) < 0 or max(student_indices) >= len(students):
            raise ValueError("student_indices fall outside the selected student list.")
        selected_indices = student_indices
    selected_students = [students[index] for index in selected_indices]
    emit("selected_students=" + ",".join(str(item["student_id"]) for item in selected_students))

    records = []
    baselines = []
    for local_index, student in enumerate(selected_students):
        student_id = int(student["student_id"])
        client = clients[student_id]
        snapshot = _snapshot_runtime(client)
        before = _evaluate_detailed(client)

        _restore_runtime(client, snapshot)
        baseline_gradients = _gradient_alignment(
            client, None, None, 0.0, max_gradient_batches
        )
        _restore_runtime(client, snapshot)
        baseline_train = _train_one_epoch(client, None, None, 0.0)
        baseline_after = _evaluate_detailed(client)
        baseline = {
            "student_index": selected_indices[local_index],
            "student_id": student_id,
            "domain_group": int(student["domain_group"]),
            "architecture": student["architecture"],
            "local_classes": student["local_classes"],
            "before_accuracy": before["accuracy"],
            "before_supervised_loss": before["supervised_loss"],
            "post_accuracy": baseline_after["accuracy"],
            "post_supervised_loss": baseline_after["supervised_loss"],
            **baseline_train,
            **baseline_gradients,
        }
        baselines.append(baseline)
        emit(f"student={student_id} baseline=complete")

        for weight in sorted(lambdas):
            records.append(
                {
                    **baseline,
                    "lambda": float(weight),
                    "method": "independent_local",
                    "accuracy_benefit_vs_supervised": 0.0,
                    "loss_benefit_vs_supervised": 0.0,
                    "teacher_source_count": 0,
                    "assignment": {},
                }
            )
            state = TeacherSelectionState.from_cache(
                cache,
                round_idx=0,
                distillation_weight=float(weight),
                classwise_predictions=resumed.prediction_cache,
                class_counts=torch.as_tensor(
                    partition.train_class_counts, dtype=torch.float32
                ),
            )
            for method in METHODS[1:]:
                assignment = _strategy(config, method).select(state)
                teacher_logits = assignment.teacher_logits[student_id].to(device)
                has_teacher = assignment.has_teacher[student_id].to(device)
                teacher_weights = assignment.teacher_weights[student_id]

                _restore_runtime(client, snapshot)
                gradients = _gradient_alignment(
                    client,
                    teacher_logits,
                    has_teacher,
                    float(weight),
                    max_gradient_batches,
                )
                _restore_runtime(client, snapshot)
                train = _train_one_epoch(
                    client,
                    teacher_logits,
                    has_teacher,
                    float(weight),
                )
                after = _evaluate_detailed(client)
                records.append(
                    {
                        "student_index": selected_indices[local_index],
                        "student_id": student_id,
                        "domain_group": int(student["domain_group"]),
                        "architecture": student["architecture"],
                        "local_classes": student["local_classes"],
                        "lambda": float(weight),
                        "method": method,
                        "before_accuracy": before["accuracy"],
                        "before_supervised_loss": before["supervised_loss"],
                        "post_accuracy": after["accuracy"],
                        "post_supervised_loss": after["supervised_loss"],
                        "accuracy_benefit_vs_supervised": float(
                            after["accuracy"] - baseline_after["accuracy"]
                        ),
                        "loss_benefit_vs_supervised": float(
                            baseline_after["supervised_loss"]
                            - after["supervised_loss"]
                        ),
                        "teacher_source_count": int(
                            (teacher_weights > 0).any(dim=1).sum()
                        ),
                        "assignment": _assignment_sources(
                            teacher_weights, student["local_classes"]
                        ),
                        **train,
                        **gradients,
                    }
                )
                emit(
                    f"student={student_id} lambda={weight:g} method={method} complete"
                )

    return {
        "warmup_checkpoint": str(Path(warmup_checkpoint).resolve()),
        "lambdas": sorted(float(weight) for weight in lambdas),
        "max_gradient_batches": int(max_gradient_batches),
        "selected_student_indices": selected_indices,
        "students": selected_students,
        "baseline_count": len(baselines),
        "replay_count": len(records),
        "baselines": baselines,
        "records": records,
        "summaries": _aggregate_records(records),
    }


def write_assignment_replay(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "assignment_replay.json"
    csv_path = output / "assignment_replay.csv"
    markdown_path = output / "assignment_replay.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    records = [dict(record) for record in result["records"]]
    for record in records:
        record["local_classes"] = json.dumps(record["local_classes"])
        record["assignment"] = json.dumps(record["assignment"], sort_keys=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        "# Complete Assignment Replay",
        "",
        f"- Students: `{result['baseline_count']}`",
        f"- Method/lambda records: `{result['replay_count']}`",
        f"- Lambdas: `{result['lambdas']}`",
        f"- Gradient diagnostic batches: `{result['max_gradient_batches']}`",
        "",
        "## Aggregate Results",
        "",
        "| Lambda | Method | Accuracy benefit | Loss benefit | KD/supervised cosine | Total/supervised cosine | Pairwise class KD cosine | Negative pair fraction |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in result["summaries"]:
        lines.append(
            f"| {summary['lambda']:.2f} | {summary['method']} | "
            f"{summary['mean_accuracy_benefit_vs_supervised']:.6f} | "
            f"{summary['mean_loss_benefit_vs_supervised']:.6f} | "
            f"{summary['mean_kd_supervised_cosine']:.3f} | "
            f"{summary['mean_total_supervised_cosine']:.3f} | "
            f"{summary['mean_mean_pairwise_class_kd_cosine']:.3f} | "
            f"{summary['mean_negative_pairwise_class_kd_fraction']:.3f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(markdown_path)}


def merge_assignment_replays(paths: list[str | Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two assignment replay shards are required.")
    shards = [json.loads(Path(path).read_text()) for path in paths]
    checkpoints = {shard["warmup_checkpoint"] for shard in shards}
    lambdas = {tuple(shard["lambdas"]) for shard in shards}
    gradient_batches = {int(shard["max_gradient_batches"]) for shard in shards}
    if len(checkpoints) != 1 or len(lambdas) != 1 or len(gradient_batches) != 1:
        raise ValueError("Assignment replay shards use incompatible settings.")
    seen = set()
    students = []
    baselines = []
    records = []
    for shard in shards:
        indices = shard["selected_student_indices"]
        if any(index in seen for index in indices):
            raise ValueError("Assignment replay shards overlap.")
        seen.update(indices)
        students.extend(zip(indices, shard["students"]))
        baselines.extend(shard["baselines"])
        records.extend(shard["records"])
    students.sort(key=lambda item: item[0])
    baselines.sort(key=lambda item: item["student_index"])
    method_order = {method: index for index, method in enumerate(METHODS)}
    records.sort(
        key=lambda item: (
            item["student_index"],
            float(item["lambda"]),
            method_order[item["method"]],
        )
    )
    return {
        "warmup_checkpoint": next(iter(checkpoints)),
        "lambdas": list(next(iter(lambdas))),
        "max_gradient_batches": next(iter(gradient_batches)),
        "selected_student_indices": [index for index, _ in students],
        "students": [student for _, student in students],
        "baseline_count": len(baselines),
        "replay_count": len(records),
        "baselines": baselines,
        "records": records,
        "summaries": _aggregate_records(records),
    }
