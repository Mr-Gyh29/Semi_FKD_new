"""Frozen-state replay for probe-certified device-class teacher selection."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.distillation.logits_cache import LogitsCache
from src.distillation.losses import pfkd_loss, supervised_squared_loss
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


Batch = Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class FixedProbeBatches:
    update: Batch
    selection: tuple[Batch, ...]
    certification: tuple[Batch, ...]


def _checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_batch(inputs: torch.Tensor, labels: torch.Tensor) -> Batch:
    return inputs.detach().cpu().clone(), torch.as_tensor(labels).detach().cpu().clone()


def _collect_fixed_probe_batches(
    client,
    snapshot: Mapping[str, Any],
    *,
    selection_batches: int,
    certification_batches: int,
) -> FixedProbeBatches:
    if selection_batches < 1 or certification_batches < 1:
        raise ValueError("selection_batches and certification_batches must be positive.")
    required = 1 + selection_batches + certification_batches
    _restore_runtime(client, snapshot)
    iterator = iter(client.train_loader)
    batches = []
    try:
        for _ in range(required):
            batches.append(_copy_batch(*next(iterator)))
    except StopIteration as exc:
        raise ValueError(
            f"Client {client.client_id} needs at least {required} probe batches."
        ) from exc
    finally:
        _restore_runtime(client, snapshot)
    return FixedProbeBatches(
        update=batches[0],
        selection=tuple(batches[1 : 1 + selection_batches]),
        certification=tuple(batches[1 + selection_batches :]),
    )


def _mean_supervised_loss(client, batches: Sequence[Batch]) -> float:
    loss_sum = 0.0
    sample_count = 0
    was_training = client.model.training
    client.model.eval()
    try:
        with torch.no_grad():
            for inputs, labels in batches:
                inputs = inputs.to(client.device)
                labels = labels.to(client.device, dtype=torch.long)
                logits = client.model(inputs)
                batch_size = int(inputs.shape[0])
                loss_sum += float(supervised_squared_loss(logits, labels)) * batch_size
                sample_count += batch_size
    finally:
        client.model.train(was_training)
    if sample_count == 0:
        raise ValueError("Probe evaluation batches are empty.")
    return loss_sum / sample_count


def _virtual_one_step_loss(
    client,
    snapshot: Mapping[str, Any],
    update_batch: Batch,
    evaluation_batches: Sequence[Batch],
    teacher_logits: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    distillation_weight: float,
) -> dict[str, float]:
    """Apply one real optimizer step, evaluate it, and restore the frozen state."""

    _restore_runtime(client, snapshot)
    try:
        teachers = None
        teacher_mask = None
        if teacher_logits is not None and has_teacher is not None:
            teachers = teacher_logits.to(client.device)
            teacher_mask = has_teacher.to(client.device)
        inputs, labels = update_batch
        inputs = inputs.to(client.device)
        labels = labels.to(client.device, dtype=torch.long)
        client.model.train()
        client.optimizer.zero_grad()
        logits = client.model(inputs)
        components = pfkd_loss(
            logits,
            labels,
            teachers,
            teacher_mask,
            distillation_weight,
        )
        components.total.backward()
        grad_norm_sq = sum(
            float(parameter.grad.detach().square().sum())
            for parameter in client.model.parameters()
            if parameter.grad is not None
        )
        client.optimizer.step()
        return {
            "probe_supervised_loss": _mean_supervised_loss(
                client, evaluation_batches
            ),
            "update_supervised_loss": float(components.supervised.detach()),
            "update_kd_loss": float(components.kd.detach()),
            "update_total_loss": float(components.total.detach()),
            "update_grad_norm_sq": grad_norm_sq,
        }
    finally:
        _restore_runtime(client, snapshot)


def _teacher_candidates(class_present: np.ndarray, student_id: int, class_id: int) -> list[int]:
    return [
        int(teacher_id)
        for teacher_id in np.flatnonzero(class_present[:, class_id])
        if int(teacher_id) != int(student_id)
    ]


def _greedy_probe_assignment(
    client,
    snapshot: Mapping[str, Any],
    probe_batches: FixedProbeBatches,
    cache: LogitsCache,
    class_present: np.ndarray,
    train_class_counts: np.ndarray,
    distillation_weight: float,
    tolerance: float,
) -> dict[str, Any]:
    num_classes = client.num_classes
    student_id = int(client.client_id)
    teachers = torch.zeros((num_classes, num_classes), dtype=torch.float32)
    has_teacher = torch.zeros(num_classes, dtype=torch.bool)
    teacher_ids = torch.full((num_classes,), -1, dtype=torch.long)
    il_selection = _virtual_one_step_loss(
        client,
        snapshot,
        probe_batches.update,
        probe_batches.selection,
        None,
        None,
        0.0,
    )
    current_loss = float(il_selection["probe_supervised_loss"])
    candidate_records = []
    local_classes = np.flatnonzero(class_present[student_id]).tolist()
    class_order = sorted(
        (int(class_id) for class_id in local_classes),
        key=lambda class_id: (-int(train_class_counts[student_id, class_id]), class_id),
    )

    for class_position, class_id in enumerate(class_order):
        candidate_records.append(
            {
                "class_position": class_position,
                "class_id": class_id,
                "teacher_id": -1,
                "is_null": True,
                "selection_loss": current_loss,
                "selection_benefit_vs_il": float(
                    il_selection["probe_supervised_loss"] - current_loss
                ),
                "incremental_selection_benefit": 0.0,
                "update_supervised_loss": float("nan"),
                "update_kd_loss": float("nan"),
                "update_total_loss": float("nan"),
                "update_grad_norm_sq": float("nan"),
            }
        )
        best_teacher = -1
        best_loss = current_loss
        best_logits = None
        for teacher_id in _teacher_candidates(
            class_present, student_id, class_id
        ):
            trial_teachers = teachers.clone()
            trial_mask = has_teacher.clone()
            trial_teachers[class_id] = cache.logits[teacher_id, class_id]
            trial_mask[class_id] = True
            trial = _virtual_one_step_loss(
                client,
                snapshot,
                probe_batches.update,
                probe_batches.selection,
                trial_teachers,
                trial_mask,
                distillation_weight,
            )
            trial_loss = float(trial["probe_supervised_loss"])
            candidate_records.append(
                {
                    "class_position": class_position,
                    "class_id": class_id,
                    "teacher_id": teacher_id,
                    "is_null": False,
                    "selection_loss": trial_loss,
                    "selection_benefit_vs_il": float(
                        il_selection["probe_supervised_loss"] - trial_loss
                    ),
                    "incremental_selection_benefit": float(current_loss - trial_loss),
                    **{key: value for key, value in trial.items() if key != "probe_supervised_loss"},
                }
            )
            if trial_loss < best_loss - tolerance or (
                abs(trial_loss - best_loss) <= tolerance
                and best_teacher >= 0
                and teacher_id < best_teacher
            ):
                best_teacher = teacher_id
                best_loss = trial_loss
                best_logits = cache.logits[teacher_id, class_id].clone()
        if best_teacher >= 0:
            teachers[class_id] = best_logits
            has_teacher[class_id] = True
            teacher_ids[class_id] = best_teacher
            current_loss = best_loss

    il_certification = _virtual_one_step_loss(
        client,
        snapshot,
        probe_batches.update,
        probe_batches.certification,
        None,
        None,
        0.0,
    )
    if bool(has_teacher.any()):
        selected_certification = _virtual_one_step_loss(
            client,
            snapshot,
            probe_batches.update,
            probe_batches.certification,
            teachers,
            has_teacher,
            distillation_weight,
        )
    else:
        selected_certification = dict(il_certification)
    certification_benefit = float(
        il_certification["probe_supervised_loss"]
        - selected_certification["probe_supervised_loss"]
    )
    accepted = bool(has_teacher.any()) and certification_benefit > tolerance
    if not accepted:
        teachers.zero_()
        has_teacher.zero_()
        teacher_ids.fill_(-1)

    return {
        "teacher_logits": teachers,
        "has_teacher": has_teacher,
        "teacher_ids": teacher_ids,
        "class_order": class_order,
        "candidate_records": candidate_records,
        "il_selection_loss": float(il_selection["probe_supervised_loss"]),
        "selected_selection_loss": current_loss,
        "selection_benefit_vs_il": float(
            il_selection["probe_supervised_loss"] - current_loss
        ),
        "il_certification_loss": float(il_certification["probe_supervised_loss"]),
        "selected_certification_loss": float(
            selected_certification["probe_supervised_loss"]
        ),
        "certification_benefit_vs_il": certification_benefit,
        "accepted": accepted,
    }


def _assignment_from_ids(teacher_ids: torch.Tensor) -> dict[str, int]:
    return {
        str(class_id): int(teacher_id)
        for class_id, teacher_id in enumerate(teacher_ids.tolist())
        if int(teacher_id) >= 0
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for weight in sorted({float(record["lambda"]) for record in records}):
        selected = [record for record in records if float(record["lambda"]) == weight]
        accepted = [record for record in selected if bool(record["accepted"])]
        summaries.append(
            {
                "lambda": weight,
                "student_count": len(selected),
                "acceptance_rate": float(np.mean([record["accepted"] for record in selected])),
                "mean_selected_class_count": float(
                    np.mean([record["selected_class_count"] for record in selected])
                ),
                "mean_selection_benefit_vs_il": float(
                    np.mean([record["selection_benefit_vs_il"] for record in selected])
                ),
                "mean_certification_benefit_vs_il": float(
                    np.mean([record["certification_benefit_vs_il"] for record in selected])
                ),
                "mean_epoch_loss_benefit_vs_il": float(
                    np.mean([record["epoch_loss_benefit_vs_il"] for record in selected])
                ),
                "mean_epoch_accuracy_benefit_vs_il": float(
                    np.mean([record["epoch_accuracy_benefit_vs_il"] for record in selected])
                ),
                "false_acceptance_rate": float(
                    np.mean(
                        [record["epoch_loss_benefit_vs_il"] <= 0 for record in accepted]
                    )
                )
                if accepted
                else float("nan"),
                "certification_epoch_sign_agreement": float(
                    np.mean(
                        [
                            np.sign(record["certification_benefit_vs_il"])
                            == np.sign(record["epoch_loss_benefit_vs_il"])
                            for record in accepted
                        ]
                    )
                )
                if accepted
                else float("nan"),
            }
        )
    return summaries


def run_probe_certification_replay(
    config: Mapping[str, Any],
    warmup_checkpoint: str | Path,
    *,
    lambdas: list[float],
    max_students: int = 4,
    student_indices: Optional[list[int]] = None,
    selection_batches: int = 2,
    certification_batches: int = 2,
    tolerance: float = 1.0e-12,
    download: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    if not lambdas or any(weight <= 0 for weight in lambdas):
        raise ValueError("lambdas must be a nonempty list of positive values.")
    if len(set(lambdas)) != len(lambdas):
        raise ValueError("lambdas must be unique.")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative.")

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
        raise ValueError("Probe replay requires a zero-round warm-up checkpoint.")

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
        selected_indices = list(student_indices)
    selected_students = [students[index] for index in selected_indices]
    emit("selected_students=" + ",".join(str(item["student_id"]) for item in selected_students))

    records = []
    candidate_records = []
    for local_index, student in enumerate(selected_students):
        student_index = selected_indices[local_index]
        student_id = int(student["student_id"])
        client = clients[student_id]
        snapshot = _snapshot_runtime(client)
        probe_batches = _collect_fixed_probe_batches(
            client,
            snapshot,
            selection_batches=selection_batches,
            certification_batches=certification_batches,
        )
        before = _evaluate_detailed(client)
        _restore_runtime(client, snapshot)
        baseline_train = _train_one_epoch(client, None, None, 0.0)
        baseline_after = _evaluate_detailed(client)
        _restore_runtime(client, snapshot)
        emit(f"student={student_id} baseline=complete")

        for weight in sorted(lambdas):
            selected = _greedy_probe_assignment(
                client,
                snapshot,
                probe_batches,
                cache,
                partition.class_present,
                partition.train_class_counts,
                float(weight),
                tolerance,
            )
            for candidate in selected["candidate_records"]:
                candidate_records.append(
                    {
                        "student_index": student_index,
                        "student_id": student_id,
                        "lambda": float(weight),
                        **candidate,
                    }
                )
            if selected["accepted"]:
                _restore_runtime(client, snapshot)
                selected_train = _train_one_epoch(
                    client,
                    selected["teacher_logits"].to(device),
                    selected["has_teacher"].to(device),
                    float(weight),
                )
                selected_after = _evaluate_detailed(client)
            else:
                selected_train = dict(baseline_train)
                selected_after = baseline_after
            _restore_runtime(client, snapshot)
            selected_class_count = int(selected["has_teacher"].sum())
            records.append(
                {
                    "student_index": student_index,
                    "student_id": student_id,
                    "domain_group": int(student["domain_group"]),
                    "architecture": student["architecture"],
                    "local_classes": student["local_classes"],
                    "lambda": float(weight),
                    "accepted": bool(selected["accepted"]),
                    "selected_class_count": selected_class_count,
                    "assignment": _assignment_from_ids(selected["teacher_ids"]),
                    "class_order": selected["class_order"],
                    "before_accuracy": before["accuracy"],
                    "before_supervised_loss": before["supervised_loss"],
                    "il_epoch_accuracy": baseline_after["accuracy"],
                    "il_epoch_supervised_loss": baseline_after["supervised_loss"],
                    "post_epoch_accuracy": selected_after["accuracy"],
                    "post_epoch_supervised_loss": selected_after["supervised_loss"],
                    "epoch_accuracy_benefit_vs_il": float(
                        selected_after["accuracy"] - baseline_after["accuracy"]
                    ),
                    "epoch_loss_benefit_vs_il": float(
                        baseline_after["supervised_loss"]
                        - selected_after["supervised_loss"]
                    ),
                    "il_selection_loss": selected["il_selection_loss"],
                    "selected_selection_loss": selected["selected_selection_loss"],
                    "selection_benefit_vs_il": selected["selection_benefit_vs_il"],
                    "il_certification_loss": selected["il_certification_loss"],
                    "selected_certification_loss": selected[
                        "selected_certification_loss"
                    ],
                    "certification_benefit_vs_il": selected[
                        "certification_benefit_vs_il"
                    ],
                    "train_supervised_loss": selected_train[
                        "train_supervised_loss"
                    ],
                    "train_kd_loss": selected_train["train_kd_loss"],
                }
            )
            emit(
                f"student={student_id} lambda={weight:g} "
                f"accepted={int(selected['accepted'])} classes={selected_class_count} complete"
            )

    checkpoint = Path(warmup_checkpoint)
    return {
        "schema_version": 1,
        "warmup_checkpoint": str(checkpoint.resolve()),
        "warmup_checkpoint_sha256": _checkpoint_sha256(checkpoint),
        "lambdas": sorted(float(weight) for weight in lambdas),
        "selection_batches": int(selection_batches),
        "certification_batches": int(certification_batches),
        "tolerance": float(tolerance),
        "selected_student_indices": selected_indices,
        "students": selected_students,
        "records": records,
        "candidate_records": candidate_records,
        "summaries": _aggregate(records),
    }


def write_probe_certification_replay(
    result: Mapping[str, Any], output_dir: str | Path
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "probe_certification_replay.json"
    csv_path = output / "probe_certification_replay.csv"
    candidate_csv_path = output / "probe_candidate_trace.csv"
    markdown_path = output / "probe_certification_replay.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    records = [dict(record) for record in result["records"]]
    for record in records:
        for key in ("local_classes", "assignment", "class_order"):
            record[key] = json.dumps(record[key], sort_keys=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    candidates = [dict(record) for record in result["candidate_records"]]
    with candidate_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)

    lines = [
        "# Probe-Certified Assignment Replay",
        "",
        f"- Students: `{len(result['students'])}`",
        f"- Lambdas: `{result['lambdas']}`",
        f"- Selection batches: `{result['selection_batches']}`",
        f"- Certification batches: `{result['certification_batches']}`",
        f"- Checkpoint SHA-256: `{result['warmup_checkpoint_sha256']}`",
        "",
        "## Aggregate Results",
        "",
        "| Lambda | Acceptance | Selected classes | Selection benefit | Certification benefit | Epoch loss benefit | Epoch accuracy benefit | False acceptance | Cert./epoch sign agreement |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in result["summaries"]:
        lines.append(
            f"| {summary['lambda']:.2f} | {summary['acceptance_rate']:.3f} | "
            f"{summary['mean_selected_class_count']:.3f} | "
            f"{summary['mean_selection_benefit_vs_il']:.6f} | "
            f"{summary['mean_certification_benefit_vs_il']:.6f} | "
            f"{summary['mean_epoch_loss_benefit_vs_il']:.6f} | "
            f"{summary['mean_epoch_accuracy_benefit_vs_il']:.6f} | "
            f"{summary['false_acceptance_rate']:.3f} | "
            f"{summary['certification_epoch_sign_agreement']:.3f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "candidate_csv": str(candidate_csv_path),
        "markdown": str(markdown_path),
    }


def merge_probe_certification_replays(paths: list[str | Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two probe replay shards are required.")
    shards = [json.loads(Path(path).read_text()) for path in paths]
    compatibility_keys = (
        "schema_version",
        "warmup_checkpoint_sha256",
        "lambdas",
        "selection_batches",
        "certification_batches",
        "tolerance",
    )
    reference = shards[0]
    if any(
        any(shard[key] != reference[key] for key in compatibility_keys)
        for shard in shards[1:]
    ):
        raise ValueError("Probe replay shards use incompatible settings or checkpoints.")
    seen = set()
    students = []
    records = []
    candidate_records = []
    for shard in shards:
        indices = list(shard["selected_student_indices"])
        if any(index in seen for index in indices):
            raise ValueError("Probe replay shards overlap.")
        seen.update(indices)
        students.extend(zip(indices, shard["students"]))
        records.extend(shard["records"])
        candidate_records.extend(shard["candidate_records"])
    students.sort(key=lambda item: item[0])
    records.sort(key=lambda item: (item["student_index"], float(item["lambda"])))
    candidate_records.sort(
        key=lambda item: (
            item["student_index"],
            float(item["lambda"]),
            item["class_position"],
            item["teacher_id"],
        )
    )
    return {
        **{key: reference[key] for key in compatibility_keys},
        "warmup_checkpoint": reference["warmup_checkpoint"],
        "selected_student_indices": [index for index, _ in students],
        "students": [student for _, student in students],
        "records": records,
        "candidate_records": candidate_records,
        "summaries": _aggregate(records),
    }
