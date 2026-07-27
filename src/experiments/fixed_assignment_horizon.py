"""Multi-horizon replay of fixed teacher assignments on an independent probe split."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Subset

from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.distillation.logits_cache import LogitsCache
from src.distillation.losses import pfkd_loss
from src.experiments.candidate_replay import (
    _evaluate_detailed,
    _restore_runtime,
    _select_pairs,
    _snapshot_runtime,
    spearman_correlation,
)
from src.federation.server import _build_clients, _runtime_device, _seed_runtime
from src.logging.checkpoint import load_checkpoint
from src.metrics.tracker import MetricsTracker


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matching_record(
    records: Sequence[Mapping[str, Any]],
    student_index: int,
    weight: float,
) -> Mapping[str, Any]:
    matches = [
        record
        for record in records
        if int(record["student_index"]) == int(student_index)
        and float(record["lambda"]) == float(weight)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one D004 record for student_index={student_index}, "
            f"lambda={weight}, found {len(matches)}."
        )
    return matches[0]


def reconstruct_greedy_assignment(
    candidate_records: Sequence[Mapping[str, Any]],
    student_index: int,
    weight: float,
    tolerance: float,
) -> dict[int, int]:
    """Recover the pre-certification sequential greedy assignment from D004."""

    selected = [
        record
        for record in candidate_records
        if int(record["student_index"]) == int(student_index)
        and float(record["lambda"]) == float(weight)
    ]
    if not selected:
        raise ValueError(
            f"No candidate trace for student_index={student_index}, lambda={weight}."
        )
    positions = sorted({int(record["class_position"]) for record in selected})
    if positions != list(range(len(positions))):
        raise ValueError("D004 class positions must be contiguous and start at zero.")

    assignment: dict[int, int] = {}
    for position in positions:
        group = [
            record
            for record in selected
            if int(record["class_position"]) == position
        ]
        null_records = [record for record in group if bool(record["is_null"])]
        candidates = [record for record in group if not bool(record["is_null"])]
        if len(null_records) != 1:
            raise ValueError(f"Class position {position} must have one null candidate.")
        class_ids = {int(record["class_id"]) for record in group}
        if len(class_ids) != 1:
            raise ValueError(f"Class position {position} mixes multiple classes.")
        if not candidates:
            continue
        null_loss = float(null_records[0]["selection_loss"])
        best = min(
            candidates,
            key=lambda record: (
                float(record["selection_loss"]),
                int(record["teacher_id"]),
            ),
        )
        if float(best["selection_loss"]) < null_loss - tolerance:
            assignment[next(iter(class_ids))] = int(best["teacher_id"])
    return assignment


def stratified_adaptation_probe_positions(
    targets: Sequence[int],
    probe_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split local positions by class while leaving at least one adaptation sample."""

    labels = np.asarray(targets, dtype=np.int64)
    if labels.ndim != 1 or labels.size < 2:
        raise ValueError("A local split needs at least two one-dimensional labels.")
    if not 0 < probe_fraction < 1:
        raise ValueError("probe_fraction must be in (0, 1).")
    rng = np.random.default_rng(seed)
    adaptation: list[int] = []
    probe: list[int] = []
    for class_id in np.unique(labels):
        positions = np.flatnonzero(labels == class_id)
        if positions.size < 2:
            adaptation.extend(int(position) for position in positions)
            continue
        shuffled = rng.permutation(positions)
        probe_count = max(1, int(round(positions.size * probe_fraction)))
        probe_count = min(probe_count, positions.size - 1)
        probe.extend(int(position) for position in shuffled[:probe_count])
        adaptation.extend(int(position) for position in shuffled[probe_count:])
    rng.shuffle(adaptation)
    rng.shuffle(probe)
    if not adaptation or not probe:
        raise ValueError("The adaptation/probe split produced an empty subset.")
    if set(adaptation) & set(probe):
        raise AssertionError("Adaptation and probe positions overlap.")
    return adaptation, probe


def _copy_batches(loader) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    batches = []
    for inputs, labels in loader:
        batches.append(
            (
                inputs.detach().cpu().clone(),
                torch.as_tensor(labels).detach().cpu().clone(),
            )
        )
    if not batches:
        raise ValueError("Cannot replay an empty loader.")
    return tuple(batches)


def _evaluate_batches(client, batches) -> dict[str, float]:
    loss_sum = 0.0
    correct = 0
    samples = 0
    was_training = client.model.training
    client.model.eval()
    try:
        with torch.no_grad():
            for inputs, labels in batches:
                inputs = inputs.to(client.device)
                labels = labels.to(client.device, dtype=torch.long)
                logits = client.model(inputs)
                targets = functional.one_hot(
                    labels, num_classes=client.num_classes
                ).to(logits.dtype)
                loss_sum += float((logits - targets).square().sum())
                correct += int((logits.argmax(dim=1) == labels).sum())
                samples += int(labels.numel())
    finally:
        client.model.train(was_training)
    if samples == 0:
        raise ValueError("Evaluation batches are empty.")
    return {
        "supervised_loss": loss_sum / samples,
        "accuracy": correct / samples,
        "samples": samples,
    }


def _train_fixed_steps(
    client,
    batches,
    steps: int,
    teacher_logits: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    weight: float,
) -> dict[str, float]:
    if not 1 <= steps <= len(batches):
        raise ValueError("steps must fall within the materialized adaptation epoch.")
    client.model.train()
    supervised_sum = 0.0
    kd_sum = 0.0
    samples = 0
    for inputs, labels in batches[:steps]:
        inputs = inputs.to(client.device)
        labels = labels.to(client.device, dtype=torch.long)
        client.optimizer.zero_grad()
        logits = client.model(inputs)
        components = pfkd_loss(
            logits,
            labels,
            teacher_logits,
            has_teacher,
            weight,
        )
        components.total.backward()
        client.optimizer.step()
        batch_size = int(labels.numel())
        supervised_sum += float(components.supervised.detach()) * batch_size
        kd_sum += float(components.kd.detach()) * batch_size
        samples += batch_size
    return {
        "train_supervised_loss": supervised_sum / samples,
        "train_kd_loss": kd_sum / samples,
        "processed_samples": samples,
    }


def _teacher_tensors(
    assignment: Mapping[int, int],
    cache: LogitsCache,
    num_classes: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    teachers = torch.zeros(
        (num_classes, num_classes), dtype=torch.float32, device=device
    )
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for class_id, teacher_id in assignment.items():
        teachers[int(class_id)] = cache.logits[int(teacher_id), int(class_id)].to(
            device
        )
        mask[int(class_id)] = True
    return teachers, mask


def _sign(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _aggregate(records: Sequence[Mapping[str, Any]], tolerance: float):
    summaries = []
    horizons = sorted(
        {str(record["horizon"]) for record in records},
        key=lambda name: min(
            int(record["horizon_steps"])
            for record in records
            if str(record["horizon"]) == name
        ),
    )
    for horizon in horizons:
        for weight in sorted({float(record["lambda"]) for record in records}):
            selected = [
                record
                for record in records
                if str(record["horizon"]) == horizon
                and float(record["lambda"]) == weight
            ]
            predicted = [
                record
                for record in selected
                if float(record["probe_loss_benefit_vs_il"]) > tolerance
            ]
            rejected = [
                record
                for record in selected
                if float(record["probe_loss_benefit_vs_il"]) <= tolerance
            ]
            summaries.append(
                {
                    "horizon": horizon,
                    "lambda": weight,
                    "student_count": len(selected),
                    "mean_probe_loss_benefit_vs_il": float(
                        np.mean(
                            [
                                record["probe_loss_benefit_vs_il"]
                                for record in selected
                            ]
                        )
                    ),
                    "mean_test_loss_benefit_vs_il": float(
                        np.mean(
                            [record["test_loss_benefit_vs_il"] for record in selected]
                        )
                    ),
                    "mean_test_accuracy_benefit_vs_il": float(
                        np.mean(
                            [
                                record["test_accuracy_benefit_vs_il"]
                                for record in selected
                            ]
                        )
                    ),
                    "probe_acceptance_rate": float(
                        np.mean(
                            [
                                record["probe_loss_benefit_vs_il"] > tolerance
                                for record in selected
                            ]
                        )
                    ),
                    "test_beneficial_rate": float(
                        np.mean(
                            [
                                record["test_loss_benefit_vs_il"] > tolerance
                                for record in selected
                            ]
                        )
                    ),
                    "sign_agreement": float(
                        np.mean(
                            [
                                _sign(record["probe_loss_benefit_vs_il"], tolerance)
                                == _sign(record["test_loss_benefit_vs_il"], tolerance)
                                for record in selected
                            ]
                        )
                    ),
                    "false_acceptance_rate": float(
                        np.mean(
                            [
                                record["test_loss_benefit_vs_il"] <= tolerance
                                for record in predicted
                            ]
                        )
                    )
                    if predicted
                    else float("nan"),
                    "false_rejection_rate": float(
                        np.mean(
                            [
                                record["test_loss_benefit_vs_il"] > tolerance
                                for record in rejected
                            ]
                        )
                    )
                    if rejected
                    else float("nan"),
                }
            )
    rankings = []
    for horizon in horizons:
        selected = [record for record in records if record["horizon"] == horizon]
        per_student = []
        for student_index in sorted(
            {int(record["student_index"]) for record in selected}
        ):
            student_records = [
                record
                for record in selected
                if int(record["student_index"]) == student_index
            ]
            per_student.append(
                spearman_correlation(
                    [
                        float(record["probe_loss_benefit_vs_il"])
                        for record in student_records
                    ],
                    [
                        float(record["test_loss_benefit_vs_il"])
                        for record in student_records
                    ],
                )
            )
        finite = [value for value in per_student if np.isfinite(value)]
        rankings.append(
            {
                "horizon": horizon,
                "global_spearman_probe_vs_test_loss": spearman_correlation(
                    [
                        float(record["probe_loss_benefit_vs_il"])
                        for record in selected
                    ],
                    [
                        float(record["test_loss_benefit_vs_il"])
                        for record in selected
                    ],
                ),
                "mean_student_spearman_probe_vs_test_loss": float(np.mean(finite))
                if finite
                else float("nan"),
                "finite_student_correlations": len(finite),
            }
        )
    return summaries, rankings


def _cross_horizon_rankings(records: Sequence[Mapping[str, Any]]):
    full_epoch = {
        (int(record["student_index"]), float(record["lambda"])): record
        for record in records
        if str(record["horizon"]) == "full_epoch"
    }
    keys = {
        (int(record["student_index"]), float(record["lambda"]))
        for record in records
    }
    if set(full_epoch) != keys:
        raise ValueError("Every student-lambda pair needs one full-epoch record.")
    summaries = []
    horizons = sorted(
        {str(record["horizon"]) for record in records},
        key=lambda name: min(
            int(record["horizon_steps"])
            for record in records
            if str(record["horizon"]) == name
        ),
    )
    for horizon in horizons:
        selected = [record for record in records if record["horizon"] == horizon]
        corresponding_full = [
            full_epoch[(int(record["student_index"]), float(record["lambda"]))]
            for record in selected
        ]
        summaries.append(
            {
                "probe_horizon": horizon,
                "probe_loss_vs_full_test_loss_spearman": spearman_correlation(
                    [
                        float(record["probe_loss_benefit_vs_il"])
                        for record in selected
                    ],
                    [
                        float(record["test_loss_benefit_vs_il"])
                        for record in corresponding_full
                    ],
                ),
                "probe_loss_vs_full_test_accuracy_spearman": spearman_correlation(
                    [
                        float(record["probe_loss_benefit_vs_il"])
                        for record in selected
                    ],
                    [
                        float(record["test_accuracy_benefit_vs_il"])
                        for record in corresponding_full
                    ],
                ),
                "probe_accuracy_vs_full_test_accuracy_spearman": spearman_correlation(
                    [
                        float(record["probe_accuracy_benefit_vs_il"])
                        for record in selected
                    ],
                    [
                        float(record["test_accuracy_benefit_vs_il"])
                        for record in corresponding_full
                    ],
                ),
            }
        )
    return summaries


def run_fixed_assignment_horizon_replay(
    config: Mapping[str, Any],
    warmup_checkpoint: str | Path,
    assignment_replay: str | Path,
    *,
    student_indices: Optional[list[int]] = None,
    probe_fraction: float = 0.2,
    split_seed: int = 5041,
    short_horizons: Sequence[int] = (1, 5),
    tolerance: float = 1.0e-12,
    download: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative.")
    if not short_horizons or any(int(value) < 1 for value in short_horizons):
        raise ValueError("short_horizons must contain positive step counts.")

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    replay_path = Path(assignment_replay)
    replay = json.loads(replay_path.read_text())
    checkpoint_path = Path(warmup_checkpoint)
    checkpoint_sha = _sha256(checkpoint_path)
    if checkpoint_sha != replay["warmup_checkpoint_sha256"]:
        raise ValueError("D004 assignment replay and warm-up checkpoint do not match.")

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
        checkpoint_path, clients, cache, tracker, architectures
    )
    if resumed.completed_rounds != 0:
        raise ValueError("Horizon replay requires a zero-round warm-up checkpoint.")

    replay_pairs = _select_pairs(
        partition.class_present,
        partition.train_class_counts,
        partition.test_class_counts,
        partition.domain_groups,
        architectures,
        len(replay["students"]),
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
    expected_ids = [int(item["student_id"]) for item in replay["students"]]
    actual_ids = [int(item["student_id"]) for item in students]
    if actual_ids != expected_ids:
        raise ValueError("Current config does not reproduce the D004 student list.")
    if student_indices is None:
        selected_indices = list(range(len(students)))
    else:
        selected_indices = [int(index) for index in student_indices]
        if (
            not selected_indices
            or len(set(selected_indices)) != len(selected_indices)
            or min(selected_indices) < 0
            or max(selected_indices) >= len(students)
        ):
            raise ValueError("student_indices are invalid.")

    lambdas = [float(weight) for weight in replay["lambdas"]]
    records = []
    split_audits = []
    for student_index in selected_indices:
        student = students[student_index]
        student_id = int(student["student_id"])
        client = clients[student_id]
        train_dataset = client.train_loader.dataset
        logits_dataset = client.logits_loader.dataset
        if getattr(train_dataset, "indices", None) != getattr(
            logits_dataset, "indices", None
        ):
            raise ValueError("Train and deterministic client views must share indices.")
        source_indices = np.asarray(train_dataset.indices, dtype=np.int64)
        local_targets = bundle.train_targets[source_indices]
        adaptation_positions, probe_positions = (
            stratified_adaptation_probe_positions(
                local_targets,
                probe_fraction,
                split_seed + student_id,
            )
        )
        adaptation_loader = DataLoader(
            Subset(train_dataset, adaptation_positions),
            batch_size=int(config["training"]["batch_size"]),
            shuffle=True,
            generator=torch.Generator().manual_seed(split_seed + student_id),
            drop_last=False,
            num_workers=0,
        )
        probe_loader = DataLoader(
            Subset(logits_dataset, probe_positions),
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        snapshot = _snapshot_runtime(client)
        _restore_runtime(client, snapshot)
        adaptation_batches = _copy_batches(adaptation_loader)
        probe_batches = _copy_batches(probe_loader)
        _restore_runtime(client, snapshot)
        horizon_steps = sorted(
            {
                min(int(value), len(adaptation_batches))
                for value in short_horizons
            }
            | {len(adaptation_batches)}
        )
        horizon_names = {
            steps: "full_epoch"
            if steps == len(adaptation_batches)
            else f"{steps}_step"
            for steps in horizon_steps
        }
        split_audits.append(
            {
                "student_index": student_index,
                "student_id": student_id,
                "adaptation_samples": len(adaptation_positions),
                "probe_samples": len(probe_positions),
                "adaptation_batches": len(adaptation_batches),
                "class_probe_counts": np.bincount(
                    local_targets[probe_positions],
                    minlength=int(data_config["num_classes"]),
                ).tolist(),
            }
        )
        emit(
            f"student={student_id} split={len(adaptation_positions)}/"
            f"{len(probe_positions)} batches={len(adaptation_batches)}"
        )

        baselines = {}
        for steps in horizon_steps:
            _restore_runtime(client, snapshot)
            baseline_train = _train_fixed_steps(
                client,
                adaptation_batches,
                steps,
                None,
                None,
                0.0,
            )
            baselines[steps] = {
                "train": baseline_train,
                "probe": _evaluate_batches(client, probe_batches),
                "test": _evaluate_detailed(client),
            }
            _restore_runtime(client, snapshot)

        for weight in lambdas:
            d004_record = _matching_record(
                replay["records"], student_index, weight
            )
            assignment = reconstruct_greedy_assignment(
                replay["candidate_records"],
                student_index,
                weight,
                float(replay["tolerance"]),
            )
            if bool(d004_record["accepted"]):
                accepted_assignment = {
                    int(class_id): int(teacher_id)
                    for class_id, teacher_id in d004_record["assignment"].items()
                }
                if assignment != accepted_assignment:
                    raise ValueError(
                        "Reconstructed assignment disagrees with accepted D004 record."
                    )
            teachers, mask = _teacher_tensors(
                assignment,
                cache,
                int(data_config["num_classes"]),
                device,
            )
            for steps in horizon_steps:
                _restore_runtime(client, snapshot)
                selected_train = _train_fixed_steps(
                    client,
                    adaptation_batches,
                    steps,
                    teachers,
                    mask,
                    weight,
                )
                selected_probe = _evaluate_batches(client, probe_batches)
                selected_test = _evaluate_detailed(client)
                _restore_runtime(client, snapshot)
                baseline = baselines[steps]
                probe_loss_benefit = float(
                    baseline["probe"]["supervised_loss"]
                    - selected_probe["supervised_loss"]
                )
                test_loss_benefit = float(
                    baseline["test"]["supervised_loss"]
                    - selected_test["supervised_loss"]
                )
                records.append(
                    {
                        "student_index": student_index,
                        "student_id": student_id,
                        "domain_group": int(student["domain_group"]),
                        "architecture": student["architecture"],
                        "lambda": weight,
                        "horizon": horizon_names[steps],
                        "horizon_steps": steps,
                        "assignment": {
                            str(class_id): teacher_id
                            for class_id, teacher_id in assignment.items()
                        },
                        "selected_class_count": len(assignment),
                        "d004_accepted": bool(d004_record["accepted"]),
                        "il_probe_supervised_loss": baseline["probe"][
                            "supervised_loss"
                        ],
                        "kd_probe_supervised_loss": selected_probe[
                            "supervised_loss"
                        ],
                        "probe_loss_benefit_vs_il": probe_loss_benefit,
                        "probe_accuracy_benefit_vs_il": float(
                            selected_probe["accuracy"]
                            - baseline["probe"]["accuracy"]
                        ),
                        "il_test_supervised_loss": baseline["test"][
                            "supervised_loss"
                        ],
                        "kd_test_supervised_loss": selected_test[
                            "supervised_loss"
                        ],
                        "test_loss_benefit_vs_il": test_loss_benefit,
                        "test_accuracy_benefit_vs_il": float(
                            selected_test["accuracy"]
                            - baseline["test"]["accuracy"]
                        ),
                        "probe_test_loss_sign_agreement": (
                            _sign(probe_loss_benefit, tolerance)
                            == _sign(test_loss_benefit, tolerance)
                        ),
                        "train_supervised_loss": selected_train[
                            "train_supervised_loss"
                        ],
                        "train_kd_loss": selected_train["train_kd_loss"],
                    }
                )
            emit(
                f"student={student_id} lambda={weight:g} "
                f"classes={len(assignment)} complete"
            )

    summaries, rankings = _aggregate(records, tolerance)
    return {
        "schema_version": 1,
        "warmup_checkpoint": str(checkpoint_path.resolve()),
        "warmup_checkpoint_sha256": checkpoint_sha,
        "assignment_replay": str(replay_path.resolve()),
        "assignment_replay_sha256": _sha256(replay_path),
        "lambdas": lambdas,
        "probe_fraction": float(probe_fraction),
        "split_seed": int(split_seed),
        "short_horizons": [int(value) for value in short_horizons],
        "tolerance": float(tolerance),
        "selected_student_indices": selected_indices,
        "students": [students[index] for index in selected_indices],
        "split_audits": split_audits,
        "records": records,
        "summaries": summaries,
        "ranking_summaries": rankings,
        "cross_horizon_rankings": _cross_horizon_rankings(records),
    }


def merge_fixed_assignment_horizon_replays(
    paths: Sequence[str | Path],
) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two horizon replay shards are required.")
    shards = [json.loads(Path(path).read_text()) for path in paths]
    compatibility = (
        "schema_version",
        "warmup_checkpoint_sha256",
        "assignment_replay_sha256",
        "lambdas",
        "probe_fraction",
        "split_seed",
        "short_horizons",
        "tolerance",
    )
    reference = shards[0]
    if any(
        any(shard[key] != reference[key] for key in compatibility)
        for shard in shards[1:]
    ):
        raise ValueError("Horizon replay shards are incompatible.")
    seen = set()
    indexed_students = []
    records = []
    split_audits = []
    for shard in shards:
        indices = [int(index) for index in shard["selected_student_indices"]]
        if any(index in seen for index in indices):
            raise ValueError("Horizon replay shards overlap.")
        seen.update(indices)
        indexed_students.extend(zip(indices, shard["students"]))
        records.extend(shard["records"])
        split_audits.extend(shard["split_audits"])
    indexed_students.sort(key=lambda item: item[0])
    records.sort(
        key=lambda record: (
            int(record["student_index"]),
            float(record["lambda"]),
            int(record["horizon_steps"]),
        )
    )
    split_audits.sort(key=lambda record: int(record["student_index"]))
    summaries, rankings = _aggregate(records, float(reference["tolerance"]))
    return {
        **{key: reference[key] for key in compatibility},
        "warmup_checkpoint": reference["warmup_checkpoint"],
        "assignment_replay": reference["assignment_replay"],
        "selected_student_indices": [index for index, _ in indexed_students],
        "students": [student for _, student in indexed_students],
        "split_audits": split_audits,
        "records": records,
        "summaries": summaries,
        "ranking_summaries": rankings,
        "cross_horizon_rankings": _cross_horizon_rankings(records),
    }


def write_fixed_assignment_horizon_replay(
    result: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "fixed_assignment_horizon.json"
    csv_path = output / "fixed_assignment_horizon.csv"
    markdown_path = output / "fixed_assignment_horizon.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    records = [dict(record) for record in result["records"]]
    for record in records:
        record["assignment"] = json.dumps(record["assignment"], sort_keys=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        "# Fixed-Assignment Horizon Replay",
        "",
        f"- Students: `{len(result['students'])}`",
        f"- Lambdas: `{result['lambdas']}`",
        f"- Probe fraction: `{result['probe_fraction']}`",
        f"- Split seed: `{result['split_seed']}`",
        f"- Checkpoint SHA-256: `{result['warmup_checkpoint_sha256']}`",
        f"- D004 replay SHA-256: `{result['assignment_replay_sha256']}`",
        "",
        "## Aggregate Results",
        "",
        "| Horizon | Lambda | Probe loss benefit | Test loss benefit | Test accuracy benefit | Probe accepts | Test beneficial | Sign agreement | False acceptance | False rejection |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in result["summaries"]:
        lines.append(
            f"| {summary['horizon']} | {summary['lambda']:.2f} | "
            f"{summary['mean_probe_loss_benefit_vs_il']:.6f} | "
            f"{summary['mean_test_loss_benefit_vs_il']:.6f} | "
            f"{summary['mean_test_accuracy_benefit_vs_il']:.6f} | "
            f"{summary['probe_acceptance_rate']:.3f} | "
            f"{summary['test_beneficial_rate']:.3f} | "
            f"{summary['sign_agreement']:.3f} | "
            f"{summary['false_acceptance_rate']:.3f} | "
            f"{summary['false_rejection_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Ranking Agreement",
            "",
            "| Horizon | Global Spearman | Mean per-student Spearman | Finite students |",
            "|---|---:|---:|---:|",
        ]
    )
    for summary in result["ranking_summaries"]:
        lines.append(
            f"| {summary['horizon']} | "
            f"{summary['global_spearman_probe_vs_test_loss']:.3f} | "
            f"{summary['mean_student_spearman_probe_vs_test_loss']:.3f} | "
            f"{summary['finite_student_correlations']} |"
        )
    lines.extend(
        [
            "",
            "## Prediction of Full-Epoch Outcomes",
            "",
            "| Probe horizon | Probe loss vs. full test loss | Probe loss vs. full test accuracy | Probe accuracy vs. full test accuracy |",
            "|---|---:|---:|---:|",
        ]
    )
    for summary in result["cross_horizon_rankings"]:
        lines.append(
            f"| {summary['probe_horizon']} | "
            f"{summary['probe_loss_vs_full_test_loss_spearman']:.3f} | "
            f"{summary['probe_loss_vs_full_test_accuracy_spearman']:.3f} | "
            f"{summary['probe_accuracy_vs_full_test_accuracy_spearman']:.3f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(markdown_path),
    }
