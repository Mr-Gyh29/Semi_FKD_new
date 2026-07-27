#!/usr/bin/env python3
"""Compare Proposed and Shared assignments on every valid device-class pair."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.loader import load_yaml
from src.config.validation import validate_config
from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
# Initialize distillation before teacher_selection to respect the package import order.
from src.distillation.logits_cache import LogitsCache  # noqa: F401
from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.registry import build_teacher_strategy


def _strategy(config, method):
    selected = copy.deepcopy(config)
    selected["teacher_selection"]["method"] = method
    return build_teacher_strategy(selected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--lambdas", default="0.05,0.1,0.2,0.5")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    validate_config(config)
    data_config = config["data"]
    bundle = load_datasets(
        data_config["dataset"],
        data_config["root"],
        download=False,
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
    checkpoint = torch.load(args.warmup_checkpoint, map_location="cpu")
    lambdas = [float(value) for value in args.lambdas.split(",")]
    results = []
    proposed_by_lambda = []
    valid = torch.as_tensor(partition.class_present, dtype=torch.bool)
    valid_count = int(valid.sum())
    for weight in lambdas:
        state = TeacherSelectionState(
            cached_logits=checkpoint["logits_cache"],
            class_present=checkpoint["class_present"],
            round_idx=0,
            distillation_weight=weight,
            classwise_predictions=checkpoint["prediction_cache"],
            class_counts=torch.as_tensor(
                partition.train_class_counts, dtype=torch.float32
            ),
        )
        proposed = _strategy(config, "proposed").select(state)
        shared = _strategy(config, "shared_teacher_per_class").select(state)
        proposed_by_lambda.append(proposed.teacher_weights)
        shared_subset_sizes = (
            shared.metadata["shared_subsets"].sum(dim=0).to(torch.int64).tolist()
        )
        proposed_unique_teachers = []
        proposed_max_load_share = []
        for class_id in range(state.num_classes):
            students_for_class = valid[:, class_id]
            selected_weights = proposed.teacher_weights[
                students_for_class, :, class_id
            ]
            teacher_load = (selected_weights > 0).sum(dim=0)
            proposed_unique_teachers.append(int((teacher_load > 0).sum()))
            proposed_max_load_share.append(
                float(teacher_load.max() / max(int(students_for_class.sum()), 1))
            )
        class_exact = 0
        device_exact = 0
        total_variation = []
        proposed_only = 0
        shared_only = 0
        for student_id in range(state.num_clients):
            student_is_exact = True
            for class_id in torch.nonzero(valid[student_id], as_tuple=False).flatten():
                class_id = int(class_id)
                proposed_weights = proposed.teacher_weights[student_id, :, class_id]
                shared_weights = shared.teacher_weights[student_id, :, class_id]
                is_exact = torch.equal(proposed_weights, shared_weights)
                class_exact += int(is_exact)
                student_is_exact = student_is_exact and is_exact
                total_variation.append(
                    float((proposed_weights - shared_weights).abs().sum() / 2)
                )
                proposed_only += int(
                    proposed.has_teacher[student_id, class_id]
                    and not shared.has_teacher[student_id, class_id]
                )
                shared_only += int(
                    shared.has_teacher[student_id, class_id]
                    and not proposed.has_teacher[student_id, class_id]
                )
            device_exact += int(student_is_exact)
        results.append(
            {
                "lambda": weight,
                "valid_device_class_pairs": valid_count,
                "exact_device_class_pairs": class_exact,
                "exact_device_class_rate": class_exact / valid_count,
                "exact_devices": device_exact,
                "exact_device_rate": device_exact / state.num_clients,
                "mean_assignment_total_variation": float(np.mean(total_variation)),
                "proposed_has_teacher_shared_missing": proposed_only,
                "shared_has_teacher_proposed_missing": shared_only,
                "shared_subset_sizes_by_class": shared_subset_sizes,
                "proposed_unique_teachers_by_class": proposed_unique_teachers,
                "proposed_max_teacher_load_share_by_class": proposed_max_load_share,
                "mean_proposed_unique_teachers_per_class": float(
                    np.mean(proposed_unique_teachers)
                ),
                "mean_proposed_max_teacher_load_share": float(
                    np.mean(proposed_max_load_share)
                ),
            }
        )
    base = proposed_by_lambda[0]
    stability = []
    for weight, assignment in zip(lambdas[1:], proposed_by_lambda[1:]):
        matches = []
        for student_id, class_id in torch.nonzero(valid, as_tuple=False):
            matches.append(
                torch.equal(
                    base[int(student_id), :, int(class_id)],
                    assignment[int(student_id), :, int(class_id)],
                )
            )
        stability.append(
            {
                "reference_lambda": lambdas[0],
                "lambda": weight,
                "exact_device_class_rate": float(np.mean(matches)),
            }
        )
    output = {
        "checkpoint": str(Path(args.warmup_checkpoint).resolve()),
        "comparison": results,
        "proposed_lambda_stability": stability,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
