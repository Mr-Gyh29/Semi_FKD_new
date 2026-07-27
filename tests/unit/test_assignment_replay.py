import json

import pytest
import torch

from src.experiments.assignment_replay import (
    _aggregate_records,
    cosine_similarity,
    merge_assignment_replays,
)


def test_cosine_similarity_tracks_aligned_and_opposed_vectors():
    assert cosine_similarity(torch.tensor([1.0, 0.0]), torch.tensor([2.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(torch.tensor([1.0, 0.0]), torch.tensor([-2.0, 0.0])) == pytest.approx(-1.0)


def _record(student_index, method, weight, benefit):
    return {
        "student_index": student_index,
        "method": method,
        "lambda": weight,
        "post_accuracy": 0.5 + benefit,
        "post_supervised_loss": 0.5 - benefit,
        "accuracy_benefit_vs_supervised": benefit,
        "loss_benefit_vs_supervised": benefit,
        "train_kd_loss": benefit,
        "kd_supervised_cosine": benefit,
        "total_supervised_cosine": benefit,
        "mean_class_kd_supervised_cosine": benefit,
        "mean_pairwise_class_kd_cosine": benefit,
        "negative_pairwise_class_kd_fraction": benefit,
        "class_kd_coherence": benefit,
    }


def test_aggregate_records_groups_method_and_lambda():
    records = [
        _record(0, "proposed", 0.1, 0.1),
        _record(1, "proposed", 0.1, 0.3),
    ]
    summary = _aggregate_records(records)[0]
    assert summary["student_count"] == 2
    assert summary["mean_accuracy_benefit_vs_supervised"] == pytest.approx(0.2)


def test_merge_assignment_replays_restores_student_order(tmp_path):
    paths = []
    for original_index in (1, 0):
        payload = {
            "warmup_checkpoint": "/tmp/checkpoint.pt",
            "lambdas": [0.1],
            "max_gradient_batches": 2,
            "selected_student_indices": [original_index],
            "students": [{"student_id": original_index}],
            "baselines": [{"student_index": original_index}],
            "records": [_record(original_index, "proposed", 0.1, 0.1)],
        }
        path = tmp_path / f"shard_{original_index}.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
    merged = merge_assignment_replays(paths)
    assert merged["selected_student_indices"] == [0, 1]
    assert [item["student_id"] for item in merged["students"]] == [0, 1]
