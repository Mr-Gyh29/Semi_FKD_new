import json

import numpy as np
import pytest

from src.experiments.horizon_matched_selection import (
    _aggregate,
    _copy_first_batches,
    merge_horizon_matched_selection_replays,
    stratified_horizon_matched_positions,
)
import torch
from torch.utils.data import DataLoader, TensorDataset


def test_three_way_split_is_disjoint_stratified_and_complete():
    targets = np.repeat(np.arange(3), 20)
    adaptation, selection, certification = stratified_horizon_matched_positions(
        targets, 0.2, 23
    )
    assert not set(adaptation) & set(selection)
    assert not set(adaptation) & set(certification)
    assert not set(selection) & set(certification)
    assert sorted(adaptation + selection + certification) == list(range(60))
    assert np.bincount(targets[selection], minlength=3).tolist() == [2, 2, 2]
    assert np.bincount(targets[certification], minlength=3).tolist() == [2, 2, 2]


def test_copy_first_batches_stops_at_requested_horizon():
    dataset = TensorDataset(torch.arange(20).view(10, 2), torch.arange(10))
    batches = _copy_first_batches(DataLoader(dataset, batch_size=2), 3)
    assert len(batches) == 3
    assert sum(int(labels.numel()) for _, labels in batches) == 6


def _record(index, weight, accepted, raw_loss, raw_accuracy):
    return {
        "student_index": index,
        "student_id": index + 4,
        "lambda": weight,
        "accepted": accepted,
        "proposed_class_count": 3,
        "committed_class_count": 3 if accepted else 0,
        "selection_benefit_vs_il": 0.3,
        "certification_benefit_vs_il": 0.2 if accepted else -0.1,
        "raw_test_loss_benefit_vs_il": raw_loss,
        "raw_test_accuracy_benefit_vs_il": raw_accuracy,
        "committed_test_loss_benefit_vs_il": raw_loss if accepted else 0.0,
        "committed_test_accuracy_benefit_vs_il": raw_accuracy if accepted else 0.0,
    }


def test_aggregate_applies_null_teacher_fallback():
    summary = _aggregate(
        [
            _record(0, 0.1, True, 0.4, 0.1),
            _record(1, 0.1, False, -0.3, -0.2),
        ]
    )[0]
    assert summary["acceptance_rate"] == pytest.approx(0.5)
    assert summary["mean_raw_test_loss_benefit_vs_il"] == pytest.approx(0.05)
    assert summary["mean_committed_test_loss_benefit_vs_il"] == pytest.approx(0.2)
    assert summary["mean_committed_test_accuracy_benefit_vs_il"] == pytest.approx(0.05)
    assert summary["false_acceptance_rate"] == pytest.approx(0.0)


def _shard(path, index):
    payload = {
        "schema_version": 1,
        "warmup_checkpoint": f"/server-{index}/checkpoint.pt",
        "warmup_checkpoint_sha256": "checkpoint",
        "reference_replay": f"/server-{index}/reference.json",
        "reference_replay_sha256": "reference",
        "lambdas": [0.1],
        "probe_fraction": 0.2,
        "split_seed": 6041,
        "local_steps": 5,
        "tolerance": 1.0e-12,
        "selected_student_indices": [index],
        "students": [{"student_id": index + 4}],
        "split_audits": [{"student_index": index}],
        "records": [_record(index, 0.1, True, 0.2, 0.1)],
        "candidate_records": [
            {
                "student_index": index,
                "lambda": 0.1,
                "class_position": 0,
                "teacher_id": 2,
            }
        ],
    }
    path.write_text(json.dumps(payload))
    return path


def test_merge_orders_disjoint_shards(tmp_path):
    result = merge_horizon_matched_selection_replays(
        [_shard(tmp_path / "right.json", 1), _shard(tmp_path / "left.json", 0)]
    )
    assert result["selected_student_indices"] == [0, 1]
    assert [record["student_index"] for record in result["records"]] == [0, 1]


def test_merge_rejects_overlap(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        merge_horizon_matched_selection_replays(
            [_shard(tmp_path / "a.json", 0), _shard(tmp_path / "b.json", 0)]
        )
