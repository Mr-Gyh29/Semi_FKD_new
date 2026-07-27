import json

import pytest

from src.experiments.probe_certification import (
    _aggregate,
    merge_probe_certification_replays,
)


def _record(student_index, weight, accepted, benefit):
    return {
        "student_index": student_index,
        "student_id": student_index + 10,
        "lambda": weight,
        "accepted": accepted,
        "selected_class_count": 2 if accepted else 0,
        "selection_benefit_vs_il": benefit,
        "certification_benefit_vs_il": benefit / 2,
        "epoch_loss_benefit_vs_il": benefit / 4,
        "epoch_accuracy_benefit_vs_il": benefit / 8,
    }


def test_aggregate_reports_acceptance_and_paired_benefits():
    summary = _aggregate(
        [_record(0, 0.1, True, 0.4), _record(1, 0.1, False, 0.0)]
    )[0]
    assert summary["acceptance_rate"] == pytest.approx(0.5)
    assert summary["mean_selected_class_count"] == pytest.approx(1.0)
    assert summary["mean_epoch_loss_benefit_vs_il"] == pytest.approx(0.05)
    assert summary["false_acceptance_rate"] == pytest.approx(0.0)
    assert summary["certification_epoch_sign_agreement"] == pytest.approx(1.0)


def test_aggregate_detects_probe_false_acceptance():
    record = _record(0, 0.1, True, -0.2)
    record["selection_benefit_vs_il"] = 0.2
    record["certification_benefit_vs_il"] = 0.1
    summary = _aggregate([record])[0]
    assert summary["false_acceptance_rate"] == pytest.approx(1.0)
    assert summary["certification_epoch_sign_agreement"] == pytest.approx(0.0)


def _shard(path, index):
    payload = {
        "schema_version": 1,
        "warmup_checkpoint": f"/server-{index}/checkpoint.pt",
        "warmup_checkpoint_sha256": "abc123",
        "lambdas": [0.1],
        "selection_batches": 2,
        "certification_batches": 2,
        "tolerance": 1.0e-12,
        "selected_student_indices": [index],
        "students": [{"student_id": index + 10}],
        "records": [_record(index, 0.1, True, 0.2)],
        "candidate_records": [
            {
                "student_index": index,
                "lambda": 0.1,
                "class_position": 0,
                "teacher_id": 3,
            }
        ],
    }
    path.write_text(json.dumps(payload))
    return path


def test_merge_accepts_identical_checkpoint_content_at_different_paths(tmp_path):
    merged = merge_probe_certification_replays(
        [_shard(tmp_path / "right.json", 1), _shard(tmp_path / "left.json", 0)]
    )
    assert merged["selected_student_indices"] == [0, 1]
    assert [record["student_index"] for record in merged["records"]] == [0, 1]


def test_merge_rejects_overlapping_shards(tmp_path):
    first = _shard(tmp_path / "first.json", 0)
    second = _shard(tmp_path / "second.json", 0)
    with pytest.raises(ValueError, match="overlap"):
        merge_probe_certification_replays([first, second])
