import json

import numpy as np
import pytest

from src.experiments.fixed_assignment_horizon import (
    _aggregate,
    _cross_horizon_rankings,
    merge_fixed_assignment_horizon_replays,
    reconstruct_greedy_assignment,
    stratified_adaptation_probe_positions,
)


def test_reconstructs_sequential_assignment_before_certification():
    records = [
        {
            "student_index": 0,
            "lambda": 0.1,
            "class_position": 0,
            "class_id": 4,
            "teacher_id": -1,
            "is_null": True,
            "selection_loss": 1.0,
        },
        {
            "student_index": 0,
            "lambda": 0.1,
            "class_position": 0,
            "class_id": 4,
            "teacher_id": 8,
            "is_null": False,
            "selection_loss": 0.8,
        },
        {
            "student_index": 0,
            "lambda": 0.1,
            "class_position": 1,
            "class_id": 2,
            "teacher_id": -1,
            "is_null": True,
            "selection_loss": 0.8,
        },
        {
            "student_index": 0,
            "lambda": 0.1,
            "class_position": 1,
            "class_id": 2,
            "teacher_id": 3,
            "is_null": False,
            "selection_loss": 0.9,
        },
    ]
    assert reconstruct_greedy_assignment(records, 0, 0.1, 1.0e-12) == {4: 8}


def test_stratified_split_is_disjoint_and_keeps_each_class_for_adaptation():
    targets = np.repeat(np.arange(3), 10)
    adaptation, probe = stratified_adaptation_probe_positions(targets, 0.2, 17)
    assert not set(adaptation) & set(probe)
    assert sorted(adaptation + probe) == list(range(30))
    assert np.bincount(targets[probe], minlength=3).tolist() == [2, 2, 2]
    assert np.all(np.bincount(targets[adaptation], minlength=3) > 0)


def _record(student, weight, horizon, probe, test):
    return {
        "student_index": student,
        "student_id": student + 2,
        "lambda": weight,
        "horizon": horizon,
        "horizon_steps": 1 if horizon == "1_step" else 5,
        "probe_loss_benefit_vs_il": probe,
        "probe_accuracy_benefit_vs_il": probe / 2,
        "test_loss_benefit_vs_il": test,
        "test_accuracy_benefit_vs_il": test / 2,
    }


def test_aggregate_reports_false_acceptance_and_ranking():
    summaries, rankings = _aggregate(
        [
            _record(0, 0.1, "1_step", 0.2, -0.1),
            _record(1, 0.1, "1_step", 0.3, 0.2),
            _record(0, 0.2, "1_step", 0.4, 0.1),
            _record(1, 0.2, "1_step", 0.5, 0.4),
        ],
        1.0e-12,
    )
    first = next(summary for summary in summaries if summary["lambda"] == 0.1)
    assert first["false_acceptance_rate"] == pytest.approx(0.5)
    assert rankings[0]["global_spearman_probe_vs_test_loss"] > 0


def test_cross_horizon_ranking_uses_full_epoch_outcomes():
    records = [
        _record(0, 0.1, "1_step", 0.1, 8.0),
        _record(0, 0.2, "1_step", 0.2, 7.0),
        _record(0, 0.1, "full_epoch", 0.4, 0.3),
        _record(0, 0.2, "full_epoch", 0.3, 0.2),
    ]
    rankings = _cross_horizon_rankings(records)
    one_step = next(item for item in rankings if item["probe_horizon"] == "1_step")
    assert one_step["probe_loss_vs_full_test_loss_spearman"] == pytest.approx(-1.0)


def _shard(path, index):
    records = [
        _record(index, 0.1, "1_step", 0.2, 0.1),
        _record(index, 0.1, "full_epoch", 0.3, 0.2),
    ]
    for record in records:
        record.update(
            {
                "domain_group": 0,
                "architecture": "small_cnn",
                "assignment": {"4": 8},
                "selected_class_count": 1,
                "d004_accepted": True,
            }
        )
    payload = {
        "schema_version": 1,
        "warmup_checkpoint": f"/server-{index}/checkpoint.pt",
        "warmup_checkpoint_sha256": "checkpoint",
        "assignment_replay": f"/server-{index}/d004.json",
        "assignment_replay_sha256": "assignment",
        "lambdas": [0.1],
        "probe_fraction": 0.2,
        "split_seed": 5041,
        "short_horizons": [1, 5],
        "tolerance": 1.0e-12,
        "selected_student_indices": [index],
        "students": [{"student_id": index + 2}],
        "split_audits": [{"student_index": index}],
        "records": records,
        "summaries": [],
        "ranking_summaries": [],
    }
    path.write_text(json.dumps(payload))
    return path


def test_merge_orders_disjoint_shards(tmp_path):
    merged = merge_fixed_assignment_horizon_replays(
        [_shard(tmp_path / "right.json", 1), _shard(tmp_path / "left.json", 0)]
    )
    assert merged["selected_student_indices"] == [0, 1]
    assert [record["student_index"] for record in merged["records"]] == [0, 0, 1, 1]


def test_merge_rejects_overlap(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        merge_fixed_assignment_horizon_replays(
            [_shard(tmp_path / "a.json", 0), _shard(tmp_path / "b.json", 0)]
        )
