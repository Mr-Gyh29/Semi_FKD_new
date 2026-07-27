import json
import math

import pytest

from src.experiments.candidate_replay import (
    merge_candidate_replays,
    spearman_correlation,
)


def test_spearman_correlation_tracks_order_and_reverse_order():
    assert spearman_correlation([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_correlation_handles_ties_and_constant_values():
    assert spearman_correlation([1, 1, 2], [3, 3, 4]) == pytest.approx(1.0)
    assert math.isnan(spearman_correlation([1, 1, 1], [1, 2, 3]))


def test_merge_candidate_replays_restores_original_pair_order(tmp_path):
    paths = []
    for shard_id, original_index in enumerate((1, 0)):
        candidate_records = []
        for teacher_id, score in enumerate((1.0, 2.0)):
            candidate_records.append(
                {
                    "pair_index": 0,
                    "student_id": original_index,
                    "class_id": original_index,
                    "teacher_id": teacher_id,
                    "surrogate_score": score,
                    "mean_grad_norm_sq": score,
                    "loss_benefit_vs_supervised": score,
                    "accuracy_benefit_vs_supervised": score,
                    "class_loss_benefit_vs_supervised": score,
                    "class_accuracy_benefit_vs_supervised": score,
                }
            )
        payload = {
            "warmup_checkpoint": "/tmp/checkpoint_last.pt",
            "distillation_weight": 0.5,
            "selected_pair_indices": [original_index],
            "pairs": [{"student_id": original_index, "class_id": original_index}],
            "baselines": [{"pair_index": 0}],
            "candidate_records": candidate_records,
        }
        path = tmp_path / f"shard_{shard_id}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)

    merged = merge_candidate_replays(paths)
    assert merged["selected_pair_indices"] == [0, 1]
    assert [pair["student_id"] for pair in merged["pairs"]] == [0, 1]
    assert merged["pair_count"] == 2
    assert merged["candidate_replay_count"] == 4
