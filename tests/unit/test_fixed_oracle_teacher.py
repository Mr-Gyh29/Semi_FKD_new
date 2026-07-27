import json

import pytest
import torch

from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.fixed_oracle import FixedOracleTeacher


def _oracle(path, records):
    path.write_text(json.dumps({"records": records}))
    return path


def _state():
    present = torch.tensor([[True, True], [True, True], [True, True]])
    logits = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    return TeacherSelectionState(logits, present, 0, 0.2)


def test_fixed_oracle_freezes_ids_but_reads_current_logits(tmp_path):
    records = [
        {"student_id": 0, "lambda": 0.2, "committed_assignment": {"0": 1}},
        {"student_id": 1, "lambda": 0.2, "committed_assignment": {"1": 2}},
        {"student_id": 2, "lambda": 0.2, "committed_assignment": {}},
    ]
    strategy = FixedOracleTeacher(str(_oracle(tmp_path / "oracle.json", records)), 0.2)
    first = strategy.select(_state())
    state = _state()
    changed = state.cached_logits.clone()
    changed[1, 0] += 100
    second = strategy.select(
        TeacherSelectionState(changed, state.class_present, 1, 0.2)
    )
    assert first.teacher_weights[0, 1, 0] == 1
    assert second.teacher_weights[0, 1, 0] == 1
    assert not torch.equal(first.teacher_logits[0, 0], second.teacher_logits[0, 0])


def test_fixed_oracle_requires_complete_client_coverage(tmp_path):
    path = _oracle(
        tmp_path / "oracle.json",
        [{"student_id": 0, "lambda": 0.2, "committed_assignment": {}}],
    )
    with pytest.raises(ValueError, match="coverage mismatch"):
        FixedOracleTeacher(str(path), 0.2).select(_state())
