import pytest
import torch

from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.proposed import ProposedPersonalizedTeacher


def _score_state():
    logits = torch.zeros((3, 2, 2))
    logits[0, 0] = torch.tensor([0.0, 0.0])
    logits[1, 0] = torch.tensor([1.0, 0.0])
    logits[2, 0] = torch.tensor([10.0, 0.0])
    logits[:, 1] = torch.tensor([0.0, 1.0])
    present = torch.ones((3, 2), dtype=torch.bool)
    return TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=0,
        distillation_weight=0.5,
    )


def test_proposed_implements_best_teacher_score_per_device_class_pair():
    assignment = ProposedPersonalizedTeacher().select(_score_state())
    selected = assignment.metadata["selected_teacher"]
    assert torch.equal(selected[:, 0], torch.tensor([2, 2, 0]))
    assert torch.equal(
        (assignment.teacher_weights[:, :, 0] > 0).sum(dim=1),
        torch.ones(3, dtype=torch.long),
    )
    for student_id in range(3):
        assert selected[student_id, 0] != student_id


def test_proposed_tie_breaks_by_lowest_peer_client_id():
    logits = torch.zeros((3, 2, 2))
    present = torch.ones((3, 2), dtype=torch.bool)
    state = TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=0,
        distillation_weight=0.5,
    )
    selected = ProposedPersonalizedTeacher().select(state).metadata[
        "selected_teacher"
    ]
    assert torch.equal(selected[:, 0], torch.tensor([1, 0, 0]))


def test_explicit_prediction_source_requires_prediction_tensor():
    with pytest.raises(ValueError, match="classwise_predictions are required"):
        ProposedPersonalizedTeacher(
            prediction_source="classwise_predictions"
        ).select(_score_state())


def test_explicit_predictions_change_candidate_score_input():
    state = _score_state()
    predictions = torch.zeros_like(state.cached_logits)
    explicit = TeacherSelectionState(
        cached_logits=state.cached_logits,
        class_present=state.class_present,
        round_idx=0,
        distillation_weight=0.5,
        classwise_predictions=predictions,
    )
    assignment = ProposedPersonalizedTeacher(
        prediction_source="classwise_predictions"
    ).select(explicit)
    assert assignment.metadata["prediction_source"] == "classwise_predictions"
    assert assignment.has_teacher.all()
