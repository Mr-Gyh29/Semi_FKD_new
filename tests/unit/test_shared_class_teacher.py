import pytest
import torch

from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.shared_class import SharedClassTeacher


def _pls_state():
    logits = torch.zeros((3, 2, 2))
    logits[0, 0] = torch.tensor([0.0, 0.0])
    logits[1, 0] = torch.tensor([1.0, 0.0])
    logits[2, 0] = torch.tensor([10.0, 0.0])
    logits[:, 1] = torch.tensor([0.0, 1.0])
    present = torch.ones((3, 2), dtype=torch.bool)
    counts = torch.full((3, 2), 10.0)
    return TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=0,
        distillation_weight=0.5,
        class_counts=counts,
    )


def test_pls_deletes_logit_only_when_wang_objective_strictly_improves():
    assignment = SharedClassTeacher().select(_pls_state())
    subsets = assignment.metadata["shared_subsets"]
    assert torch.equal(subsets[:, 0], torch.tensor([True, False, True]))
    history = assignment.metadata["objective_history"][0]
    assert len(history) == 2
    assert history[1] > history[0]


def test_shared_subset_uses_leave_one_out_for_each_student():
    assignment = SharedClassTeacher().select(_pls_state())
    torch.testing.assert_allclose(
        assignment.teacher_weights[0, :, 0], torch.tensor([0.0, 0.0, 1.0])
    )
    torch.testing.assert_allclose(
        assignment.teacher_weights[1, :, 0], torch.tensor([0.5, 0.0, 0.5])
    )
    torch.testing.assert_allclose(
        assignment.teacher_weights[2, :, 0], torch.tensor([1.0, 0.0, 0.0])
    )
    assert assignment.has_teacher[:, 0].all()


def test_shared_selection_is_class_level_not_personalized_subset():
    assignment = SharedClassTeacher().select(_pls_state())
    subsets = assignment.metadata["shared_subsets"]
    assert subsets.shape == (3, 2)
    selected_class_zero = torch.nonzero(subsets[:, 0], as_tuple=False).flatten()
    for student_id in range(3):
        weighted = torch.nonzero(
            assignment.teacher_weights[student_id, :, 0], as_tuple=False
        ).flatten()
        expected = selected_class_zero[selected_class_zero != student_id]
        assert torch.equal(weighted, expected)


def test_shared_teacher_requires_local_class_counts():
    state = _pls_state()
    state_without_counts = TeacherSelectionState(
        cached_logits=state.cached_logits,
        class_present=state.class_present,
        round_idx=0,
        distillation_weight=0.5,
    )
    with pytest.raises(ValueError, match="requires class_counts"):
        SharedClassTeacher().select(state_without_counts)
