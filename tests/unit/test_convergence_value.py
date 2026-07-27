import pytest
import torch

from src.distillation.convergence_value import (
    compute_xi_proxy,
    utility_ins,
    utility_realized,
    utility_sta,
)
from src.teacher_selection.base import (
    TeacherSelectionState,
    assignment_from_weights,
)


def _state_and_assignment():
    logits = torch.tensor(
        [
            [[0.2, 0.1], [0.1, 0.7]],
            [[0.8, 0.0], [0.2, 0.6]],
        ],
        dtype=torch.float32,
    )
    present = torch.ones((2, 2), dtype=torch.bool)
    counts = torch.tensor([[3, 1], [1, 3]])
    state = TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=0,
        distillation_weight=0.5,
        class_counts=counts,
    )
    weights = torch.zeros((2, 2, 2))
    weights[0, 1, 0] = 1.0
    weights[1, 0, 1] = 1.0
    return state, assignment_from_weights(state, weights, "test")


def test_xi_proxy_uses_teacher_delta_and_squared_class_sample_fraction():
    state, assignment = _state_and_assignment()
    result = compute_xi_proxy(state, assignment)

    labels = torch.eye(2).unsqueeze(0).expand(2, -1, -1)
    delta = torch.zeros_like(state.cached_logits)
    delta[assignment.has_teacher] = (
        assignment.teacher_logits[assignment.has_teacher]
        - state.cached_logits[assignment.has_teacher]
    )
    expected_score = (
        labels - state.cached_logits + 0.5 * delta
    ).square().sum(dim=2)
    expected_fraction = state.class_counts / state.class_counts.sum(
        dim=1, keepdim=True
    )
    expected_xi = (expected_fraction.square() * expected_score).sum(dim=1)

    torch.testing.assert_close(result.class_score, expected_score)
    torch.testing.assert_close(result.class_fraction, expected_fraction)
    torch.testing.assert_close(result.xi_proxy, expected_xi)


def test_no_teacher_uses_supervised_residual_not_zero_teacher_logits():
    state, _ = _state_and_assignment()
    weights = torch.zeros((2, 2, 2))
    assignment = assignment_from_weights(state, weights, "none")
    result = compute_xi_proxy(state, assignment)
    expected = (torch.eye(2).unsqueeze(0) - state.cached_logits).square().sum(2)
    torch.testing.assert_close(result.class_score, expected)


def test_xi_proxy_requires_class_counts():
    state, assignment = _state_and_assignment()
    missing = TeacherSelectionState(
        cached_logits=state.cached_logits,
        class_present=state.class_present,
        round_idx=0,
        distillation_weight=0.5,
    )
    missing_assignment = assignment_from_weights(
        missing, assignment.teacher_weights, "test"
    )
    with pytest.raises(ValueError, match="class_counts"):
        compute_xi_proxy(missing, missing_assignment)


def test_utility_aggregations_follow_metric_definitions():
    xi = torch.tensor([1.0, 2.0, 4.0])
    scheduled = torch.tensor([True, True, False])
    success = torch.tensor([True, False, False])
    probability = torch.tensor([0.5, 0.25, 0.0])
    assert utility_ins(xi, scheduled) == pytest.approx(3.0)
    assert utility_sta(xi, probability) == pytest.approx(1.0)
    assert utility_realized(xi, scheduled, success) == pytest.approx(1.0)
