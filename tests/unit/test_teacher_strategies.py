import torch

from src.teacher_selection.average_logits import AverageLogitsTeacher
from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.independent import IndependentLearning
from src.teacher_selection.proposed import ProposedPersonalizedTeacher
from src.teacher_selection.random_teacher import RandomTeacher
from src.teacher_selection.shared_class import SharedClassTeacher


def _state(round_idx=0):
    present = torch.tensor(
        [
            [True, True, False],
            [True, True, False],
            [True, False, True],
            [False, True, True],
        ]
    )
    logits = torch.zeros((4, 3, 3))
    for client_id in range(4):
        for class_id in torch.nonzero(present[client_id], as_tuple=False).flatten():
            class_index = int(class_id)
            logits[client_id, class_id] = torch.tensor(
                [
                    client_id + 0.1,
                    class_index + 0.2,
                    client_id + class_index + 0.3,
                ]
            )
    counts = present.to(torch.float32) * 10
    return TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=round_idx,
        distillation_weight=0.5,
        class_counts=counts,
    )


def _assert_no_self_or_invalid_teachers(assignment, state):
    diagonal = torch.arange(state.num_clients)
    assert torch.count_nonzero(
        assignment.teacher_weights[diagonal, diagonal, :]
    ) == 0
    invalid = (~state.class_present).unsqueeze(0).expand_as(
        assignment.teacher_weights
    )
    assert torch.count_nonzero(assignment.teacher_weights[invalid]) == 0
    assert torch.allclose(
        assignment.teacher_weights.sum(dim=1),
        assignment.has_teacher.to(torch.float32),
    )


def test_independent_learning_has_no_teacher_anywhere():
    state = _state()
    assignment = IndependentLearning().select(state)
    assert not assignment.has_teacher.any()
    assert torch.count_nonzero(assignment.teacher_weights) == 0
    assert torch.count_nonzero(assignment.teacher_logits) == 0


def test_random_teacher_is_reproducible_and_one_hot():
    state = _state()
    first = RandomTeacher(seed_teacher=123).select(state)
    second = RandomTeacher(seed_teacher=123).select(state)
    assert torch.equal(first.teacher_weights, second.teacher_weights)
    _assert_no_self_or_invalid_teachers(first, state)
    nonzero_counts = (first.teacher_weights > 0).sum(dim=1)
    assert torch.equal(nonzero_counts, first.has_teacher.to(torch.long))


def test_average_logits_uses_every_valid_peer_equally():
    state = _state()
    assignment = AverageLogitsTeacher().select(state)
    _assert_no_self_or_invalid_teachers(assignment, state)
    torch.testing.assert_allclose(
        assignment.teacher_weights[0, :, 0],
        torch.tensor([0.0, 0.5, 0.5, 0.0]),
    )
    expected = (state.cached_logits[1, 0] + state.cached_logits[2, 0]) / 2
    torch.testing.assert_allclose(assignment.teacher_logits[0, 0], expected)


def test_all_strategies_handle_no_peer_teacher():
    present = torch.tensor([[True, False], [False, True]])
    logits = torch.zeros((2, 2, 2))
    counts = present.to(torch.float32)
    state = TeacherSelectionState(
        cached_logits=logits,
        class_present=present,
        round_idx=0,
        distillation_weight=0.5,
        class_counts=counts,
    )
    strategies = [
        IndependentLearning(),
        RandomTeacher(1),
        AverageLogitsTeacher(),
        SharedClassTeacher(),
        ProposedPersonalizedTeacher(),
    ]
    for strategy in strategies:
        assignment = strategy.select(state)
        assert not assignment.has_teacher.any()
        assert torch.count_nonzero(assignment.teacher_weights) == 0
