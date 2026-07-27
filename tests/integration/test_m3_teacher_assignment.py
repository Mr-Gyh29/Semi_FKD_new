import torch

from src.distillation.logits_cache import LogitsCache
from src.teacher_selection.average_logits import AverageLogitsTeacher
from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.independent import IndependentLearning
from src.teacher_selection.proposed import ProposedPersonalizedTeacher
from src.teacher_selection.random_teacher import RandomTeacher
from src.teacher_selection.shared_class import SharedClassTeacher


def test_all_teacher_strategies_consume_the_same_server_cache_snapshot():
    present = torch.tensor(
        [[True, True], [True, True], [True, True]], dtype=torch.bool
    )
    logits = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[10.0, 0.0], [0.0, 1.0]],
        ]
    )
    cache = LogitsCache(3, 2, present)
    cache.apply_dense_round(
        -1,
        logits,
        present,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.ones(3, dtype=torch.bool),
    )
    state = TeacherSelectionState.from_cache(
        cache.snapshot(),
        round_idx=0,
        distillation_weight=0.5,
        class_counts=torch.full((3, 2), 10.0),
    )
    strategies = [
        IndependentLearning(),
        RandomTeacher(seed_teacher=2026),
        AverageLogitsTeacher(),
        SharedClassTeacher(),
        ProposedPersonalizedTeacher(),
    ]
    for strategy in strategies:
        assignment = strategy.select(state)
        assignment.validate(state)
        assert assignment.teacher_logits.shape == (3, 2, 2)
        assert assignment.teacher_weights.shape == (3, 3, 2)
        assert assignment.has_teacher.shape == (3, 2)
