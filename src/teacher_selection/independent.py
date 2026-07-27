"""Independent learning: no external teacher knowledge."""

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class IndependentLearning(TeacherSelectionStrategy):
    mode = "independent_local"

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        return assignment_from_weights(state, weights, self.mode)
