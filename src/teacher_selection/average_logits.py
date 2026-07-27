"""Average every available peer logit without quality selection."""

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class AverageLogitsTeacher(TeacherSelectionStrategy):
    mode = "average_logits"

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        for student_id in range(state.num_clients):
            for class_id in torch.nonzero(
                state.class_present[student_id], as_tuple=False
            ).flatten().tolist():
                peers = state.class_present[:, class_id].clone()
                peers[student_id] = False
                count = int(peers.sum())
                if count:
                    weights[student_id, peers, class_id] = 1.0 / count
        return assignment_from_weights(state, weights, self.mode)
