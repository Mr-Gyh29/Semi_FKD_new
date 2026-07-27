"""Device-class pair-wise matching from manuscript Eq. best_teacher."""

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class ProposedPersonalizedTeacher(TeacherSelectionStrategy):
    mode = "proposed"

    def __init__(
        self,
        prediction_source: str = "cached_logits",
        tie_breaking: str = "lowest_client_id",
    ) -> None:
        if tie_breaking != "lowest_client_id":
            raise ValueError("Only lowest_client_id tie-breaking is supported.")
        self.prediction_source = prediction_source
        self.tie_breaking = tie_breaking

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        predictions = state.predictions(self.prediction_source)
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        selected = torch.full(
            (state.num_clients, state.num_classes), -1, dtype=torch.long
        )
        scores = torch.full(
            (state.num_clients, state.num_clients, state.num_classes),
            float("-inf"),
            dtype=torch.float32,
        )
        identity = torch.eye(state.num_classes, dtype=torch.float32)
        for student_id in range(state.num_clients):
            for class_id in torch.nonzero(
                state.class_present[student_id], as_tuple=False
            ).flatten().tolist():
                candidates = torch.nonzero(
                    state.class_present[:, class_id], as_tuple=False
                ).flatten()
                candidates = candidates[candidates != student_id]
                if not candidates.numel():
                    continue
                base = identity[class_id] - predictions[student_id, class_id]
                candidate_vectors = base.unsqueeze(0) + state.distillation_weight * (
                    state.cached_logits[candidates, class_id]
                    - state.cached_logits[student_id, class_id]
                )
                candidate_scores = candidate_vectors.square().sum(dim=1)
                scores[student_id, candidates, class_id] = candidate_scores
                best_position = int(torch.argmax(candidate_scores))
                teacher_id = int(candidates[best_position])
                weights[student_id, teacher_id, class_id] = 1.0
                selected[student_id, class_id] = teacher_id
        return assignment_from_weights(
            state,
            weights,
            self.mode,
            metadata={
                "selected_teacher": selected,
                "candidate_scores": scores,
                "prediction_source": self.prediction_source,
            },
        )
