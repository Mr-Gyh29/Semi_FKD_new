"""Wang JSTSP 2023 PLS-style class-wise shared teacher subset."""

from __future__ import annotations

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class SharedClassTeacher(TeacherSelectionStrategy):
    mode = "shared_teacher_per_class"

    def __init__(
        self,
        prediction_source: str = "cached_logits",
        improvement_tolerance: float = 1.0e-12,
        tie_breaking: str = "lowest_client_id",
    ) -> None:
        if improvement_tolerance < 0:
            raise ValueError("improvement_tolerance cannot be negative.")
        if tie_breaking != "lowest_client_id":
            raise ValueError("Only lowest_client_id tie-breaking is supported.")
        self.prediction_source = prediction_source
        self.improvement_tolerance = float(improvement_tolerance)
        self.tie_breaking = tie_breaking

    def _class_objective(
        self,
        state: TeacherSelectionState,
        predictions: torch.Tensor,
        class_id: int,
        subset: torch.Tensor,
    ) -> float:
        if state.class_counts is None:
            raise ValueError("SharedClassTeacher requires class_counts [K, M].")
        identity = torch.eye(state.num_classes, dtype=torch.float32)
        total_samples = state.class_counts.sum(dim=1)
        objective = torch.tensor(0.0)
        students = torch.nonzero(
            state.class_present[:, class_id], as_tuple=False
        ).flatten()
        for student_id_tensor in students:
            student_id = int(student_id_tensor)
            peers = subset.clone()
            peers[student_id] = False
            vector = identity[class_id] - predictions[student_id, class_id]
            if peers.any():
                shared_teacher = state.cached_logits[peers, class_id].mean(dim=0)
                vector = vector + state.distillation_weight * (
                    shared_teacher - state.cached_logits[student_id, class_id]
                )
            ratio = (
                state.class_counts[student_id, class_id]
                / total_samples[student_id]
            )
            objective = objective + ratio.square() * vector.square().sum()
        return float(objective)

    def _select_subset(
        self,
        state: TeacherSelectionState,
        predictions: torch.Tensor,
        class_id: int,
    ) -> tuple[torch.Tensor, list[float]]:
        subset = state.class_present[:, class_id].clone()
        current = self._class_objective(
            state, predictions, class_id, subset
        )
        history = [current]
        while subset.any():
            selected_ids = torch.nonzero(subset, as_tuple=False).flatten().tolist()
            deletion_scores = []
            for client_id in selected_ids:
                candidate = subset.clone()
                candidate[client_id] = False
                score = self._class_objective(
                    state, predictions, class_id, candidate
                )
                deletion_scores.append((score, client_id, candidate))
            best_score = max(score for score, _, _ in deletion_scores)
            tied = [
                item
                for item in deletion_scores
                if abs(item[0] - best_score) <= self.improvement_tolerance
            ]
            best = min(tied, key=lambda item: item[1])
            if best_score <= current + self.improvement_tolerance:
                break
            current, _, subset = best
            history.append(current)
        return subset, history

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        if state.class_counts is None:
            raise ValueError("SharedClassTeacher requires class_counts [K, M].")
        predictions = state.predictions(self.prediction_source)
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        shared_subsets = torch.zeros(
            (state.num_clients, state.num_classes), dtype=torch.bool
        )
        objective_history = {}
        for class_id in range(state.num_classes):
            if not state.class_present[:, class_id].any():
                objective_history[class_id] = []
                continue
            subset, history = self._select_subset(
                state, predictions, class_id
            )
            shared_subsets[:, class_id] = subset
            objective_history[class_id] = history
            for student_id in torch.nonzero(
                state.class_present[:, class_id], as_tuple=False
            ).flatten().tolist():
                peers = subset.clone()
                peers[student_id] = False
                count = int(peers.sum())
                if count:
                    weights[student_id, peers, class_id] = 1.0 / count
        return assignment_from_weights(
            state,
            weights,
            self.mode,
            metadata={
                "shared_subsets": shared_subsets,
                "objective_history": objective_history,
                "prediction_source": self.prediction_source,
            },
        )
