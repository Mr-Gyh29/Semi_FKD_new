"""Uniformly random single peer teacher for each device-class pair."""

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class RandomTeacher(TeacherSelectionStrategy):
    mode = "random_teacher"

    def __init__(self, seed_teacher: int) -> None:
        if seed_teacher < 0:
            raise ValueError("seed_teacher cannot be negative.")
        self.seed_teacher = int(seed_teacher)

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        generator = torch.Generator()
        generator.manual_seed(self.seed_teacher + state.round_idx)
        selected = torch.full(
            (state.num_clients, state.num_classes), -1, dtype=torch.long
        )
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
                choice = int(
                    torch.randint(
                        candidates.numel(), (1,), generator=generator
                    ).item()
                )
                teacher_id = int(candidates[choice])
                weights[student_id, teacher_id, class_id] = 1.0
                selected[student_id, class_id] = teacher_id
        return assignment_from_weights(
            state,
            weights,
            self.mode,
            metadata={"selected_teacher": selected},
        )
