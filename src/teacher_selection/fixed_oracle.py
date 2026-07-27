"""Frozen teacher IDs selected by a post-warm-up oracle replay."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .base import (
    TeacherAssignment,
    TeacherSelectionState,
    TeacherSelectionStrategy,
    assignment_from_weights,
)


class FixedOracleTeacher(TeacherSelectionStrategy):
    mode = "fixed_oracle"

    def __init__(self, assignment_path: str, oracle_lambda: float) -> None:
        if oracle_lambda <= 0:
            raise ValueError("oracle_lambda must be positive.")
        path = Path(assignment_path)
        if not path.exists():
            raise ValueError(f"Oracle assignment file does not exist: {path}")
        payload = json.loads(path.read_text())
        records = [
            record
            for record in payload.get("records", [])
            if abs(float(record["lambda"]) - float(oracle_lambda)) <= 1.0e-12
        ]
        if not records:
            raise ValueError(f"No oracle records found for lambda={oracle_lambda}.")
        self.assignment_path = str(path.resolve())
        self.oracle_lambda = float(oracle_lambda)
        self.assignments = {}
        for record in records:
            client_id = int(record["student_id"])
            if client_id in self.assignments:
                raise ValueError(f"Duplicate oracle assignment for client {client_id}.")
            self.assignments[client_id] = {
                int(class_id): int(teacher_id)
                for class_id, teacher_id in record["committed_assignment"].items()
            }

    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        expected = set(range(state.num_clients))
        if set(self.assignments) != expected:
            missing = sorted(expected - set(self.assignments))
            extra = sorted(set(self.assignments) - expected)
            raise ValueError(
                f"Oracle assignment client coverage mismatch: missing={missing}, "
                f"extra={extra}."
            )
        weights = torch.zeros(
            (state.num_clients, state.num_clients, state.num_classes),
            dtype=torch.float32,
        )
        selected = torch.full(
            (state.num_clients, state.num_classes), -1, dtype=torch.long
        )
        for student_id, assignment in self.assignments.items():
            for class_id, teacher_id in assignment.items():
                if not 0 <= class_id < state.num_classes:
                    raise ValueError(f"Oracle class {class_id} is out of range.")
                if not 0 <= teacher_id < state.num_clients:
                    raise ValueError(f"Oracle teacher {teacher_id} is out of range.")
                if teacher_id == student_id:
                    raise ValueError("Oracle assignment contains self-teaching.")
                if not bool(state.class_present[student_id, class_id]):
                    raise ValueError("Oracle assignment targets a missing student class.")
                if not bool(state.class_present[teacher_id, class_id]):
                    raise ValueError("Oracle assignment references an unavailable teacher class.")
                weights[student_id, teacher_id, class_id] = 1.0
                selected[student_id, class_id] = teacher_id
        return assignment_from_weights(
            state,
            weights,
            self.mode,
            metadata={
                "selected_teacher": selected,
                "oracle_assignment_path": self.assignment_path,
                "oracle_lambda": self.oracle_lambda,
            },
        )
