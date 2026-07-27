"""Shared state, result, and validation contracts for teacher selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from src.distillation.logits_cache import LogitsCache, LogitsCacheSnapshot


@dataclass(frozen=True)
class TeacherSelectionState:
    cached_logits: torch.Tensor
    class_present: torch.Tensor
    round_idx: int
    distillation_weight: float
    classwise_predictions: Optional[torch.Tensor] = None
    class_counts: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        logits = torch.as_tensor(self.cached_logits, dtype=torch.float32)
        present = torch.as_tensor(self.class_present, dtype=torch.bool)
        if logits.ndim != 3 or logits.shape[1] != logits.shape[2]:
            raise ValueError("cached_logits must have shape [K, M, M].")
        if present.shape != logits.shape[:2]:
            raise ValueError("class_present must have shape [K, M].")
        if not torch.isfinite(logits[present]).all():
            raise ValueError("Valid cached logits must be finite.")
        if torch.count_nonzero(logits[~present]):
            raise ValueError("Invalid cached logits rows must be zero placeholders.")
        if self.round_idx < 0:
            raise ValueError("Teacher selection starts at communication round t=0.")
        if self.distillation_weight < 0:
            raise ValueError("distillation_weight cannot be negative.")
        if self.classwise_predictions is not None:
            predictions = torch.as_tensor(
                self.classwise_predictions, dtype=torch.float32
            )
            if predictions.shape != logits.shape:
                raise ValueError("classwise_predictions must have shape [K, M, M].")
            if not torch.isfinite(predictions[present]).all():
                raise ValueError("Valid classwise predictions must be finite.")
        if self.class_counts is not None:
            counts = torch.as_tensor(self.class_counts)
            if counts.shape != present.shape:
                raise ValueError("class_counts must have shape [K, M].")
            if bool((counts < 0).any()):
                raise ValueError("class_counts cannot be negative.")
            if not torch.equal(counts > 0, present):
                raise ValueError("class_counts support must match class_present.")

        object.__setattr__(self, "cached_logits", logits.clone())
        object.__setattr__(self, "class_present", present.clone())
        if self.classwise_predictions is not None:
            object.__setattr__(
                self,
                "classwise_predictions",
                torch.as_tensor(self.classwise_predictions, dtype=torch.float32).clone(),
            )
        if self.class_counts is not None:
            object.__setattr__(
                self,
                "class_counts",
                torch.as_tensor(self.class_counts, dtype=torch.float32).clone(),
            )

    @property
    def num_clients(self) -> int:
        return int(self.cached_logits.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.cached_logits.shape[1])

    @classmethod
    def from_cache(
        cls,
        cache: LogitsCache | LogitsCacheSnapshot,
        *,
        round_idx: int,
        distillation_weight: float,
        classwise_predictions: Optional[torch.Tensor] = None,
        class_counts: Optional[torch.Tensor] = None,
    ) -> "TeacherSelectionState":
        return cls(
            cached_logits=cache.logits,
            class_present=cache.class_present,
            round_idx=round_idx,
            distillation_weight=distillation_weight,
            classwise_predictions=classwise_predictions,
            class_counts=class_counts,
        )

    def predictions(self, source: str) -> torch.Tensor:
        if source == "cached_logits":
            return self.cached_logits
        if source == "classwise_predictions":
            if self.classwise_predictions is None:
                raise ValueError(
                    "classwise_predictions are required by the configured prediction source."
                )
            return self.classwise_predictions
        raise ValueError(f"Unknown prediction source: {source!r}")


@dataclass(frozen=True)
class TeacherAssignment:
    teacher_logits: torch.Tensor
    teacher_weights: torch.Tensor
    has_teacher: torch.Tensor
    mode: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, state: TeacherSelectionState) -> None:
        k_count = state.num_clients
        class_count = state.num_classes
        if self.teacher_logits.shape != (k_count, class_count, class_count):
            raise ValueError("teacher_logits must have shape [K, M, M].")
        if self.teacher_weights.shape != (k_count, k_count, class_count):
            raise ValueError("teacher_weights must have shape [K, K, M].")
        if self.has_teacher.shape != (k_count, class_count):
            raise ValueError("has_teacher must have shape [K, M].")
        if bool((self.teacher_weights < 0).any()):
            raise ValueError("teacher_weights cannot be negative.")
        if not torch.isfinite(self.teacher_weights).all():
            raise ValueError("teacher_weights must be finite.")

        sums = self.teacher_weights.sum(dim=1)
        expected_sums = self.has_teacher.to(torch.float32)
        torch.testing.assert_allclose(sums, expected_sums, atol=1e-6, rtol=0)
        if bool((self.has_teacher & ~state.class_present).any()):
            raise ValueError("Teachers may only be constructed for local student classes.")
        if torch.count_nonzero(self.teacher_weights[~state.class_present.unsqueeze(1).expand_as(self.teacher_weights)]):
            raise ValueError("Missing student classes must have zero teacher weights.")

        invalid_teachers = (~state.class_present).unsqueeze(0).expand_as(
            self.teacher_weights
        )
        if torch.count_nonzero(self.teacher_weights[invalid_teachers]):
            raise ValueError("Teacher weights reference unavailable class logits.")
        diagonal = torch.arange(k_count)
        if torch.count_nonzero(self.teacher_weights[diagonal, diagonal, :]):
            raise ValueError("Self-teaching is not allowed.")

        reconstructed = torch.einsum(
            "kjm,jmn->kmn", self.teacher_weights, state.cached_logits
        )
        torch.testing.assert_allclose(
            self.teacher_logits, reconstructed, atol=1e-6, rtol=0
        )
        if torch.count_nonzero(self.teacher_logits[~self.has_teacher]):
            raise ValueError("No-teacher positions must contain zero placeholder logits.")


def assignment_from_weights(
    state: TeacherSelectionState,
    teacher_weights: torch.Tensor,
    mode: str,
    metadata: Optional[dict[str, Any]] = None,
) -> TeacherAssignment:
    weights = torch.as_tensor(teacher_weights, dtype=torch.float32)
    has_teacher = weights.sum(dim=1) > 0
    teacher_logits = torch.einsum(
        "kjm,jmn->kmn", weights, state.cached_logits
    )
    assignment = TeacherAssignment(
        teacher_logits=teacher_logits,
        teacher_weights=weights,
        has_teacher=has_teacher,
        mode=mode,
        metadata={} if metadata is None else metadata,
    )
    assignment.validate(state)
    return assignment


class TeacherSelectionStrategy(ABC):
    mode: str

    @abstractmethod
    def select(self, state: TeacherSelectionState) -> TeacherAssignment:
        raise NotImplementedError
