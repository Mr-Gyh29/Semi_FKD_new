"""Server-computable convergence-guided utility from cached class-wise logits."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.teacher_selection.base import (
    TeacherAssignment,
    TeacherSelectionState,
)


@dataclass(frozen=True)
class ConvergenceValueResult:
    """Class-wise scores and their device-level aggregation."""

    class_score: torch.Tensor
    class_fraction: torch.Tensor
    xi_proxy: torch.Tensor


def compute_xi_proxy(
    state: TeacherSelectionState,
    assignment: TeacherAssignment,
    *,
    prediction_source: str = "cached_logits",
) -> ConvergenceValueResult:
    """Compute the practical surrogate induced by Eqs. xi and xi_tilde.

    The unknown NTK factor is omitted as a common positive scale. Class scores
    use the server-visible previous-round prediction/logits, while device-level
    aggregation retains the squared class sample fraction from Eq. xi.
    """

    assignment.validate(state)
    if state.class_counts is None:
        raise ValueError("class_counts are required to aggregate xi_proxy.")

    predictions = state.predictions(prediction_source)
    identity = torch.eye(state.num_classes, dtype=torch.float32)
    labels = identity.unsqueeze(0).expand(state.num_clients, -1, -1)

    teacher_delta = torch.zeros_like(state.cached_logits)
    valid_teacher = assignment.has_teacher
    teacher_delta[valid_teacher] = (
        assignment.teacher_logits[valid_teacher]
        - state.cached_logits[valid_teacher]
    )
    residual = (
        labels
        - predictions
        + state.distillation_weight * teacher_delta
    )
    class_score = residual.square().sum(dim=2)
    class_score = torch.where(
        state.class_present, class_score, torch.zeros_like(class_score)
    )

    counts = state.class_counts.to(torch.float32)
    totals = counts.sum(dim=1, keepdim=True)
    if bool((totals <= 0).any()):
        raise ValueError("Every client must have a positive local sample count.")
    class_fraction = counts / totals
    xi_proxy = (class_fraction.square() * class_score).sum(dim=1)
    if not torch.isfinite(xi_proxy).all() or bool((xi_proxy < 0).any()):
        raise ValueError("xi_proxy must be finite and nonnegative.")
    return ConvergenceValueResult(
        class_score=class_score,
        class_fraction=class_fraction,
        xi_proxy=xi_proxy,
    )


def utility_ins(xi_proxy: torch.Tensor, scheduled: torch.Tensor) -> float:
    xi = torch.as_tensor(xi_proxy, dtype=torch.float32)
    selected = torch.as_tensor(scheduled, dtype=torch.bool)
    if xi.ndim != 1 or selected.shape != xi.shape:
        raise ValueError("xi_proxy and scheduled must be matching vectors.")
    return float(xi[selected].sum())


def utility_sta(xi_proxy: torch.Tensor, success_probability: torch.Tensor) -> float:
    xi = torch.as_tensor(xi_proxy, dtype=torch.float32)
    probability = torch.as_tensor(success_probability, dtype=torch.float32)
    if xi.ndim != 1 or probability.shape != xi.shape:
        raise ValueError("xi_proxy and success_probability must be matching vectors.")
    if bool(((probability < 0) | (probability > 1)).any()):
        raise ValueError("success_probability must lie in [0, 1].")
    return float((xi * probability).sum())


def utility_realized(
    xi_proxy: torch.Tensor,
    scheduled: torch.Tensor,
    success: torch.Tensor,
) -> float:
    xi = torch.as_tensor(xi_proxy, dtype=torch.float32)
    selected = torch.as_tensor(scheduled, dtype=torch.bool)
    realized = torch.as_tensor(success, dtype=torch.bool)
    if xi.ndim != 1 or selected.shape != xi.shape or realized.shape != xi.shape:
        raise ValueError("Utility inputs must be matching vectors.")
    if bool((realized & ~selected).any()):
        raise ValueError("A successful client must have been scheduled.")
    return float(xi[realized].sum())
