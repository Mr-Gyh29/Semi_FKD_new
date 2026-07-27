"""Probability-MSE objectives used in Wang et al. Eq. (2)-(3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional


@dataclass(frozen=True)
class WangLossComponents:
    supervised: torch.Tensor
    kd: torch.Tensor
    total: torch.Tensor
    samples_with_teacher: int


def _validate_probabilities(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        raise ValueError("probabilities must have shape [D, M] with D > 0.")
    labels = torch.as_tensor(
        labels, dtype=torch.long, device=probabilities.device
    ).view(-1)
    if labels.numel() != probabilities.shape[0]:
        raise ValueError("labels must contain one value per sample.")
    num_classes = int(probabilities.shape[1])
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError("labels fall outside the probability dimension.")
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite.")
    return probabilities, labels, num_classes


def wang_supervised_loss(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    probabilities, labels, num_classes = _validate_probabilities(
        probabilities, labels
    )
    one_hot = functional.one_hot(labels, num_classes=num_classes).to(
        probabilities.dtype
    )
    return (probabilities - one_hot).square().sum(dim=1).mean()


def wang_fkd_loss(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    teacher_probabilities_by_class: torch.Tensor | None,
    has_teacher: torch.Tensor | None,
    distillation_weight: float,
) -> WangLossComponents:
    if distillation_weight < 0:
        raise ValueError("distillation_weight cannot be negative.")
    probabilities, labels, num_classes = _validate_probabilities(
        probabilities, labels
    )
    supervised = wang_supervised_loss(probabilities, labels)
    if (teacher_probabilities_by_class is None) != (has_teacher is None):
        raise ValueError("teacher probabilities and mask must be provided together.")

    if teacher_probabilities_by_class is None:
        kd = probabilities.sum() * 0.0
        samples_with_teacher = 0
    else:
        teachers = torch.as_tensor(
            teacher_probabilities_by_class,
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        available = torch.as_tensor(
            has_teacher, dtype=torch.bool, device=probabilities.device
        )
        if teachers.shape != (num_classes, num_classes):
            raise ValueError("teacher probabilities must have shape [M, M].")
        if available.shape != (num_classes,):
            raise ValueError("has_teacher must have shape [M].")
        sample_mask = available[labels]
        per_sample = torch.zeros(
            probabilities.shape[0],
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        if sample_mask.any():
            per_sample[sample_mask] = (
                probabilities[sample_mask] - teachers[labels[sample_mask]]
            ).square().sum(dim=1)
        kd = per_sample.mean()
        samples_with_teacher = int(sample_mask.sum())

    return WangLossComponents(
        supervised=supervised,
        kd=kd,
        total=supervised + float(distillation_weight) * kd,
        samples_with_teacher=samples_with_teacher,
    )
