"""Squared supervised and raw-logits KD losses from manuscript Eq. KD_loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as functional


@dataclass(frozen=True)
class LossComponents:
    supervised: torch.Tensor
    kd: torch.Tensor
    total: torch.Tensor
    samples_with_teacher: int


def _validate_logits_and_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("logits must have shape [batch_size, num_classes].")
    labels = torch.as_tensor(labels, device=logits.device, dtype=torch.long).view(-1)
    batch_size, num_classes = logits.shape
    if labels.numel() != batch_size:
        raise ValueError("labels must contain one class index per logit row.")
    if batch_size == 0:
        raise ValueError("Loss computation requires a nonempty batch.")
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError("labels fall outside the configured class range.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain non-finite values.")
    return logits, labels, num_classes


def supervised_squared_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return (1/D) sum_i ||one_hot(y_i) - logits_i||_2^2."""

    logits, labels, num_classes = _validate_logits_and_labels(logits, labels)
    targets = functional.one_hot(labels, num_classes=num_classes).to(logits.dtype)
    return (logits - targets).square().sum(dim=1).mean()


def raw_logits_kd_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits_by_class: torch.Tensor,
    has_teacher: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Return KD squared norm averaged over all samples, masking unavailable classes."""

    logits, labels, num_classes = _validate_logits_and_labels(logits, labels)
    teachers = torch.as_tensor(
        teacher_logits_by_class, device=logits.device, dtype=logits.dtype
    )
    available = torch.as_tensor(
        has_teacher, device=logits.device, dtype=torch.bool
    )
    if teachers.shape != (num_classes, num_classes):
        raise ValueError("teacher_logits_by_class must have shape [M, M].")
    if available.shape != (num_classes,):
        raise ValueError("has_teacher must have shape [M].")
    if not torch.isfinite(teachers[available]).all():
        raise ValueError("Valid teacher logits must be finite.")

    sample_mask = available[labels]
    per_sample = torch.zeros(logits.shape[0], dtype=logits.dtype, device=logits.device)
    if sample_mask.any():
        per_sample[sample_mask] = (
            logits[sample_mask] - teachers[labels[sample_mask]]
        ).square().sum(dim=1)
    kd = per_sample.sum() / logits.shape[0]
    return kd, int(sample_mask.sum())


def pfkd_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits_by_class: torch.Tensor | None,
    has_teacher: torch.Tensor | None,
    distillation_weight: float,
) -> LossComponents:
    if distillation_weight < 0:
        raise ValueError("distillation_weight cannot be negative.")
    supervised = supervised_squared_loss(logits, labels)
    if (teacher_logits_by_class is None) != (has_teacher is None):
        raise ValueError(
            "teacher_logits_by_class and has_teacher must be provided together."
        )
    if teacher_logits_by_class is None:
        kd = logits.sum() * 0.0
        samples_with_teacher = 0
    else:
        kd, samples_with_teacher = raw_logits_kd_loss(
            logits,
            labels,
            teacher_logits_by_class,
            has_teacher,
        )
    total = supervised + float(distillation_weight) * kd
    return LossComponents(
        supervised=supervised,
        kd=kd,
        total=total,
        samples_with_teacher=samples_with_teacher,
    )
