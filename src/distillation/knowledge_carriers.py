"""Alternative architecture-compatible knowledge carriers for ceiling audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class RelationalPrototypeResult:
    """Feature prototypes represented in a class-indexed common coordinate system."""

    prototypes: torch.Tensor
    relations: torch.Tensor
    class_present: torch.Tensor
    class_counts: torch.Tensor


def calibrated_probabilities(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Map logits to probabilities after removing translation and scale ambiguity."""

    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if logits.ndim < 1:
        raise ValueError("logits must have at least one dimension.")
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scale = centered.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6)
    return F.softmax(centered / (scale * float(temperature)), dim=-1)


def calibrated_probability_kd_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_probabilities_by_class: torch.Tensor,
    has_teacher: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, int]:
    """KL(teacher || student) over samples whose labels have a teacher."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch_size, num_classes].")
    labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device).view(-1)
    batch_size, num_classes = logits.shape
    teachers = torch.as_tensor(
        teacher_probabilities_by_class, dtype=logits.dtype, device=logits.device
    )
    available = torch.as_tensor(
        has_teacher, dtype=torch.bool, device=logits.device
    )
    if labels.numel() != batch_size:
        raise ValueError("labels must contain one class index per sample.")
    if teachers.shape != (num_classes, num_classes):
        raise ValueError("teacher probabilities must have shape [M, M].")
    if available.shape != (num_classes,):
        raise ValueError("has_teacher must have shape [M].")
    sample_mask = available[labels]
    per_sample = torch.zeros(batch_size, dtype=logits.dtype, device=logits.device)
    if sample_mask.any():
        targets = teachers[labels[sample_mask]].clamp_min(1.0e-8)
        student_log_probs = calibrated_probabilities(
            logits[sample_mask], temperature
        ).clamp_min(1.0e-8).log()
        per_sample[sample_mask] = F.kl_div(
            student_log_probs, targets, reduction="none"
        ).sum(dim=1)
    return per_sample.mean(), int(sample_mask.sum())


def compute_relational_prototypes(
    model: nn.Module,
    data_loader: Iterable,
    num_classes: int,
    *,
    device: Optional[torch.device | str] = None,
) -> RelationalPrototypeResult:
    """Compute class feature means and their architecture-invariant cosine relations."""

    if not hasattr(model, "forward_features"):
        raise TypeError("Model must implement forward_features for C2.")
    compute_device = torch.device(device) if device is not None else next(
        model.parameters()
    ).device
    sums = None
    counts = torch.zeros(num_classes, dtype=torch.long, device=compute_device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(compute_device)
                labels = torch.as_tensor(
                    labels, dtype=torch.long, device=compute_device
                ).view(-1)
                features = model.forward_features(inputs)
                if features.ndim != 2 or features.shape[0] != labels.numel():
                    raise ValueError("forward_features must return [batch_size, D].")
                if sums is None:
                    sums = torch.zeros(
                        (num_classes, features.shape[1]),
                        dtype=torch.float64,
                        device=compute_device,
                    )
                sums.index_add_(0, labels, features.to(torch.float64))
                counts.index_add_(0, labels, torch.ones_like(labels))
    finally:
        model.train(was_training)
    if sums is None:
        raise ValueError("Prototype data loader is empty.")
    present = counts > 0
    prototypes = torch.zeros_like(sums, dtype=torch.float32)
    prototypes[present] = (
        sums[present] / counts[present].unsqueeze(1)
    ).to(torch.float32)
    normalized = F.normalize(prototypes, dim=1)
    relations = normalized @ normalized.T
    relation_mask = present[:, None] & present[None, :]
    relations = torch.where(relation_mask, relations, torch.zeros_like(relations))
    return RelationalPrototypeResult(
        prototypes=prototypes.cpu(),
        relations=relations.cpu(),
        class_present=present.cpu(),
        class_counts=counts.cpu(),
    )


def relational_prototype_kd_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    student_reference_prototypes: torch.Tensor,
    teacher_relations_by_class: torch.Tensor,
    teacher_relation_validity: torch.Tensor,
    has_teacher: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Match sample-to-local-prototype relations to a teacher's class geometry."""

    if features.ndim != 2:
        raise ValueError("features must have shape [batch_size, feature_dim].")
    labels = torch.as_tensor(labels, dtype=torch.long, device=features.device).view(-1)
    references = torch.as_tensor(
        student_reference_prototypes, dtype=features.dtype, device=features.device
    )
    teachers = torch.as_tensor(
        teacher_relations_by_class, dtype=features.dtype, device=features.device
    )
    validity = torch.as_tensor(
        teacher_relation_validity, dtype=torch.bool, device=features.device
    )
    available = torch.as_tensor(
        has_teacher, dtype=torch.bool, device=features.device
    )
    num_classes = references.shape[0]
    if references.ndim != 2 or references.shape[1] != features.shape[1]:
        raise ValueError("Student reference prototypes must have shape [M, D_student].")
    if teachers.shape != (num_classes, num_classes):
        raise ValueError("Teacher relations must have shape [M, M].")
    if validity.shape != (num_classes, num_classes):
        raise ValueError("Teacher relation validity must have shape [M, M].")
    if available.shape != (num_classes,):
        raise ValueError("has_teacher must have shape [M].")
    sample_mask = available[labels]
    per_sample = torch.zeros(features.shape[0], dtype=features.dtype, device=features.device)
    if sample_mask.any():
        student_relations = F.normalize(features[sample_mask], dim=1) @ F.normalize(
            references, dim=1
        ).T
        targets = teachers[labels[sample_mask]]
        masks = validity[labels[sample_mask]]
        squared = (student_relations - targets).square() * masks
        denominators = masks.sum(dim=1).clamp_min(1)
        per_sample[sample_mask] = squared.sum(dim=1) / denominators
    return per_sample.mean(), int(sample_mask.sum())
