"""Predicted logits selection from Wang et al. Algorithm 1."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PLSSelection:
    selected_mask: torch.Tensor
    objective_history: dict[int, tuple[float, ...]]


def _validate_inputs(
    classwise_probabilities: torch.Tensor,
    class_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = torch.as_tensor(classwise_probabilities, dtype=torch.float32)
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    if probabilities.ndim != 3 or probabilities.shape[1] != probabilities.shape[2]:
        raise ValueError("classwise_probabilities must have shape [K, M, M].")
    if counts.shape != probabilities.shape[:2]:
        raise ValueError("class_counts must have shape [K, M].")
    if bool((counts < 0).any()):
        raise ValueError("class_counts cannot be negative.")
    present = counts > 0
    if not torch.isfinite(probabilities[present]).all():
        raise ValueError("Present class-wise probabilities must be finite.")
    return probabilities, counts


def _teacher_for_student(
    probabilities: torch.Tensor,
    subset: torch.Tensor,
    student_id: int,
    class_id: int,
) -> torch.Tensor | None:
    peers = subset.clone()
    peers[student_id] = False
    if not peers.any():
        return None
    return probabilities[peers, class_id].mean(dim=0)


def _class_objective(
    probabilities: torch.Tensor,
    counts: torch.Tensor,
    subset: torch.Tensor,
    class_id: int,
    distillation_weight: float,
    *,
    teacher_mode: str = "leave_one_out",
) -> float:
    if teacher_mode not in {"leave_one_out", "common"}:
        raise ValueError("teacher_mode must be leave_one_out or common.")
    student_ids = torch.nonzero(
        counts[:, class_id] > 0, as_tuple=False
    ).flatten()
    if student_ids.numel() == 0:
        return 0.0

    num_classes = probabilities.shape[1]
    target = torch.zeros(num_classes, dtype=probabilities.dtype)
    target[class_id] = 1.0
    local = probabilities[student_ids, class_id]
    residual = target.unsqueeze(0) - local

    selected_count = subset.sum().to(probabilities.dtype)
    if teacher_mode == "leave_one_out":
        selected = subset[student_ids].to(probabilities.dtype)
        denominators = selected_count - selected
        has_teacher = denominators > 0
        if has_teacher.any():
            selected_sum = probabilities[subset, class_id].sum(dim=0)
            numerators = selected_sum.unsqueeze(0) - selected.unsqueeze(1) * local
            teachers = (
                numerators[has_teacher] / denominators[has_teacher].unsqueeze(1)
            )
            residual[has_teacher] = residual[has_teacher] + float(
                distillation_weight
            ) * (teachers - local[has_teacher])
    elif selected_count > 0:
        selected_sum = probabilities[subset, class_id].sum(dim=0)
        teacher = selected_sum / selected_count
        residual = residual + float(
            distillation_weight
        ) * (teacher.unsqueeze(0) - local)

    total_counts = counts.sum(dim=1)
    class_fractions = (
        counts[student_ids, class_id] / total_counts[student_ids]
    ).square()
    return float((class_fractions * residual.square().sum(dim=1)).sum())


def select_pls_subsets(
    classwise_probabilities: torch.Tensor,
    class_counts: torch.Tensor,
    *,
    distillation_weight: float = 1.0,
    improvement_tolerance: float = 1.0e-12,
    teacher_mode: str = "leave_one_out",
    minimum_selected_per_class: int = 0,
) -> PLSSelection:
    if distillation_weight < 0:
        raise ValueError("distillation_weight cannot be negative.")
    if improvement_tolerance < 0:
        raise ValueError("improvement_tolerance cannot be negative.")
    if minimum_selected_per_class < 0:
        raise ValueError("minimum_selected_per_class cannot be negative.")
    probabilities, counts = _validate_inputs(
        classwise_probabilities, class_counts
    )
    num_clients, num_classes = counts.shape
    selected = torch.zeros((num_clients, num_classes), dtype=torch.bool)
    histories = {}

    for class_id in range(num_classes):
        subset = counts[:, class_id] > 0
        if not subset.any():
            histories[class_id] = tuple()
            continue
        current = _class_objective(
            probabilities,
            counts,
            subset,
            class_id,
            distillation_weight,
            teacher_mode=teacher_mode,
        )
        history = [current]
        while int(subset.sum()) > minimum_selected_per_class:
            candidates = []
            for client_id in torch.nonzero(
                subset, as_tuple=False
            ).flatten().tolist():
                candidate = subset.clone()
                candidate[client_id] = False
                score = _class_objective(
                    probabilities,
                    counts,
                    candidate,
                    class_id,
                    distillation_weight,
                    teacher_mode=teacher_mode,
                )
                candidates.append((score, client_id, candidate))
            best_score = max(item[0] for item in candidates)
            tied = [
                item
                for item in candidates
                if abs(item[0] - best_score) <= improvement_tolerance
            ]
            best_score, _, best_subset = min(tied, key=lambda item: item[1])
            if best_score <= current + improvement_tolerance:
                break
            subset = best_subset
            current = best_score
            history.append(current)
        selected[:, class_id] = subset
        histories[class_id] = tuple(history)
    return PLSSelection(selected_mask=selected, objective_history=histories)


def build_pls_teachers(
    classwise_probabilities: torch.Tensor,
    class_counts: torch.Tensor,
    selection: PLSSelection,
    *,
    teacher_mode: str = "leave_one_out",
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities, counts = _validate_inputs(
        classwise_probabilities, class_counts
    )
    if selection.selected_mask.shape != counts.shape:
        raise ValueError("selected_mask must have shape [K, M].")
    if teacher_mode not in {"leave_one_out", "common"}:
        raise ValueError("teacher_mode must be leave_one_out or common.")
    num_clients, num_classes = counts.shape
    teachers = torch.zeros(
        (num_clients, num_classes, num_classes), dtype=probabilities.dtype
    )
    has_teacher = torch.zeros((num_clients, num_classes), dtype=torch.bool)

    for class_id in range(num_classes):
        subset = selection.selected_mask[:, class_id]
        common_teacher = (
            probabilities[subset, class_id].mean(dim=0) if subset.any() else None
        )
        for student_id in torch.nonzero(
            counts[:, class_id] > 0, as_tuple=False
        ).flatten().tolist():
            teacher = (
                _teacher_for_student(probabilities, subset, student_id, class_id)
                if teacher_mode == "leave_one_out"
                else common_teacher
            )
            if teacher is not None:
                teachers[student_id, class_id] = teacher
                has_teacher[student_id, class_id] = True
    return teachers, has_teacher
