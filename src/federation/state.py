"""Result structures produced by local training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from src.distillation.classwise_logits import ClasswiseLogitsResult


@dataclass(frozen=True)
class LocalEvaluationResult:
    num_samples: int
    num_correct: int
    accuracy: float
    supervised_loss: float


@dataclass(frozen=True)
class LocalUpdateResult:
    client_id: int
    phase: str
    round_idx: Optional[int]
    model_state_before: str
    model_state_after: str
    supervised_loss: float
    kd_loss: float
    total_loss: float
    mean_grad_norm_sq: float
    processed_samples: int
    samples_with_teacher: int
    local_epochs: int
    committed: bool
    classwise_logits: ClasswiseLogitsResult
    classwise_predictions: torch.Tensor
