"""Sample-correct local metrics and device-level aggregation."""

from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import nn

from src.distillation.losses import supervised_squared_loss
from src.federation.state import LocalEvaluationResult


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def evaluate_classification(
    model: nn.Module,
    data_loader: Iterable,
    num_classes: int,
    *,
    device: Optional[torch.device | str] = None,
) -> LocalEvaluationResult:
    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")
    if getattr(data_loader, "drop_last", False):
        raise ValueError("Evaluation loaders must use drop_last=False.")
    compute_device = torch.device(device) if device is not None else _model_device(model)
    total_samples = 0
    total_correct = 0
    supervised_sum = 0.0
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(compute_device)
                labels = torch.as_tensor(
                    labels, device=compute_device, dtype=torch.long
                ).view(-1)
                logits = model(inputs)
                if logits.shape != (inputs.shape[0], num_classes):
                    raise ValueError("Model output shape does not match num_classes.")
                batch_size = inputs.shape[0]
                loss = supervised_squared_loss(logits, labels)
                supervised_sum += float(loss) * batch_size
                total_correct += int((logits.argmax(dim=1) == labels).sum())
                total_samples += batch_size
    finally:
        model.train(was_training)
    if total_samples == 0:
        raise ValueError("Evaluation loader is empty.")
    return LocalEvaluationResult(
        num_samples=total_samples,
        num_correct=total_correct,
        accuracy=total_correct / total_samples,
        supervised_loss=supervised_sum / total_samples,
    )


def aggregate_local_evaluations(
    evaluations: Iterable[LocalEvaluationResult],
) -> dict[str, float]:
    results = list(evaluations)
    if not results:
        raise ValueError("At least one local evaluation is required.")
    total_samples = sum(result.num_samples for result in results)
    if total_samples <= 0:
        raise ValueError("Evaluation sample count must be positive.")
    return {
        "avg_local_accuracy": sum(result.accuracy for result in results)
        / len(results),
        "avg_local_supervised_loss": sum(
            result.supervised_loss for result in results
        )
        / len(results),
        "sample_weighted_accuracy": sum(
            result.num_correct for result in results
        )
        / total_samples,
        "sample_weighted_supervised_loss": sum(
            result.supervised_loss * result.num_samples for result in results
        )
        / total_samples,
    }
