"""Compute local class-wise average raw logits without public data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
from torch import nn


@dataclass(frozen=True)
class SparseLogitsUpload:
    """Rows transmitted by one client under the sparse communication contract."""

    client_id: int
    round_idx: int
    class_ids: torch.Tensor
    logits: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.class_ids.numel())


@dataclass(frozen=True)
class ClasswiseLogitsResult:
    """Dense client-side representation with an authoritative validity mask."""

    logits: torch.Tensor
    class_present: torch.Tensor
    class_counts: torch.Tensor

    @property
    def num_classes(self) -> int:
        return int(self.logits.shape[0])

    def to_sparse_upload(self, client_id: int, round_idx: int) -> SparseLogitsUpload:
        class_ids = torch.nonzero(self.class_present, as_tuple=False).flatten()
        return SparseLogitsUpload(
            client_id=int(client_id),
            round_idx=int(round_idx),
            class_ids=class_ids.clone(),
            logits=self.logits[class_ids].clone(),
        )


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def compute_classwise_logits(
    model: nn.Module,
    data_loader: Iterable,
    num_classes: int,
    *,
    device: Optional[torch.device | str] = None,
) -> ClasswiseLogitsResult:
    """Average raw model outputs by ground-truth class over a local train loader."""

    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")
    compute_device = torch.device(device) if device is not None else _model_device(model)
    sums = torch.zeros(
        (num_classes, num_classes), dtype=torch.float64, device=compute_device
    )
    counts = torch.zeros(num_classes, dtype=torch.long, device=compute_device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in data_loader:
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    raise ValueError("Each data-loader batch must contain inputs and labels.")
                inputs, labels = batch[0], batch[1]
                inputs = inputs.to(compute_device)
                labels = torch.as_tensor(labels, device=compute_device, dtype=torch.long).view(-1)
                if labels.numel() != inputs.shape[0]:
                    raise ValueError("Batch inputs and labels have inconsistent sizes.")
                if labels.numel() and (
                    int(labels.min()) < 0 or int(labels.max()) >= num_classes
                ):
                    raise ValueError("Batch labels fall outside the configured class range.")

                outputs = model(inputs)
                if not isinstance(outputs, torch.Tensor):
                    raise TypeError("Models must return one raw-logits tensor.")
                if outputs.ndim != 2 or outputs.shape != (inputs.shape[0], num_classes):
                    raise ValueError(
                        "Model output must have shape [batch_size, num_classes], "
                        f"received {tuple(outputs.shape)}."
                    )
                if not torch.isfinite(outputs).all():
                    raise ValueError("Model output contains non-finite logits.")

                sums.index_add_(0, labels, outputs.to(torch.float64))
                counts.index_add_(
                    0,
                    labels,
                    torch.ones_like(labels, dtype=torch.long),
                )
    finally:
        model.train(was_training)

    class_present = counts > 0
    means = torch.zeros_like(sums, dtype=torch.float32)
    if class_present.any():
        means[class_present] = (
            sums[class_present] / counts[class_present].unsqueeze(1)
        ).to(torch.float32)
    return ClasswiseLogitsResult(
        logits=means.cpu(),
        class_present=class_present.cpu(),
        class_counts=counts.cpu(),
    )
