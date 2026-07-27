"""Persistent heterogeneous client model and one-round local training."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional

import torch
from torch import nn

from src.distillation.classwise_logits import compute_classwise_logits
from src.distillation.losses import pfkd_loss
from src.federation.state import LocalUpdateResult
from src.metrics.classification import evaluate_classification


def model_state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()[:16]


def build_sgd_optimizer(
    model: nn.Module,
    training_config: Mapping[str, Any],
) -> torch.optim.SGD:
    if training_config["optimizer"] != "sgd":
        raise ValueError("Only SGD is supported by the M4 training contract.")
    if training_config["scheduler"] != "constant":
        raise ValueError("Only a constant learning rate is supported in M4.")
    if float(training_config["weight_decay"]) != 0:
        raise ValueError("weight_decay must be zero for manuscript consistency.")
    return torch.optim.SGD(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        momentum=float(training_config["momentum"]),
        weight_decay=0.0,
    )


class LocalClient:
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader,
        logits_loader,
        test_loader,
        num_classes: int,
        training_config: Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        if client_id < 0:
            raise ValueError("client_id cannot be negative.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        if getattr(train_loader, "drop_last", False):
            raise ValueError("Training loaders must use drop_last=False.")
        if getattr(logits_loader, "drop_last", False):
            raise ValueError("Logits loaders must use drop_last=False.")
        if getattr(test_loader, "drop_last", False):
            raise ValueError("Test loaders must use drop_last=False.")
        self.client_id = int(client_id)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.logits_loader = logits_loader
        self.test_loader = test_loader
        self.num_classes = int(num_classes)
        self.training_config = dict(training_config)
        self.optimizer = build_sgd_optimizer(self.model, self.training_config)

    def _train(
        self,
        *,
        phase: str,
        round_idx: Optional[int],
        local_epochs: int,
        teacher_logits_by_class: Optional[torch.Tensor],
        has_teacher: Optional[torch.Tensor],
        distillation_weight: float,
    ) -> LocalUpdateResult:
        if local_epochs <= 0:
            raise ValueError("local_epochs must be positive.")
        configured_steps = self.training_config.get("local_steps")
        local_steps = None if configured_steps is None else int(configured_steps)
        if local_steps is not None and local_steps <= 0:
            raise ValueError("local_steps must be positive when configured.")
        before = model_state_digest(self.model)
        self.model.train()
        supervised_sum = 0.0
        kd_sum = 0.0
        total_sum = 0.0
        grad_norm_sum = 0.0
        processed_samples = 0
        samples_with_teacher = 0
        optimizer_steps = 0

        teachers = None
        teacher_mask = None
        if teacher_logits_by_class is not None and has_teacher is not None:
            teachers = torch.as_tensor(
                teacher_logits_by_class,
                dtype=torch.float32,
                device=self.device,
            ).detach()
            teacher_mask = torch.as_tensor(
                has_teacher, dtype=torch.bool, device=self.device
            ).detach()

        for _ in range(local_epochs):
            for inputs, labels in self.train_loader:
                inputs = inputs.to(self.device)
                labels = torch.as_tensor(
                    labels, device=self.device, dtype=torch.long
                ).view(-1)
                self.optimizer.zero_grad()
                logits = self.model(inputs)
                components = pfkd_loss(
                    logits,
                    labels,
                    teachers,
                    teacher_mask,
                    distillation_weight,
                )
                components.total.backward()
                grad_norm_sq = sum(
                    float(parameter.grad.detach().square().sum())
                    for parameter in self.model.parameters()
                    if parameter.grad is not None
                )
                self.optimizer.step()

                batch_size = inputs.shape[0]
                supervised_sum += float(components.supervised.detach()) * batch_size
                kd_sum += float(components.kd.detach()) * batch_size
                total_sum += float(components.total.detach()) * batch_size
                grad_norm_sum += grad_norm_sq
                processed_samples += batch_size
                samples_with_teacher += components.samples_with_teacher
                optimizer_steps += 1
                if local_steps is not None and optimizer_steps >= local_steps:
                    break
            if local_steps is not None and optimizer_steps >= local_steps:
                break
        if processed_samples == 0 or optimizer_steps == 0:
            raise ValueError("Training loader is empty.")
        if local_steps is not None and optimizer_steps != local_steps:
            raise ValueError(
                f"Client {self.client_id} has fewer than {local_steps} training batches."
            )

        after = model_state_digest(self.model)
        classwise = compute_classwise_logits(
            self.model,
            self.logits_loader,
            self.num_classes,
            device=self.device,
        )
        return LocalUpdateResult(
            client_id=self.client_id,
            phase=phase,
            round_idx=round_idx,
            model_state_before=before,
            model_state_after=after,
            supervised_loss=supervised_sum / processed_samples,
            kd_loss=kd_sum / processed_samples,
            total_loss=total_sum / processed_samples,
            mean_grad_norm_sq=grad_norm_sum / optimizer_steps,
            processed_samples=processed_samples,
            samples_with_teacher=samples_with_teacher,
            local_epochs=local_epochs,
            committed=True,
            classwise_logits=classwise,
            classwise_predictions=classwise.logits.clone(),
        )

    def train_warmup_step(self, warmup_step: int) -> LocalUpdateResult:
        if warmup_step < 0:
            raise ValueError("warmup_step cannot be negative.")
        return self._train(
            phase="warmup",
            round_idx=None,
            local_epochs=int(self.training_config["local_epochs"]),
            teacher_logits_by_class=None,
            has_teacher=None,
            distillation_weight=0.0,
        )

    def train_one_round(
        self,
        round_idx: int,
        teacher_logits_by_class: Optional[torch.Tensor],
        has_teacher: Optional[torch.Tensor],
        distillation_weight: float,
    ) -> LocalUpdateResult:
        if round_idx < 0:
            raise ValueError("round_idx must be nonnegative for PFKD training.")
        return self._train(
            phase="pfkd",
            round_idx=round_idx,
            local_epochs=int(self.training_config["local_epochs"]),
            teacher_logits_by_class=teacher_logits_by_class,
            has_teacher=has_teacher,
            distillation_weight=distillation_weight,
        )

    def evaluate(self):
        return evaluate_classification(
            self.model,
            self.test_loader,
            self.num_classes,
            device=self.device,
        )
