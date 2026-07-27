"""Gradient contribution and threshold used by Wang et al. MSFKD."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MSFKDDecision:
    use_kd: bool
    contribution: float
    threshold: float


def _paired_gradients(
    supervised_gradient: torch.Tensor,
    kd_increment_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    supervised = torch.as_tensor(supervised_gradient, dtype=torch.float64).view(-1)
    increment = torch.as_tensor(kd_increment_gradient, dtype=torch.float64).view(-1)
    if supervised.shape != increment.shape or supervised.numel() == 0:
        raise ValueError("Both gradients must be nonempty vectors with equal shape.")
    if not torch.isfinite(supervised).all() or not torch.isfinite(increment).all():
        raise ValueError("Gradients must be finite.")
    return supervised, increment


def msfkd_gradient_contribution(
    supervised_gradient: torch.Tensor,
    kd_increment_gradient: torch.Tensor,
) -> float:
    supervised, increment = _paired_gradients(
        supervised_gradient, kd_increment_gradient
    )
    value = increment.square().sum() + 2.0 * torch.dot(supervised, increment)
    return float(value)


def msfkd_threshold(
    supervised_gradient: torch.Tensor,
    kd_increment_gradient: torch.Tensor,
    *,
    learning_rate: float,
    smoothness: float,
    strong_convexity: float,
    distillation_weight: float,
    sigma_supervised: float,
    sigma_kd: float,
) -> float:
    supervised, increment = _paired_gradients(
        supervised_gradient, kd_increment_gradient
    )
    if learning_rate <= 0 or smoothness <= 0 or strong_convexity <= 0:
        raise ValueError("learning_rate, smoothness, and strong_convexity must be positive.")
    if distillation_weight <= 0:
        raise ValueError("distillation_weight must be positive.")
    if sigma_supervised < 0 or sigma_kd < 0:
        raise ValueError("Gradient standard deviations cannot be negative.")

    tau_supervised = float(supervised.square().sum())
    tau_kd = float(increment.square().sum())
    eta_l = float(learning_rate) * float(smoothness)
    denominator = float(distillation_weight) * (eta_l - 1.0)
    if abs(denominator) <= 1.0e-15:
        raise ValueError("MSFKD threshold is singular when learning_rate * L = 1.")
    numerator = (
        (float(strong_convexity) - float(smoothness))
        * float(learning_rate)
        * tau_supervised
        - (
            (float(distillation_weight) - 1.0) * eta_l
            + float(distillation_weight)
        )
        * tau_kd
        - 2.0
        * float(distillation_weight)
        * eta_l
        * float(sigma_supervised)
        * float(sigma_kd)
    )
    return numerator / denominator


def msfkd_decision(
    supervised_gradient: torch.Tensor,
    kd_increment_gradient: torch.Tensor,
    **threshold_kwargs,
) -> MSFKDDecision:
    contribution = msfkd_gradient_contribution(
        supervised_gradient, kd_increment_gradient
    )
    threshold = msfkd_threshold(
        supervised_gradient,
        kd_increment_gradient,
        **threshold_kwargs,
    )
    return MSFKDDecision(
        use_kd=contribution >= threshold,
        contribution=contribution,
        threshold=threshold,
    )
