"""Common resource problem, decision, and realized-outcome structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


def _vector(value, name: str, size: Optional[int] = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} must be a nonempty vector.")
    if size is not None and len(array) != size:
        raise ValueError(f"{name} must have length {size}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values.")
    return array


@dataclass(frozen=True)
class ResourceProblem:
    num_samples: np.ndarray
    cycles_per_sample: np.ndarray
    cpu_frequency_hz: np.ndarray
    logit_payload_bits: np.ndarray
    utility: np.ndarray
    candidate_mask: np.ndarray
    local_epochs: int
    total_bandwidth_hz: float
    latency_threshold_s: float
    normalized_transmit_power: float | np.ndarray
    normalized_noise_variance: float
    downlink_latency_s: float = 0.0

    def __post_init__(self) -> None:
        num_samples = _vector(self.num_samples, "num_samples")
        size = len(num_samples)
        cycles = _vector(self.cycles_per_sample, "cycles_per_sample", size)
        frequency = _vector(self.cpu_frequency_hz, "cpu_frequency_hz", size)
        payload = _vector(self.logit_payload_bits, "logit_payload_bits", size)
        utility = _vector(self.utility, "utility", size)
        candidates = np.asarray(self.candidate_mask, dtype=bool)
        if candidates.shape != (size,):
            raise ValueError(f"candidate_mask must have length {size}.")
        power = np.asarray(self.normalized_transmit_power, dtype=np.float64)
        if power.ndim == 0:
            power = np.full(size, float(power))
        if power.shape != (size,) or not np.isfinite(power).all():
            raise ValueError("normalized_transmit_power must be scalar or length K.")
        if np.any(num_samples <= 0) or np.any(cycles <= 0):
            raise ValueError("Sample counts and cycles per sample must be positive.")
        if np.any(frequency <= 0) or np.any(payload <= 0) or np.any(power <= 0):
            raise ValueError("Frequency, payload, and transmit power must be positive.")
        if np.any(utility < 0):
            raise ValueError("utility cannot be negative.")
        if self.local_epochs <= 0:
            raise ValueError("local_epochs must be positive.")
        if self.total_bandwidth_hz <= 0 or self.latency_threshold_s <= 0:
            raise ValueError("Bandwidth and latency threshold must be positive.")
        if self.normalized_noise_variance <= 0 or self.downlink_latency_s < 0:
            raise ValueError("Noise must be positive and downlink latency nonnegative.")
        object.__setattr__(self, "num_samples", num_samples)
        object.__setattr__(self, "cycles_per_sample", cycles)
        object.__setattr__(self, "cpu_frequency_hz", frequency)
        object.__setattr__(self, "logit_payload_bits", payload)
        object.__setattr__(self, "utility", utility)
        object.__setattr__(self, "candidate_mask", candidates)
        object.__setattr__(self, "normalized_transmit_power", power)

    @property
    def num_clients(self) -> int:
        return len(self.num_samples)


@dataclass(frozen=True)
class AllocationDecision:
    method: str
    csi_mode: str
    round_idx: int
    bandwidth_ratio: np.ndarray
    scheduled: np.ndarray
    min_bandwidth_ratio: Optional[np.ndarray] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, problem: ResourceProblem) -> None:
        bandwidth = np.asarray(self.bandwidth_ratio, dtype=np.float64)
        scheduled = np.asarray(self.scheduled, dtype=bool)
        if bandwidth.shape != (problem.num_clients,) or scheduled.shape != (
            problem.num_clients,
        ):
            raise ValueError("Decision arrays must have shape [K].")
        if not np.isfinite(bandwidth).all() or np.any(bandwidth < 0):
            raise ValueError("bandwidth_ratio must be finite and nonnegative.")
        if bandwidth.sum() > 1.0 + 1.0e-10:
            raise ValueError("Total bandwidth ratio exceeds one.")
        if not np.array_equal(scheduled, bandwidth > 0):
            raise ValueError("scheduled must equal bandwidth_ratio > 0.")
        if np.any(scheduled & ~problem.candidate_mask):
            raise ValueError("Non-candidate clients cannot be scheduled.")
        if self.round_idx < 0:
            raise ValueError("round_idx cannot be negative.")
        if self.csi_mode not in {"instantaneous", "statistical"}:
            raise ValueError("Unknown csi_mode.")
        if self.min_bandwidth_ratio is not None:
            minimum = np.asarray(self.min_bandwidth_ratio, dtype=np.float64)
            if minimum.shape != (problem.num_clients,):
                raise ValueError("min_bandwidth_ratio must have shape [K].")


@dataclass(frozen=True)
class ResourceOutcome:
    decision: AllocationDecision
    channel_gain: np.ndarray
    uplink_rate_bps: np.ndarray
    compute_s: np.ndarray
    transmit_s: np.ndarray
    total_s: np.ndarray
    success: np.ndarray
    success_probability: Optional[np.ndarray] = None

    def validate(self, problem: ResourceProblem) -> None:
        self.decision.validate(problem)
        for name in (
            "channel_gain",
            "uplink_rate_bps",
            "compute_s",
            "transmit_s",
            "total_s",
            "success",
        ):
            value = np.asarray(getattr(self, name))
            if value.shape != (problem.num_clients,):
                raise ValueError(f"{name} must have shape [K].")
        success = np.asarray(self.success, dtype=bool)
        if np.any(success & ~self.decision.scheduled):
            raise ValueError("Unscheduled clients cannot succeed.")
        if self.success_probability is not None:
            probability = np.asarray(self.success_probability, dtype=np.float64)
            if probability.shape != (problem.num_clients,):
                raise ValueError("success_probability must have shape [K].")
            if np.any((probability < 0) | (probability > 1)):
                raise ValueError("success_probability must lie in [0, 1].")


class ResourceAllocationStrategy(ABC):
    method: str
    csi_mode: str

    @abstractmethod
    def allocate(self, problem: ResourceProblem, csi, round_idx: int) -> AllocationDecision:
        raise NotImplementedError
