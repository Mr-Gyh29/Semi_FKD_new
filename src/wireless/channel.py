"""Reproducible normalized block Rayleigh fading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _positive_vector(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} must be a nonempty vector.")
    if not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(f"{name} must contain positive finite values.")
    return array


@dataclass(frozen=True)
class StatisticalCSI:
    average_channel_gain: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "average_channel_gain",
            _positive_vector(self.average_channel_gain, "average_channel_gain"),
        )


@dataclass(frozen=True)
class InstantaneousCSI:
    average_channel_gain: np.ndarray
    channel_gain: np.ndarray

    def __post_init__(self) -> None:
        average = _positive_vector(
            self.average_channel_gain, "average_channel_gain"
        )
        realized = _positive_vector(self.channel_gain, "channel_gain")
        if average.shape != realized.shape:
            raise ValueError("Average and instantaneous channel vectors must match.")
        object.__setattr__(self, "average_channel_gain", average)
        object.__setattr__(self, "channel_gain", realized)


class NormalizedRayleighChannel:
    """Sample |h_k^t|^2 ~ Exponential(mean=bar_g_k) independently by round."""

    def __init__(
        self,
        num_clients: int,
        average_gain_range: tuple[float, float] | list[float],
        seed_channel: int,
    ) -> None:
        if num_clients <= 0:
            raise ValueError("num_clients must be positive.")
        if seed_channel < 0:
            raise ValueError("seed_channel cannot be negative.")
        low, high = (float(value) for value in average_gain_range)
        if low <= 0 or high < low:
            raise ValueError("average_gain_range must be a positive [min, max] pair.")
        self.num_clients = int(num_clients)
        self.seed_channel = int(seed_channel)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed_channel, 0])
        )
        self.average_channel_gain = rng.uniform(low, high, size=num_clients)

    def statistical_csi(self) -> StatisticalCSI:
        return StatisticalCSI(self.average_channel_gain.copy())

    def sample_round(self, round_idx: int) -> InstantaneousCSI:
        if round_idx < 0:
            raise ValueError("round_idx cannot be negative.")
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed_channel, 1, int(round_idx)])
        )
        gain = rng.exponential(scale=self.average_channel_gain)
        gain = np.maximum(gain, np.finfo(np.float64).tiny)
        return InstantaneousCSI(self.average_channel_gain.copy(), gain)
