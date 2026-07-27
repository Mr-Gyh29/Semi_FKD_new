"""Deterministic heterogeneous device computation profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ComputationProfile:
    cpu_frequency_hz: np.ndarray
    cycles_per_sample: np.ndarray
    compute_factor: np.ndarray


def generate_computation_profile(
    architectures: Sequence[str],
    computation_config: Mapping,
    seed_channel: int,
) -> ComputationProfile:
    if not architectures:
        raise ValueError("At least one client architecture is required.")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed_channel), 2]))
    frequency_low, frequency_high = computation_config["cpu_frequency_hz_range"]
    factor_low, factor_high = computation_config["compute_factor_range"]
    cpu_frequency = rng.uniform(
        float(frequency_low), float(frequency_high), size=len(architectures)
    )
    factors = rng.uniform(float(factor_low), float(factor_high), size=len(architectures))
    base_cycles = computation_config["cycles_per_sample_by_arch"]
    try:
        cycles = np.asarray(
            [float(base_cycles[name]) for name in architectures], dtype=np.float64
        )
    except KeyError as exc:
        raise ValueError(f"Missing cycles-per-sample value for {exc.args[0]!r}.") from exc
    return ComputationProfile(
        cpu_frequency_hz=cpu_frequency,
        cycles_per_sample=cycles * factors,
        compute_factor=factors,
    )
