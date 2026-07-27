"""Normalized uplink rate, compute latency, and realized deadline outcome."""

from __future__ import annotations

import numpy as np

from src.resource_allocation.base import (
    AllocationDecision,
    ResourceOutcome,
    ResourceProblem,
)

from .success_probability import statistical_success_probability


def compute_latency_s(problem: ResourceProblem) -> np.ndarray:
    return (
        problem.local_epochs
        * problem.num_samples
        * problem.cycles_per_sample
        / problem.cpu_frequency_hz
    )


def uplink_rate_bps(
    bandwidth_ratio,
    channel_gain,
    total_bandwidth_hz: float,
    normalized_transmit_power,
    normalized_noise_variance: float,
) -> np.ndarray:
    beta = np.asarray(bandwidth_ratio, dtype=np.float64)
    gain = np.asarray(channel_gain, dtype=np.float64)
    power = np.asarray(normalized_transmit_power, dtype=np.float64)
    if power.ndim == 0:
        power = np.full(beta.shape, float(power))
    if beta.shape != gain.shape or beta.shape != power.shape:
        raise ValueError("Bandwidth, gain, and power vectors must have matching shapes.")
    if total_bandwidth_hz <= 0 or normalized_noise_variance <= 0:
        raise ValueError("Bandwidth and noise variance must be positive.")
    if np.any(beta < 0) or np.any(gain < 0) or np.any(power <= 0):
        raise ValueError("Bandwidth/gain cannot be negative and power must be positive.")
    spectral_efficiency = np.log2(
        1.0 + power * gain / normalized_noise_variance
    )
    return beta * total_bandwidth_hz * spectral_efficiency


def minimum_bandwidth_ratio(
    problem: ResourceProblem,
    channel_gain,
) -> np.ndarray:
    gain = np.asarray(channel_gain, dtype=np.float64)
    if gain.shape != (problem.num_clients,):
        raise ValueError("channel_gain must have shape [K].")
    compute = compute_latency_s(problem) + problem.downlink_latency_s
    remaining = problem.latency_threshold_s - compute
    spectral_efficiency = np.log2(
        1.0
        + problem.normalized_transmit_power
        * np.maximum(gain, 0.0)
        / problem.normalized_noise_variance
    )
    minimum = np.full(problem.num_clients, np.inf, dtype=np.float64)
    feasible = (
        problem.candidate_mask
        & (remaining > 0)
        & (spectral_efficiency > 0)
    )
    minimum[feasible] = problem.logit_payload_bits[feasible] / (
        problem.total_bandwidth_hz
        * remaining[feasible]
        * spectral_efficiency[feasible]
    )
    return minimum


def realize_resource_outcome(
    problem: ResourceProblem,
    decision: AllocationDecision,
    channel_gain,
    *,
    average_channel_gain=None,
) -> ResourceOutcome:
    decision.validate(problem)
    gain = np.asarray(channel_gain, dtype=np.float64)
    if gain.shape != (problem.num_clients,) or np.any(gain < 0):
        raise ValueError("channel_gain must be a nonnegative length-K vector.")
    rate = uplink_rate_bps(
        decision.bandwidth_ratio,
        gain,
        problem.total_bandwidth_hz,
        problem.normalized_transmit_power,
        problem.normalized_noise_variance,
    )
    transmit = np.full(problem.num_clients, np.inf, dtype=np.float64)
    positive_rate = rate > 0
    transmit[positive_rate] = (
        problem.logit_payload_bits[positive_rate] / rate[positive_rate]
    )
    compute = compute_latency_s(problem)
    total = compute + transmit + problem.downlink_latency_s
    success = decision.scheduled & (
        total <= problem.latency_threshold_s + 1.0e-12
    )
    probability = None
    if average_channel_gain is not None:
        probability = statistical_success_probability(
            decision.bandwidth_ratio,
            average_channel_gain,
            problem,
        )
    outcome = ResourceOutcome(
        decision=decision,
        channel_gain=gain.copy(),
        uplink_rate_bps=rate,
        compute_s=compute,
        transmit_s=transmit,
        total_s=total,
        success=success,
        success_probability=probability,
    )
    outcome.validate(problem)
    return outcome
