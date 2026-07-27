"""Analytic statistical-CSI deadline-success probability."""

from __future__ import annotations

import numpy as np

from src.resource_allocation.base import ResourceProblem


def statistical_success_probability(
    bandwidth_ratio,
    average_channel_gain,
    problem: ResourceProblem,
) -> np.ndarray:
    beta = np.asarray(bandwidth_ratio, dtype=np.float64)
    average = np.asarray(average_channel_gain, dtype=np.float64)
    if beta.shape != (problem.num_clients,) or average.shape != (
        problem.num_clients,
    ):
        raise ValueError("Bandwidth and average gain must have shape [K].")
    if np.any(beta < 0) or np.any(average <= 0):
        raise ValueError("Bandwidth must be nonnegative and average gain positive.")
    compute_latency = (
        problem.local_epochs
        * problem.num_samples
        * problem.cycles_per_sample
        / problem.cpu_frequency_hz
    )
    remaining = (
        problem.latency_threshold_s
        - compute_latency
        - problem.downlink_latency_s
    )
    probability = np.zeros(problem.num_clients, dtype=np.float64)
    valid = problem.candidate_mask & (beta > 0) & (remaining > 0)
    exponent_argument = np.full(problem.num_clients, np.inf)
    exponent_argument[valid] = problem.logit_payload_bits[valid] / (
        beta[valid] * problem.total_bandwidth_hz * remaining[valid]
    )
    numerically_safe = valid & (exponent_argument < 1000.0)
    required_gain = np.full(problem.num_clients, np.inf)
    required_gain[numerically_safe] = (
        problem.normalized_noise_variance
        / problem.normalized_transmit_power[numerically_safe]
        * np.expm1(np.log(2.0) * exponent_argument[numerically_safe])
    )
    probability[numerically_safe] = np.exp(
        -required_gain[numerically_safe] / average[numerically_safe]
    )
    return np.clip(probability, 0.0, 1.0)


def statistical_success_probability_derivative(
    bandwidth_ratio,
    average_channel_gain,
    problem: ResourceProblem,
) -> np.ndarray:
    """Analytic derivative of deadline-success probability with respect to beta."""

    beta = np.asarray(bandwidth_ratio, dtype=np.float64)
    average = np.asarray(average_channel_gain, dtype=np.float64)
    if beta.shape != (problem.num_clients,) or average.shape != (
        problem.num_clients,
    ):
        raise ValueError("Bandwidth and average gain must have shape [K].")
    if np.any(beta < 0) or np.any(average <= 0):
        raise ValueError("Bandwidth must be nonnegative and average gain positive.")
    compute_latency = (
        problem.local_epochs
        * problem.num_samples
        * problem.cycles_per_sample
        / problem.cpu_frequency_hz
    )
    remaining = problem.latency_threshold_s - compute_latency - problem.downlink_latency_s
    derivative = np.zeros(problem.num_clients, dtype=np.float64)
    valid = problem.candidate_mask & (beta > 0) & (remaining > 0)
    if not np.any(valid):
        return derivative

    coefficient = np.zeros(problem.num_clients, dtype=np.float64)
    coefficient[valid] = (
        np.log(2.0)
        * problem.logit_payload_bits[valid]
        / (problem.total_bandwidth_hz * remaining[valid])
    )
    attenuation = np.zeros(problem.num_clients, dtype=np.float64)
    attenuation[valid] = problem.normalized_noise_variance / (
        problem.normalized_transmit_power[valid] * average[valid]
    )
    x = np.full(problem.num_clients, np.inf, dtype=np.float64)
    x[valid] = coefficient[valid] / beta[valid]
    safe = valid & (x < 700.0)
    if not np.any(safe):
        return derivative
    log_probability = -attenuation[safe] * np.expm1(x[safe])
    log_derivative = (
        log_probability
        + np.log(attenuation[safe])
        + x[safe]
        + np.log(coefficient[safe])
        - 2.0 * np.log(beta[safe])
    )
    derivative[safe] = np.exp(np.clip(log_derivative, -745.0, 700.0))
    derivative[~np.isfinite(derivative)] = 0.0
    return derivative
