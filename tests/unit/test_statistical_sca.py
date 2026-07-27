import numpy as np
import pytest

from src.resource_allocation.base import ResourceProblem
from src.resource_allocation.sca import SCAError, solve_statistical_sca
from src.resource_allocation.statistical import ProposedStatisticalCSI
from src.wireless.channel import InstantaneousCSI, StatisticalCSI
from src.wireless.success_probability import (
    statistical_success_probability,
    statistical_success_probability_derivative,
)


def _problem(num_clients=3):
    return ResourceProblem(
        num_samples=np.ones(num_clients),
        cycles_per_sample=np.ones(num_clients),
        cpu_frequency_hz=np.full(num_clients, 1.0e9),
        logit_payload_bits=np.linspace(5.0, 10.0, num_clients),
        utility=np.linspace(1.0, 3.0, num_clients),
        candidate_mask=np.ones(num_clients, dtype=bool),
        local_epochs=1,
        total_bandwidth_hz=10.0,
        latency_threshold_s=2.0,
        normalized_transmit_power=1.0,
        normalized_noise_variance=1.0,
    )


def _config(solver="CLARABEL"):
    return {
        "max_iterations": 30,
        "tolerance": 1.0e-7,
        "beta_floor": 1.0e-8,
        "initialization": "equal",
        "solver": solver,
    }


def test_success_probability_derivative_matches_finite_difference():
    problem = _problem()
    average = np.asarray([0.5, 1.0, 2.0])
    beta = np.asarray([0.2, 0.3, 0.5])
    analytic = statistical_success_probability_derivative(beta, average, problem)
    epsilon = 1.0e-6
    numeric = np.zeros(3)
    for client_id in range(3):
        positive = beta.copy()
        negative = beta.copy()
        positive[client_id] += epsilon
        negative[client_id] -= epsilon
        numeric[client_id] = (
            statistical_success_probability(positive, average, problem)[client_id]
            - statistical_success_probability(negative, average, problem)[client_id]
        ) / (2 * epsilon)
    np.testing.assert_allclose(analytic, numeric, rtol=1.0e-5, atol=1.0e-7)


def test_statistical_probability_matches_monte_carlo_rayleigh_power():
    problem = _problem(num_clients=1)
    beta = np.asarray([0.4])
    average = np.asarray([0.8])
    analytic = statistical_success_probability(beta, average, problem)[0]
    rng = np.random.default_rng(2026)
    gains = rng.exponential(scale=average[0], size=300000)
    spectral_efficiency = np.log2(
        1.0
        + problem.normalized_transmit_power[0]
        * gains
        / problem.normalized_noise_variance
    )
    transmit = problem.logit_payload_bits[0] / (
        beta[0] * problem.total_bandwidth_hz * spectral_efficiency
    )
    compute = (
        problem.local_epochs
        * problem.num_samples[0]
        * problem.cycles_per_sample[0]
        / problem.cpu_frequency_hz[0]
    )
    empirical = np.mean(compute + transmit <= problem.latency_threshold_s)
    assert abs(empirical - analytic) < 0.003


def test_sca_is_feasible_and_true_objective_is_monotone():
    problem = _problem()
    average = np.asarray([0.5, 1.0, 2.0])
    equal = np.full(3, 1.0 / 3.0)
    initial_objective = np.dot(
        problem.utility,
        statistical_success_probability(equal, average, problem),
    )
    result = solve_statistical_sca(problem, average, _config())
    assert np.all(result.bandwidth_ratio >= 0)
    assert result.bandwidth_ratio.sum() <= 1.0 + 1.0e-8
    assert result.objective + 1.0e-10 >= initial_objective
    objectives = [entry["objective_after"] for entry in result.trace]
    assert all(
        right + 1.0e-12 >= left
        for left, right in zip(objectives, objectives[1:])
    )
    assert all(entry["bandwidth_feasible"] for entry in result.trace)
    assert all(len(entry["linearization_point"]) == 3 for entry in result.trace)
    assert all(len(entry["candidate_point"]) == 3 for entry in result.trace)
    assert result.status in {"converged", "stationary", "max_iterations"}


def test_proposed_statistical_strategy_cannot_read_instantaneous_csi():
    strategy = ProposedStatisticalCSI(_config())
    with pytest.raises(TypeError, match="StatisticalCSI only"):
        strategy.allocate(
            _problem(),
            InstantaneousCSI(np.ones(3), np.ones(3)),
            0,
        )


def test_sca_solver_failure_is_explicit(monkeypatch):
    import cvxpy

    monkeypatch.setattr(cvxpy, "installed_solvers", lambda: [])
    with pytest.raises(SCAError, match="Neither requested solver"):
        solve_statistical_sca(
            _problem(), np.ones(3), _config(solver="NOT_INSTALLED")
        )
