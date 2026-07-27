"""Monotone line-searched SCA for statistical-CSI bandwidth allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from src.resource_allocation.base import ResourceProblem
from src.wireless.success_probability import (
    statistical_success_probability,
    statistical_success_probability_derivative,
)


class SCAError(RuntimeError):
    """Raised when every configured convex-subproblem solver fails."""


@dataclass(frozen=True)
class SCAResult:
    bandwidth_ratio: np.ndarray
    objective: float
    status: str
    converged: bool
    iterations: int
    solver_used: str | None
    trace: list[dict[str, Any]]


def _objective(beta, average_gain, problem: ResourceProblem) -> float:
    probability = statistical_success_probability(beta, average_gain, problem)
    return float(np.dot(problem.utility, probability))


def _solve_linearized_subproblem(
    gradient: np.ndarray,
    beta_floor: float,
    preferred_solver: str,
) -> tuple[np.ndarray, str, str]:
    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover - environment issue
        raise SCAError("CVXPY is required for Proposed S-CSI.") from exc

    variable = cp.Variable(len(gradient))
    problem = cp.Problem(
        cp.Maximize(gradient @ variable),
        [variable >= beta_floor, cp.sum(variable) <= 1.0],
    )
    installed = set(cp.installed_solvers())
    solvers = []
    for solver in (preferred_solver, "SCS"):
        if solver in installed and solver not in solvers:
            solvers.append(solver)
    if not solvers:
        raise SCAError(
            f"Neither requested solver {preferred_solver!r} nor fallback SCS is installed."
        )
    failures = []
    for solver in solvers:
        try:
            problem.solve(solver=solver, warm_start=False, verbose=False)
        except Exception as exc:  # pragma: no cover - backend-specific failure
            failures.append(f"{solver}: {exc}")
            continue
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and variable.value is not None:
            candidate = np.asarray(variable.value, dtype=np.float64).reshape(-1)
            if np.isfinite(candidate).all():
                candidate = np.maximum(candidate, beta_floor)
                if candidate.sum() > 1.0:
                    candidate /= candidate.sum()
                return candidate, solver, str(problem.status)
        failures.append(f"{solver}: status={problem.status}")
    raise SCAError("All SCA convex subproblem solvers failed: " + "; ".join(failures))


def solve_statistical_sca(
    problem: ResourceProblem,
    average_channel_gain,
    config: Mapping[str, Any],
) -> SCAResult:
    average = np.asarray(average_channel_gain, dtype=np.float64)
    if average.shape != (problem.num_clients,) or np.any(average <= 0):
        raise ValueError("average_channel_gain must be a positive length-K vector.")
    max_iterations = int(config["max_iterations"])
    tolerance = float(config["tolerance"])
    beta_floor = float(config["beta_floor"])
    initialization = str(config["initialization"])
    preferred_solver = str(config["solver"])
    if max_iterations <= 0 or tolerance <= 0 or beta_floor < 0:
        raise ValueError("Invalid SCA iteration, tolerance, or beta-floor setting.")
    if initialization != "equal":
        raise ValueError("M7 supports SCA initialization=equal only.")

    compute = (
        problem.local_epochs
        * problem.num_samples
        * problem.cycles_per_sample
        / problem.cpu_frequency_hz
    )
    active = (
        problem.candidate_mask
        & (problem.utility > 0)
        & (compute + problem.downlink_latency_s < problem.latency_threshold_s)
    )
    active_ids = np.flatnonzero(active)
    bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
    if not len(active_ids):
        return SCAResult(bandwidth, 0.0, "empty", True, 0, None, [])
    if beta_floor * len(active_ids) > 1.0 + 1.0e-12:
        raise ValueError("SCA beta_floor is infeasible for the active client count.")
    bandwidth[active_ids] = 1.0 / len(active_ids)
    current_objective = _objective(bandwidth, average, problem)
    trace: list[dict[str, Any]] = []
    converged = False
    status = "max_iterations"
    solver_used = None

    for iteration in range(max_iterations):
        linearization_point = bandwidth.copy()
        probability = statistical_success_probability(bandwidth, average, problem)
        probability_gradient = statistical_success_probability_derivative(
            bandwidth, average, problem
        )
        objective_gradient = problem.utility * probability_gradient
        active_gradient = objective_gradient[active_ids]
        if np.max(np.abs(active_gradient)) <= 1.0e-15:
            status = "stationary"
            converged = True
            break
        candidate_active, solver_used, solver_status = _solve_linearized_subproblem(
            active_gradient, beta_floor, preferred_solver
        )
        candidate = np.zeros(problem.num_clients, dtype=np.float64)
        candidate[active_ids] = candidate_active
        direction = candidate - bandwidth

        step_size = 1.0
        accepted = False
        trial = bandwidth
        trial_objective = current_objective
        for _ in range(40):
            trial = bandwidth + step_size * direction
            trial_objective = _objective(trial, average, problem)
            if trial_objective + 1.0e-12 >= current_objective:
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            status = "line_search_failed"
            break

        step_norm = float(np.linalg.norm(trial - bandwidth))
        relative_change = abs(trial_objective - current_objective) / max(
            abs(current_objective), 1.0e-12
        )
        bandwidth = trial
        previous_objective = current_objective
        current_objective = trial_objective
        trace.append(
            {
                "iteration": iteration,
                "linearization_point": linearization_point.tolist(),
                "candidate_point": candidate.tolist(),
                "objective_before": previous_objective,
                "objective_after": current_objective,
                "step_size": step_size,
                "step_norm": step_norm,
                "relative_objective_change": relative_change,
                "allocated_bandwidth": float(bandwidth.sum()),
                "bandwidth_feasible": bool(
                    np.all(bandwidth >= -1.0e-12)
                    and bandwidth.sum() <= 1.0 + 1.0e-10
                ),
                "solver": solver_used,
                "solver_status": solver_status,
                "min_probability": float(probability[active_ids].min()),
                "max_probability": float(probability[active_ids].max()),
            }
        )
        if step_norm <= tolerance or relative_change <= tolerance:
            status = "converged"
            converged = True
            break

    return SCAResult(
        bandwidth_ratio=bandwidth,
        objective=float(current_objective),
        status=status,
        converged=converged,
        iterations=len(trace),
        solver_used=solver_used,
        trace=trace,
    )
