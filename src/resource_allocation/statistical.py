"""Proposed statistical-CSI resource allocation strategy."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.wireless.channel import StatisticalCSI
from src.wireless.success_probability import statistical_success_probability

from .base import AllocationDecision, ResourceAllocationStrategy, ResourceProblem
from .sca import solve_statistical_sca


class ProposedStatisticalCSI(ResourceAllocationStrategy):
    method = "proposed_statistical"
    csi_mode = "statistical"

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)

    def allocate(
        self, problem: ResourceProblem, csi: StatisticalCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, StatisticalCSI):
            raise TypeError("Proposed S-CSI requires StatisticalCSI only.")
        result = solve_statistical_sca(
            problem, csi.average_channel_gain, self.config
        )
        bandwidth = np.asarray(result.bandwidth_ratio, dtype=np.float64)
        probability = statistical_success_probability(
            bandwidth, csi.average_channel_gain, problem
        )
        decision = AllocationDecision(
            method=self.method,
            csi_mode=self.csi_mode,
            round_idx=round_idx,
            bandwidth_ratio=bandwidth,
            scheduled=bandwidth > 0,
            metadata={
                "solver": "sca_cvxpy_backtracking",
                "solver_status": result.status,
                "solver_used": result.solver_used,
                "converged": result.converged,
                "iterations": result.iterations,
                "objective": result.objective,
                "success_probability": probability,
                "iteration_trace": result.trace,
                "unused_bandwidth": 1.0 - float(bandwidth.sum()),
            },
        )
        decision.validate(problem)
        return decision
