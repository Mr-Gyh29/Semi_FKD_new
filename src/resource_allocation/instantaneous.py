"""Final BnB I-CSI scheduler plus a retained legacy greedy test fixture."""

from __future__ import annotations

import numpy as np

from src.wireless.channel import InstantaneousCSI
from src.wireless.latency import minimum_bandwidth_ratio

from .base import AllocationDecision, ResourceAllocationStrategy, ResourceProblem
from .branch_and_bound import solve_knapsack_bnb


class ProposedInstantaneousCSI(ResourceAllocationStrategy):
    """Final I-CSI strategy using exact or explicitly gap-limited BnB."""

    method = "proposed_instantaneous"
    csi_mode = "instantaneous"

    def __init__(
        self,
        relative_gap: float = 0.0,
        max_nodes: int = 100000,
        timeout_s: float = 300.0,
    ) -> None:
        self.relative_gap = float(relative_gap)
        self.max_nodes = int(max_nodes)
        self.timeout_s = float(timeout_s)

    def allocate(
        self, problem: ResourceProblem, csi: InstantaneousCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, InstantaneousCSI):
            raise TypeError("Proposed I-CSI BnB requires InstantaneousCSI.")
        minimum = minimum_bandwidth_ratio(problem, csi.channel_gain)
        feasible_ids = np.flatnonzero(
            problem.candidate_mask
            & np.isfinite(minimum)
            & (minimum > 0)
            & (minimum <= 1.0)
            & (problem.utility > 0)
        )
        bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
        if len(feasible_ids):
            result = solve_knapsack_bnb(
                minimum[feasible_ids],
                problem.utility[feasible_ids],
                client_ids=feasible_ids,
                relative_gap=self.relative_gap,
                max_nodes=self.max_nodes,
                timeout_s=self.timeout_s,
            )
            selected_ids = feasible_ids[result.selected]
            bandwidth[selected_ids] = minimum[selected_ids]
        else:
            result = solve_knapsack_bnb(
                np.asarray([], dtype=np.float64),
                np.asarray([], dtype=np.float64),
                relative_gap=self.relative_gap,
                max_nodes=self.max_nodes,
                timeout_s=self.timeout_s,
            )
        decision = AllocationDecision(
            method=self.method,
            csi_mode=self.csi_mode,
            round_idx=round_idx,
            bandwidth_ratio=bandwidth,
            scheduled=bandwidth > 0,
            min_bandwidth_ratio=minimum,
            metadata={
                "solver": "branch_and_bound",
                "is_final_proposed_solver": True,
                "solver_status": result.status,
                "is_optimal": result.is_optimal,
                "objective": result.objective,
                "upper_bound": result.upper_bound,
                "relative_gap": result.relative_gap,
                "nodes_explored": result.nodes_explored,
                "nodes_pruned": result.nodes_pruned,
                "elapsed_s": result.elapsed_s,
                "unused_bandwidth": 1.0 - float(bandwidth.sum()),
            },
        )
        decision.validate(problem)
        return decision


class ProposedInstantaneousGreedyPlaceholder(ResourceAllocationStrategy):
    """Utility-density greedy approximation; not the final Proposed BnB method."""

    method = "proposed_instantaneous"
    csi_mode = "instantaneous"

    def allocate(
        self, problem: ResourceProblem, csi: InstantaneousCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, InstantaneousCSI):
            raise TypeError("Proposed I-CSI placeholder requires InstantaneousCSI.")
        minimum = minimum_bandwidth_ratio(problem, csi.channel_gain)
        feasible = (
            problem.candidate_mask
            & np.isfinite(minimum)
            & (minimum > 0)
            & (minimum <= 1.0)
            & (problem.utility > 0)
        )
        density = np.full(problem.num_clients, -np.inf)
        density[feasible] = problem.utility[feasible] / minimum[feasible]
        client_ids = np.arange(problem.num_clients)
        order = np.lexsort((client_ids, -problem.utility, -density))
        bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
        used = 0.0
        for client_id in order:
            if not feasible[client_id]:
                continue
            required = minimum[client_id]
            if used + required <= 1.0 + 1.0e-12:
                bandwidth[client_id] = required
                used += required
        decision = AllocationDecision(
            method=self.method,
            csi_mode=self.csi_mode,
            round_idx=round_idx,
            bandwidth_ratio=bandwidth,
            scheduled=bandwidth > 0,
            min_bandwidth_ratio=minimum,
            metadata={
                "solver": "utility_density_greedy_placeholder",
                "is_final_proposed_solver": False,
                "unused_bandwidth": 1.0 - used,
            },
        )
        decision.validate(problem)
        return decision
