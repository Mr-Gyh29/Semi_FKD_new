"""Equal, random, and channel-greedy wireless resource baselines."""

from __future__ import annotations

import numpy as np

from src.wireless.channel import InstantaneousCSI, StatisticalCSI
from src.wireless.latency import minimum_bandwidth_ratio
from src.wireless.success_probability import statistical_success_probability

from .base import AllocationDecision, ResourceAllocationStrategy, ResourceProblem


def _decision(
    problem: ResourceProblem,
    method: str,
    csi_mode: str,
    round_idx: int,
    bandwidth,
    *,
    minimum=None,
    metadata=None,
) -> AllocationDecision:
    bandwidth = np.asarray(bandwidth, dtype=np.float64)
    decision = AllocationDecision(
        method=method,
        csi_mode=csi_mode,
        round_idx=round_idx,
        bandwidth_ratio=bandwidth,
        scheduled=bandwidth > 0,
        min_bandwidth_ratio=minimum,
        metadata={} if metadata is None else metadata,
    )
    decision.validate(problem)
    return decision


def _equal_bandwidth(problem: ResourceProblem) -> np.ndarray:
    bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
    count = int(problem.candidate_mask.sum())
    if count:
        bandwidth[problem.candidate_mask] = 1.0 / count
    return bandwidth


def _random_bandwidth(
    problem: ResourceProblem,
    concentration: float,
    seed_bandwidth: int,
    round_idx: int,
) -> np.ndarray:
    if concentration <= 0:
        raise ValueError("Dirichlet concentration must be positive.")
    bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
    count = int(problem.candidate_mask.sum())
    if count:
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed_bandwidth), int(round_idx)])
        )
        bandwidth[problem.candidate_mask] = rng.dirichlet(
            np.full(count, concentration, dtype=np.float64)
        )
    return bandwidth


class InstantaneousEqualBandwidth(ResourceAllocationStrategy):
    method = "instantaneous_equal_bandwidth"
    csi_mode = "instantaneous"

    def allocate(
        self, problem: ResourceProblem, csi: InstantaneousCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, InstantaneousCSI):
            raise TypeError("Instantaneous Equal requires InstantaneousCSI.")
        return _decision(
            problem,
            self.method,
            self.csi_mode,
            round_idx,
            _equal_bandwidth(problem),
        )


class StatisticalEqualBandwidth(ResourceAllocationStrategy):
    method = "statistical_equal_bandwidth"
    csi_mode = "statistical"

    def allocate(
        self, problem: ResourceProblem, csi: StatisticalCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, StatisticalCSI):
            raise TypeError("Statistical Equal requires StatisticalCSI only.")
        bandwidth = _equal_bandwidth(problem)
        probability = statistical_success_probability(
            bandwidth, csi.average_channel_gain, problem
        )
        return _decision(
            problem,
            self.method,
            self.csi_mode,
            round_idx,
            bandwidth,
            metadata={"success_probability": probability},
        )


class InstantaneousRandomBandwidth(ResourceAllocationStrategy):
    method = "instantaneous_random_bandwidth"
    csi_mode = "instantaneous"

    def __init__(self, concentration: float, seed_bandwidth: int) -> None:
        self.concentration = float(concentration)
        self.seed_bandwidth = int(seed_bandwidth)

    def allocate(
        self, problem: ResourceProblem, csi: InstantaneousCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, InstantaneousCSI):
            raise TypeError("Instantaneous Random requires InstantaneousCSI.")
        return _decision(
            problem,
            self.method,
            self.csi_mode,
            round_idx,
            _random_bandwidth(
                problem, self.concentration, self.seed_bandwidth, round_idx
            ),
            metadata={"dirichlet_concentration": self.concentration},
        )


class StatisticalRandomBandwidth(ResourceAllocationStrategy):
    method = "statistical_random_bandwidth"
    csi_mode = "statistical"

    def __init__(self, concentration: float, seed_bandwidth: int) -> None:
        self.concentration = float(concentration)
        self.seed_bandwidth = int(seed_bandwidth)

    def allocate(
        self, problem: ResourceProblem, csi: StatisticalCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, StatisticalCSI):
            raise TypeError("Statistical Random requires StatisticalCSI only.")
        bandwidth = _random_bandwidth(
            problem, self.concentration, self.seed_bandwidth, round_idx
        )
        probability = statistical_success_probability(
            bandwidth, csi.average_channel_gain, problem
        )
        return _decision(
            problem,
            self.method,
            self.csi_mode,
            round_idx,
            bandwidth,
            metadata={
                "dirichlet_concentration": self.concentration,
                "success_probability": probability,
            },
        )


class InstantaneousChannelGreedy(ResourceAllocationStrategy):
    method = "instantaneous_channel_greedy"
    csi_mode = "instantaneous"

    def allocate(
        self, problem: ResourceProblem, csi: InstantaneousCSI, round_idx: int
    ) -> AllocationDecision:
        if not isinstance(csi, InstantaneousCSI):
            raise TypeError("Channel-Greedy requires InstantaneousCSI.")
        minimum = minimum_bandwidth_ratio(problem, csi.channel_gain)
        bandwidth = np.zeros(problem.num_clients, dtype=np.float64)
        client_ids = np.arange(problem.num_clients)
        order = np.lexsort((client_ids, -csi.channel_gain))
        used = 0.0
        for client_id in order:
            required = minimum[client_id]
            if not problem.candidate_mask[client_id] or not np.isfinite(required):
                continue
            if required <= 1.0 and used + required <= 1.0 + 1.0e-12:
                bandwidth[client_id] = required
                used += required
        return _decision(
            problem,
            self.method,
            self.csi_mode,
            round_idx,
            bandwidth,
            minimum=minimum,
            metadata={"sort_metric": "channel_gain", "unused_bandwidth": 1.0 - used},
        )
