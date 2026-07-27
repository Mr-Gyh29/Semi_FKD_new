"""Configuration-driven wireless scheduling registry."""

from __future__ import annotations

from typing import Mapping

from .baselines import (
    InstantaneousChannelGreedy,
    InstantaneousEqualBandwidth,
    InstantaneousRandomBandwidth,
    StatisticalEqualBandwidth,
    StatisticalRandomBandwidth,
)
from .instantaneous import ProposedInstantaneousCSI
from .statistical import ProposedStatisticalCSI


def build_resource_strategy(config: Mapping):
    method = config["resource_allocation"]["method"]
    concentration = config["resource_allocation"]["random_bandwidth"][
        "dirichlet_concentration"
    ]
    seed = config["randomness"]["seed_bandwidth"]
    if method == "proposed_instantaneous":
        solver = config["resource_allocation"]["bnb"]
        return ProposedInstantaneousCSI(
            relative_gap=solver["relative_gap"],
            max_nodes=solver["max_nodes"],
            timeout_s=solver["timeout_s"],
        )
    if method == "instantaneous_channel_greedy":
        return InstantaneousChannelGreedy()
    if method == "instantaneous_equal_bandwidth":
        return InstantaneousEqualBandwidth()
    if method == "instantaneous_random_bandwidth":
        return InstantaneousRandomBandwidth(concentration, seed)
    if method == "statistical_equal_bandwidth":
        return StatisticalEqualBandwidth()
    if method == "statistical_random_bandwidth":
        return StatisticalRandomBandwidth(concentration, seed)
    if method == "proposed_statistical":
        return ProposedStatisticalCSI(config["resource_allocation"]["sca"])
    raise ValueError(f"Unknown resource_allocation.method: {method!r}")
