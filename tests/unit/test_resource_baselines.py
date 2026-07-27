import numpy as np
import pytest

from src.resource_allocation.baselines import (
    InstantaneousChannelGreedy,
    InstantaneousEqualBandwidth,
    InstantaneousRandomBandwidth,
    StatisticalEqualBandwidth,
    StatisticalRandomBandwidth,
)
from src.resource_allocation.base import ResourceProblem
from src.resource_allocation.instantaneous import (
    ProposedInstantaneousCSI,
    ProposedInstantaneousGreedyPlaceholder,
)
from src.wireless.channel import InstantaneousCSI, StatisticalCSI
from src.wireless.latency import realize_resource_outcome


def _problem():
    return ResourceProblem(
        num_samples=np.ones(4),
        cycles_per_sample=np.ones(4),
        cpu_frequency_hz=np.full(4, 1.0e9),
        logit_payload_bits=np.full(4, 2.0),
        utility=np.asarray([0.1, 100.0, 2.0, 3.0]),
        candidate_mask=np.asarray([True, True, True, True]),
        local_epochs=1,
        total_bandwidth_hz=1.0,
        latency_threshold_s=1.0,
        normalized_transmit_power=1.0,
        normalized_noise_variance=1.0,
    )


def _instantaneous():
    gain = np.asarray([15.0, 3.0, 1.0, 0.5])
    return InstantaneousCSI(np.ones(4), gain)


def test_equal_bandwidth_schedules_every_candidate_without_recycling():
    problem = _problem()
    decision = InstantaneousEqualBandwidth().allocate(
        problem, _instantaneous(), 0
    )
    np.testing.assert_allclose(decision.bandwidth_ratio, np.full(4, 0.25))
    assert decision.scheduled.all()


def test_random_bandwidth_is_reproducible_and_sums_to_one():
    problem = _problem()
    first = InstantaneousRandomBandwidth(1.0, 2026).allocate(
        problem, _instantaneous(), 2
    )
    second = InstantaneousRandomBandwidth(1.0, 2026).allocate(
        problem, _instantaneous(), 2
    )
    np.testing.assert_allclose(first.bandwidth_ratio, second.bandwidth_ratio)
    assert np.isclose(first.bandwidth_ratio.sum(), 1.0)
    assert np.all(first.bandwidth_ratio > 0)


def test_channel_greedy_orders_by_channel_not_utility():
    decision = InstantaneousChannelGreedy().allocate(
        _problem(), _instantaneous(), 0
    )
    assert decision.scheduled[0]
    assert not decision.scheduled[1]
    assert decision.metadata["sort_metric"] == "channel_gain"


def test_statistical_baselines_reject_instantaneous_csi_object():
    problem = _problem()
    with pytest.raises(TypeError, match="Statistical Equal"):
        StatisticalEqualBandwidth().allocate(problem, _instantaneous(), 0)
    with pytest.raises(TypeError, match="Statistical Random"):
        StatisticalRandomBandwidth(1.0, 1).allocate(
            problem, _instantaneous(), 0
        )


def test_statistical_decision_uses_average_gain_then_hidden_gain_realizes_success():
    problem = _problem()
    strategy = StatisticalEqualBandwidth()
    decision = strategy.allocate(problem, StatisticalCSI(np.ones(4)), 0)
    assert "success_probability" in decision.metadata
    strong = realize_resource_outcome(
        problem, decision, np.full(4, 1.0e9), average_channel_gain=np.ones(4)
    )
    weak = realize_resource_outcome(
        problem, decision, np.full(4, 1.0e-6), average_channel_gain=np.ones(4)
    )
    assert strong.success.sum() > weak.success.sum()
    np.testing.assert_allclose(
        strong.success_probability, weak.success_probability
    )


def test_proposed_placeholder_is_explicitly_not_final_bnb():
    decision = ProposedInstantaneousGreedyPlaceholder().allocate(
        _problem(), _instantaneous(), 0
    )
    assert decision.metadata["solver"] == "utility_density_greedy_placeholder"
    assert not decision.metadata["is_final_proposed_solver"]
    assert decision.bandwidth_ratio.sum() <= 1.0 + 1.0e-10


def test_final_proposed_instantaneous_uses_bnb():
    decision = ProposedInstantaneousCSI(relative_gap=0.0).allocate(
        _problem(), _instantaneous(), 0
    )
    assert decision.metadata["solver"] == "branch_and_bound"
    assert decision.metadata["is_final_proposed_solver"]
    assert decision.metadata["solver_status"] == "optimal"
    assert decision.bandwidth_ratio.sum() <= 1.0 + 1.0e-10
