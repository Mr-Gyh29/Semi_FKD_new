import numpy as np

from src.resource_allocation.base import AllocationDecision, ResourceProblem
from src.wireless.latency import (
    compute_latency_s,
    minimum_bandwidth_ratio,
    realize_resource_outcome,
    uplink_rate_bps,
)
from src.wireless.success_probability import statistical_success_probability


def _problem():
    return ResourceProblem(
        num_samples=np.asarray([10.0, 10.0]),
        cycles_per_sample=np.asarray([2.0, 2.0]),
        cpu_frequency_hz=np.asarray([10.0, 10.0]),
        logit_payload_bits=np.asarray([10.0, 10.0]),
        utility=np.asarray([1.0, 1.0]),
        candidate_mask=np.asarray([True, True]),
        local_epochs=1,
        total_bandwidth_hz=10.0,
        latency_threshold_s=5.0,
        normalized_transmit_power=1.0,
        normalized_noise_variance=1.0,
    )


def test_rate_compute_and_transmit_latency_match_manuscript_formulas():
    problem = _problem()
    rate = uplink_rate_bps(
        np.asarray([0.5, 0.0]),
        np.asarray([1.0, 1.0]),
        10.0,
        1.0,
        1.0,
    )
    np.testing.assert_allclose(rate, np.asarray([5.0, 0.0]))
    np.testing.assert_allclose(compute_latency_s(problem), np.asarray([2.0, 2.0]))

    decision = AllocationDecision(
        method="test",
        csi_mode="instantaneous",
        round_idx=0,
        bandwidth_ratio=np.asarray([0.5, 0.0]),
        scheduled=np.asarray([True, False]),
    )
    outcome = realize_resource_outcome(problem, decision, np.asarray([1.0, 1.0]))
    assert outcome.transmit_s[0] == 2.0
    assert outcome.total_s[0] == 4.0
    assert np.isinf(outcome.transmit_s[1])
    assert not outcome.success[1]


def test_minimum_bandwidth_hits_latency_deadline():
    problem = _problem()
    minimum = minimum_bandwidth_ratio(problem, np.asarray([1.0, 1.0]))
    np.testing.assert_allclose(minimum, np.asarray([1.0 / 3.0, 1.0 / 3.0]))
    decision = AllocationDecision(
        method="test",
        csi_mode="instantaneous",
        round_idx=0,
        bandwidth_ratio=np.asarray([minimum[0], 0.0]),
        scheduled=np.asarray([True, False]),
        min_bandwidth_ratio=minimum,
    )
    outcome = realize_resource_outcome(problem, decision, np.asarray([1.0, 1.0]))
    assert abs(outcome.total_s[0] - 5.0) < 1.0e-10
    assert outcome.success[0]


def test_compute_infeasible_client_has_infinite_minimum_bandwidth():
    problem = _problem()
    impossible = ResourceProblem(
        **{
            **problem.__dict__,
            "latency_threshold_s": 2.0,
        }
    )
    minimum = minimum_bandwidth_ratio(impossible, np.asarray([1.0, 1.0]))
    assert np.isinf(minimum).all()


def test_statistical_probability_handles_zero_bandwidth_and_is_monotone_here():
    problem = _problem()
    average = np.asarray([1.0, 1.0])
    low = statistical_success_probability(
        np.asarray([0.1, 0.0]), average, problem
    )
    high = statistical_success_probability(
        np.asarray([0.5, 0.0]), average, problem
    )
    assert low[1] == 0.0
    assert high[0] > low[0]
    assert np.all((high >= 0) & (high <= 1))
