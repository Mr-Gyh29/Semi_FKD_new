import numpy as np

from src.resource_allocation.branch_and_bound import (
    solve_knapsack_bnb,
    solve_knapsack_brute_force,
)


def test_bnb_finds_counterexample_missed_by_density_greedy():
    weights = np.asarray([0.6, 0.5, 0.5])
    values = np.asarray([9.0, 7.0, 7.0])
    result = solve_knapsack_bnb(weights, values, relative_gap=0.0)
    np.testing.assert_array_equal(result.selected, np.asarray([False, True, True]))
    assert result.objective == 14.0
    assert result.status == "optimal"
    assert result.relative_gap == 0.0


def test_bnb_matches_brute_force_for_random_small_instances():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        weights = rng.uniform(0.05, 0.7, size=9)
        values = rng.uniform(0.1, 10.0, size=9)
        expected_mask, expected_value = solve_knapsack_brute_force(weights, values)
        result = solve_knapsack_bnb(
            weights,
            values,
            relative_gap=0.0,
            max_nodes=100000,
            timeout_s=10.0,
        )
        assert result.status == "optimal"
        assert abs(result.objective - expected_value) < 1.0e-10
        np.testing.assert_array_equal(result.selected, expected_mask)


def test_bnb_node_limit_is_explicit_and_returns_feasible_incumbent():
    result = solve_knapsack_bnb(
        np.asarray([0.6, 0.5, 0.5]),
        np.asarray([9.0, 7.0, 7.0]),
        relative_gap=0.0,
        max_nodes=1,
        timeout_s=10.0,
    )
    assert result.status == "node_limit"
    assert result.total_weight <= 1.0 + 1.0e-12
    assert result.upper_bound >= result.objective
