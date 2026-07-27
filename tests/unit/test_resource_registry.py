from copy import deepcopy

import pytest

from src.config.loader import load_yaml
from src.resource_allocation.baselines import (
    InstantaneousChannelGreedy,
    InstantaneousEqualBandwidth,
    InstantaneousRandomBandwidth,
    StatisticalEqualBandwidth,
    StatisticalRandomBandwidth,
)
from src.resource_allocation.instantaneous import (
    ProposedInstantaneousCSI,
)
from src.resource_allocation.registry import build_resource_strategy
from src.resource_allocation.statistical import ProposedStatisticalCSI


@pytest.mark.parametrize(
    ("method", "expected_type"),
    [
        ("proposed_instantaneous", ProposedInstantaneousCSI),
        ("instantaneous_channel_greedy", InstantaneousChannelGreedy),
        ("instantaneous_equal_bandwidth", InstantaneousEqualBandwidth),
        ("instantaneous_random_bandwidth", InstantaneousRandomBandwidth),
        ("statistical_equal_bandwidth", StatisticalEqualBandwidth),
        ("statistical_random_bandwidth", StatisticalRandomBandwidth),
        ("proposed_statistical", ProposedStatisticalCSI),
    ],
)
def test_registry_constructs_resource_strategy(method, expected_type):
    config = deepcopy(load_yaml("configs/default.yaml"))
    config["resource_allocation"]["method"] = method
    assert isinstance(build_resource_strategy(config), expected_type)
