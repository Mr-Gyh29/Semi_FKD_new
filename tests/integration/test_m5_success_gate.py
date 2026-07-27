import numpy as np
import pytest
import torch

from src.distillation.classwise_logits import ClasswiseLogitsResult
from src.distillation.logits_cache import LogitsCache
from src.federation.coordinator import (
    commit_successful_logits,
    execute_successful_updates,
)
from src.federation.state import LocalUpdateResult
from src.resource_allocation.baselines import InstantaneousEqualBandwidth
from src.resource_allocation.base import ResourceProblem
from src.wireless.channel import InstantaneousCSI
from src.wireless.latency import realize_resource_outcome


def _problem():
    return ResourceProblem(
        num_samples=np.ones(2),
        cycles_per_sample=np.ones(2),
        cpu_frequency_hz=np.full(2, 1.0e9),
        logit_payload_bits=np.full(2, 10.0),
        utility=np.ones(2),
        candidate_mask=np.ones(2, dtype=bool),
        local_epochs=1,
        total_bandwidth_hz=10.0,
        latency_threshold_s=1.0,
        normalized_transmit_power=1.0,
        normalized_noise_variance=1.0,
    )


def _result(client_id):
    present = torch.tensor([client_id == 0, client_id == 1])
    logits = torch.zeros((2, 2))
    logits[present] = float(client_id + 1)
    classwise = ClasswiseLogitsResult(
        logits=logits,
        class_present=present,
        class_counts=present.to(torch.long),
    )
    return LocalUpdateResult(
        client_id=client_id,
        phase="pfkd",
        round_idx=0,
        model_state_before="before",
        model_state_after="after",
        supervised_loss=1.0,
        kd_loss=0.0,
        total_loss=1.0,
        mean_grad_norm_sq=1.0,
        processed_samples=1,
        samples_with_teacher=0,
        local_epochs=1,
        committed=True,
        classwise_logits=classwise,
        classwise_predictions=logits.clone(),
    )


def test_only_realized_success_client_trains_and_updates_cache():
    problem = _problem()
    csi = InstantaneousCSI(np.ones(2), np.asarray([100.0, 1.0e-6]))
    decision = InstantaneousEqualBandwidth().allocate(problem, csi, 0)
    outcome = realize_resource_outcome(problem, decision, csi.channel_gain)
    np.testing.assert_array_equal(outcome.success, np.asarray([True, False]))

    called = []
    updates = execute_successful_updates(
        {0: object(), 1: object()},
        outcome,
        lambda client_id, _: called.append(client_id) or _result(client_id),
    )
    assert called == [0]
    assert set(updates) == {0}

    expected = torch.tensor([[True, False], [False, True]])
    cache = LogitsCache(2, 2, expected)
    initial_logits = torch.zeros((2, 2, 2))
    cache.apply_dense_round(
        -1,
        initial_logits,
        expected,
        scheduled=torch.ones(2, dtype=torch.bool),
        success=torch.ones(2, dtype=torch.bool),
    )
    failed_before = cache.logits[1].clone()
    commit_successful_logits(cache, 0, updates, outcome)
    assert torch.all(cache.updated_round[0, expected[0]] == 0)
    assert torch.all(cache.updated_round[1, expected[1]] == -1)
    torch.testing.assert_allclose(cache.logits[1], failed_before)


def test_failed_client_update_is_rejected_by_commit_gate():
    problem = _problem()
    csi = InstantaneousCSI(np.ones(2), np.asarray([100.0, 1.0e-6]))
    decision = InstantaneousEqualBandwidth().allocate(problem, csi, 0)
    outcome = realize_resource_outcome(problem, decision, csi.channel_gain)
    cache = LogitsCache(2, 2, torch.tensor([[True, False], [False, True]]))
    with pytest.raises(ValueError, match="must equal successful clients"):
        commit_successful_logits(cache, 0, {0: _result(0), 1: _result(1)}, outcome)
