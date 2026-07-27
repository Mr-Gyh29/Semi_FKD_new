import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.distillation.classwise_logits import compute_classwise_logits
from src.distillation.logits_cache import LogitsCache
from src.distillation.warmup import WarmupPhase, WarmupTracker


class IdentityLogits(nn.Module):
    def forward(self, inputs):
        return inputs


def _result(inputs, labels):
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2, shuffle=False)
    return compute_classwise_logits(IdentityLogits(), loader, num_classes=3)


def test_warmup_initial_upload_and_first_round_cache_lifecycle():
    initial = [
        _result(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([0, 1]),
        ),
        _result(
            torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]),
            torch.tensor([1, 2]),
        ),
    ]
    expected = torch.stack([result.class_present for result in initial])
    cache = LogitsCache(2, 3, expected)
    tracker = WarmupTracker(required_local_rounds=3)
    for _ in range(3):
        tracker.record_local_round()

    uploads = {
        client_id: result.to_sparse_upload(client_id, round_idx=-1)
        for client_id, result in enumerate(initial)
    }
    cache.apply_sparse_round(
        -1,
        uploads,
        scheduled=torch.ones(2, dtype=torch.bool),
        success=torch.ones(2, dtype=torch.bool),
    )
    tracker.mark_initial_upload_complete(cache)
    assert tracker.phase is WarmupPhase.READY

    client_one_before = cache.logits[1].clone()
    updated_client_zero = _result(
        torch.tensor([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
        torch.tensor([0, 1]),
    )
    cache.apply_sparse_round(
        0,
        {0: updated_client_zero.to_sparse_upload(0, round_idx=0)},
        scheduled=torch.tensor([True, True]),
        success=torch.tensor([True, False]),
    )
    assert torch.all(cache.updated_round[0, expected[0]] == 0)
    assert torch.all(cache.updated_round[1, expected[1]] == -1)
    torch.testing.assert_allclose(cache.logits[1], client_one_before)
