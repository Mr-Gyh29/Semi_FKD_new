import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.distillation.logits_cache import LogitsCache
from src.distillation.warmup import WarmupTracker
from src.federation.client import LocalClient
from src.teacher_selection.average_logits import AverageLogitsTeacher
from src.teacher_selection.base import TeacherSelectionState


TRAINING_CONFIG = {
    "optimizer": "sgd",
    "learning_rate": 0.05,
    "momentum": 0.9,
    "weight_decay": 0,
    "scheduler": "constant",
    "local_epochs": 1,
}


def _loader(client_id):
    inputs = torch.tensor(
        [
            [1.0 + 0.1 * client_id, 0.0],
            [0.0, 1.0 + 0.1 * client_id],
            [0.8, 0.2],
            [0.2, 0.8],
        ]
    )
    labels = torch.tensor([0, 1, 0, 1])
    return DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )


def _client(client_id, initial_model):
    return LocalClient(
        client_id=client_id,
        model=copy.deepcopy(initial_model),
        train_loader=_loader(client_id),
        logits_loader=_loader(client_id),
        test_loader=_loader(client_id),
        num_classes=2,
        training_config=TRAINING_CONFIG,
    )


def test_warmup_teacher_selection_local_update_and_cache_commit_order():
    torch.manual_seed(2026)
    initial_model = nn.Linear(2, 2, bias=False)
    clients = [_client(client_id, initial_model) for client_id in range(3)]
    tracker = WarmupTracker(required_local_rounds=1)
    warmup_results = [client.train_warmup_step(0) for client in clients]
    tracker.record_local_round()

    expected = torch.stack(
        [result.classwise_logits.class_present for result in warmup_results]
    )
    cache = LogitsCache(3, 2, expected)
    initial_uploads = {
        client_id: result.classwise_logits.to_sparse_upload(client_id, -1)
        for client_id, result in enumerate(warmup_results)
    }
    cache.apply_sparse_round(
        -1,
        initial_uploads,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.ones(3, dtype=torch.bool),
    )
    tracker.mark_initial_upload_complete(cache)

    decision_snapshot = cache.snapshot()
    state = TeacherSelectionState.from_cache(
        decision_snapshot,
        round_idx=0,
        distillation_weight=0.5,
        class_counts=torch.stack(
            [result.classwise_logits.class_counts for result in warmup_results]
        ),
    )
    assignment = AverageLogitsTeacher().select(state)
    round_results = [
        client.train_one_round(
            0,
            assignment.teacher_logits[client_id],
            assignment.has_teacher[client_id],
            0.5,
        )
        for client_id, client in enumerate(clients)
    ]
    assert torch.equal(cache.logits, decision_snapshot.logits)

    uploads = {
        client_id: result.classwise_logits.to_sparse_upload(client_id, 0)
        for client_id, result in enumerate(round_results)
    }
    cache.apply_sparse_round(
        0,
        uploads,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.ones(3, dtype=torch.bool),
    )
    assert torch.all(cache.updated_round[expected] == 0)
    assert all(result.kd_loss > 0 for result in round_results)
    assert all(client.evaluate().num_samples == 4 for client in clients)
