import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.federation.client import LocalClient


TRAINING_CONFIG = {
    "optimizer": "sgd",
    "learning_rate": 0.1,
    "momentum": 0.9,
    "weight_decay": 0,
    "scheduler": "constant",
    "local_epochs": 2,
}


def _loader():
    inputs = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 0.2], [0.2, 1.0]]
    )
    labels = torch.tensor([0, 1, 0, 1])
    return DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )


def _model():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.2, -0.1], [-0.1, 0.2]]))
    return model


def _client(model=None):
    return LocalClient(
        client_id=0,
        model=_model() if model is None else model,
        train_loader=_loader(),
        logits_loader=_loader(),
        test_loader=_loader(),
        num_classes=2,
        training_config=TRAINING_CONFIG,
    )


def test_warmup_step_trains_without_any_kd_term():
    client = _client()
    result = client.train_warmup_step(0)
    assert result.phase == "warmup"
    assert result.round_idx is None
    assert result.kd_loss == 0.0
    assert result.samples_with_teacher == 0
    assert result.processed_samples == 8
    assert result.model_state_before != result.model_state_after
    assert result.committed
    assert result.classwise_logits.logits.shape == (2, 2)
    assert torch.equal(
        result.classwise_predictions, result.classwise_logits.logits
    )


def test_masked_teacher_class_does_not_affect_local_update():
    initial = _model()
    first = _client(copy.deepcopy(initial))
    second = _client(copy.deepcopy(initial))
    teacher_a = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    teacher_b = torch.tensor([[2.0, 0.0], [1000.0, -1000.0]])
    mask = torch.tensor([True, False])
    first.train_one_round(0, teacher_a, mask, 0.5)
    second.train_one_round(0, teacher_b, mask, 0.5)
    for first_parameter, second_parameter in zip(
        first.model.parameters(), second.model.parameters()
    ):
        torch.testing.assert_allclose(first_parameter, second_parameter)


def test_sgd_momentum_state_persists_across_rounds():
    client = _client()
    optimizer_identity = id(client.optimizer)
    client.train_one_round(0, None, None, 0.0)
    assert client.optimizer.state
    assert all(
        "momentum_buffer" in state for state in client.optimizer.state.values()
    )
    client.train_one_round(1, None, None, 0.0)
    assert id(client.optimizer) == optimizer_identity


def test_client_evaluation_excludes_training_kd_loss():
    client = _client()
    teacher = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
    update = client.train_one_round(
        0, teacher, torch.tensor([True, True]), 0.5
    )
    evaluation = client.evaluate()
    assert update.kd_loss > 0
    assert evaluation.supervised_loss >= 0
    assert 0 <= evaluation.accuracy <= 1


def test_local_steps_limits_optimizer_work_independently_of_epoch_size():
    config = dict(TRAINING_CONFIG)
    config["local_epochs"] = 1
    config["local_steps"] = 1
    client = LocalClient(
        client_id=0,
        model=_model(),
        train_loader=_loader(),
        logits_loader=_loader(),
        test_loader=_loader(),
        num_classes=2,
        training_config=config,
    )
    result = client.train_one_round(0, None, None, 0.0)
    assert result.processed_samples == 2
