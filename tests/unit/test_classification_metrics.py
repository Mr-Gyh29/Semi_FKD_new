import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.federation.state import LocalEvaluationResult
from src.metrics.classification import (
    aggregate_local_evaluations,
    evaluate_classification,
)


def test_evaluation_reports_sample_correct_accuracy_and_supervised_loss_only():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    model.train()
    loader = DataLoader(
        TensorDataset(torch.eye(2), torch.tensor([0, 1])),
        batch_size=1,
        shuffle=False,
        drop_last=False,
    )
    result = evaluate_classification(model, loader, num_classes=2)
    assert result.num_samples == 2
    assert result.num_correct == 2
    assert result.accuracy == 1.0
    assert result.supervised_loss == 0.0
    assert model.training


def test_local_aggregation_is_unweighted_across_clients():
    evaluations = [
        LocalEvaluationResult(10, 10, 1.0, 0.2),
        LocalEvaluationResult(90, 0, 0.0, 0.8),
    ]
    metrics = aggregate_local_evaluations(evaluations)
    assert metrics["avg_local_accuracy"] == 0.5
    assert metrics["avg_local_supervised_loss"] == 0.5
    assert metrics["sample_weighted_accuracy"] == 0.1
    assert metrics["sample_weighted_supervised_loss"] == 0.74
