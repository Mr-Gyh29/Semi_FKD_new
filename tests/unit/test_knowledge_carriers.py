import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.distillation.knowledge_carriers import (
    calibrated_probabilities,
    calibrated_probability_kd_loss,
    compute_relational_prototypes,
    relational_prototype_kd_loss,
)


class FeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(2, 3, bias=False)

    def forward_features(self, inputs):
        return self.feature(inputs)

    def forward(self, inputs):
        return self.forward_features(inputs)


def test_calibrated_probabilities_remove_shift_and_scale():
    logits = torch.tensor([[1.0, 2.0, 4.0]])
    expected = calibrated_probabilities(logits, 2.0)
    actual = calibrated_probabilities(logits * 7.0 + 11.0, 2.0)
    assert torch.allclose(actual, expected, atol=1.0e-6)


def test_calibrated_kl_is_zero_for_matching_teacher():
    logits = torch.tensor([[1.0, 3.0], [3.0, 1.0]])
    labels = torch.tensor([0, 1])
    teachers = calibrated_probabilities(logits, 1.0)
    loss, count = calibrated_probability_kd_loss(
        logits, labels, teachers, torch.tensor([True, True]), 1.0
    )
    assert count == 2
    assert abs(float(loss)) < 1.0e-6


def test_relational_prototypes_are_common_class_indexed_geometry():
    model = FeatureModel()
    loader = DataLoader(
        TensorDataset(
            torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0, 0, 1]),
        ),
        batch_size=3,
    )
    result = compute_relational_prototypes(model, loader, 3)
    assert result.prototypes.shape == (3, 3)
    assert result.relations.shape == (3, 3)
    assert result.class_present.tolist() == [True, True, False]
    assert torch.allclose(result.relations.diag()[:2], torch.ones(2))
    assert torch.equal(result.relations[2], torch.zeros(3))


def test_relational_loss_uses_student_coordinates_and_class_relations():
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    references = torch.eye(2)
    teacher_relations = torch.eye(2)
    validity = torch.ones((2, 2), dtype=torch.bool)
    loss, count = relational_prototype_kd_loss(
        features,
        torch.tensor([0, 1]),
        references,
        teacher_relations,
        validity,
        torch.tensor([True, True]),
    )
    assert count == 2
    assert abs(float(loss)) < 1.0e-7
