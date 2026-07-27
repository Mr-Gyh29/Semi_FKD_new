import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.distillation.classwise_logits import compute_classwise_logits


class IdentityLogits(nn.Module):
    def forward(self, inputs):
        return inputs


def _loader():
    inputs = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
            [-1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
        ]
    )
    labels = torch.tensor([0, 0, 1, 1])
    return DataLoader(TensorDataset(inputs, labels), batch_size=2, shuffle=False)


def test_classwise_logits_are_raw_means_by_ground_truth_label():
    result = compute_classwise_logits(IdentityLogits(), _loader(), num_classes=3)
    torch.testing.assert_allclose(result.logits[0], torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_allclose(result.logits[1], torch.zeros(3))
    torch.testing.assert_allclose(result.logits[2], torch.zeros(3))
    assert torch.equal(result.class_counts, torch.tensor([2, 2, 0]))
    assert torch.equal(result.class_present, torch.tensor([True, True, False]))


def test_valid_zero_logits_row_is_preserved_by_class_indicator():
    result = compute_classwise_logits(IdentityLogits(), _loader(), num_classes=3)
    assert torch.count_nonzero(result.logits[1]) == 0
    assert bool(result.class_present[1])
    assert not bool(result.class_present[2])


def test_sparse_upload_contains_only_present_class_rows():
    result = compute_classwise_logits(IdentityLogits(), _loader(), num_classes=3)
    upload = result.to_sparse_upload(client_id=4, round_idx=-1)
    assert upload.client_id == 4
    assert upload.round_idx == -1
    assert upload.num_rows == 2
    assert torch.equal(upload.class_ids, torch.tensor([0, 1]))
    torch.testing.assert_allclose(upload.logits, result.logits[:2])


def test_computation_restores_model_training_mode():
    model = IdentityLogits()
    model.train()
    compute_classwise_logits(model, _loader(), num_classes=3)
    assert model.training


def test_empty_loader_returns_all_invalid_zero_placeholders():
    empty = DataLoader(
        TensorDataset(torch.empty((0, 3)), torch.empty((0,), dtype=torch.long)),
        batch_size=2,
    )
    result = compute_classwise_logits(IdentityLogits(), empty, num_classes=3)
    assert torch.count_nonzero(result.logits) == 0
    assert not result.class_present.any()
    assert torch.count_nonzero(result.class_counts) == 0


def test_wrong_model_output_shape_is_rejected():
    model = nn.Linear(3, 2)
    with pytest.raises(ValueError, match="Model output must have shape"):
        compute_classwise_logits(model, _loader(), num_classes=3)
