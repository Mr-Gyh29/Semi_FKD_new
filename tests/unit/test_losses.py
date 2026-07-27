import pytest
import torch

from src.distillation.losses import (
    pfkd_loss,
    raw_logits_kd_loss,
    supervised_squared_loss,
)


def test_supervised_loss_uses_sample_mean_of_squared_vector_norms():
    logits = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    labels = torch.tensor([0, 1])
    loss = supervised_squared_loss(logits, labels)
    torch.testing.assert_allclose(loss, torch.tensor(0.5))


def test_kd_loss_is_normalized_by_all_batch_samples():
    logits = torch.zeros((3, 2))
    labels = torch.tensor([0, 1, 1])
    teachers = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    kd, used = raw_logits_kd_loss(
        logits, labels, teachers, torch.tensor([True, False])
    )
    torch.testing.assert_allclose(kd, torch.tensor(1.0 / 3.0))
    assert used == 1


def test_masked_teacher_rows_are_never_read():
    logits = torch.zeros((2, 2))
    labels = torch.tensor([0, 1])
    teachers = torch.tensor([[1.0, 0.0], [float("nan"), float("nan")]])
    kd, used = raw_logits_kd_loss(
        logits, labels, teachers, torch.tensor([True, False])
    )
    torch.testing.assert_allclose(kd, torch.tensor(0.5))
    assert used == 1


def test_total_loss_matches_manuscript_linear_combination():
    logits = torch.zeros((2, 2), requires_grad=True)
    labels = torch.tensor([0, 1])
    teachers = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    components = pfkd_loss(
        logits,
        labels,
        teachers,
        torch.tensor([True, True]),
        distillation_weight=0.5,
    )
    expected = components.supervised + 0.5 * components.kd
    torch.testing.assert_allclose(components.total, expected)
    components.total.backward()
    assert logits.grad is not None


def test_no_teacher_returns_differentiable_zero_kd_term():
    logits = torch.zeros((2, 2), requires_grad=True)
    components = pfkd_loss(
        logits,
        torch.tensor([0, 1]),
        None,
        None,
        distillation_weight=0.5,
    )
    assert float(components.kd) == 0.0
    assert components.samples_with_teacher == 0
    components.total.backward()
    assert logits.grad is not None


def test_partial_teacher_arguments_are_rejected():
    with pytest.raises(ValueError, match="must be provided together"):
        pfkd_loss(
            torch.zeros((1, 2)),
            torch.tensor([0]),
            torch.zeros((2, 2)),
            None,
            0.5,
        )
