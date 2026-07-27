from collections import Counter

import pytest
import torch

from src.models.complexity import count_parameters
from src.models.registry import (
    assign_architectures,
    build_client_models,
    create_model,
)


@pytest.mark.parametrize("architecture", ["small_cnn", "tiny_cnn"])
def test_model_returns_raw_logits_with_expected_shape(architecture):
    model = create_model(architecture, num_classes=10, seed=2026)
    model.eval()
    outputs = model(torch.randn(4, 3, 32, 32))
    assert outputs.shape == (4, 10)
    assert not torch.allclose(outputs.sum(dim=1), torch.ones(4), atol=1e-4)


def test_parameter_counts_match_spec_ranges():
    small = count_parameters(create_model("small_cnn", 10, seed=1))
    tiny = count_parameters(create_model("tiny_cnn", 10, seed=1))
    assert 100_000 <= small <= 500_000
    assert 500_000 <= tiny <= 1_500_000
    assert tiny > small


def test_balanced_architecture_assignment_is_reproducible():
    first = assign_architectures(20, ["small_cnn", "tiny_cnn"], 2026)
    second = assign_architectures(20, ["small_cnn", "tiny_cnn"], 2026)
    assert first == second
    assert Counter(first) == {"small_cnn": 10, "tiny_cnn": 10}


def test_seed_model_reproduces_mapping_and_initial_weights():
    first_models, first_mapping = build_client_models(
        4, ["small_cnn", "tiny_cnn"], 10, 2026
    )
    second_models, second_mapping = build_client_models(
        4, ["small_cnn", "tiny_cnn"], 10, 2026
    )
    assert first_mapping == second_mapping
    for first_model, second_model in zip(first_models, second_models):
        for name, first_tensor in first_model.state_dict().items():
            torch.testing.assert_allclose(first_tensor, second_model.state_dict()[name])


def test_seeded_creation_does_not_change_global_torch_rng():
    torch.manual_seed(99)
    expected = torch.rand(3)
    torch.manual_seed(99)
    create_model("small_cnn", 10, seed=2026)
    actual = torch.rand(3)
    torch.testing.assert_allclose(actual, expected)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError, match="Unknown model architecture"):
        create_model("missing", 10)
