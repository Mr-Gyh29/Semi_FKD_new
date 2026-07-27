import json

import numpy as np
import pytest

from src.data.partition import PartitionConfig, generate_mixed_partition


def _targets(samples_per_class: int, num_classes: int = 4) -> np.ndarray:
    return np.repeat(np.arange(num_classes), samples_per_class)


def _config(seed: int = 2026) -> PartitionConfig:
    return PartitionConfig(
        num_clients=8,
        num_classes=4,
        alpha_label=0.5,
        alpha_quantity=0.7,
        clients_per_class=4,
        clients_per_class_per_domain=(2, 2),
        classes_per_client_range=(2, 2),
        clients_per_domain_group=(4, 4),
        min_train_samples_per_client=50,
        min_test_samples_per_client=10,
        seed_data=seed,
    )


def _assert_same_partition(left, right) -> None:
    np.testing.assert_array_equal(left.domain_groups, right.domain_groups)
    np.testing.assert_allclose(left.quantity_shares, right.quantity_shares)
    np.testing.assert_array_equal(left.class_present, right.class_present)
    for client_id in left.train_indices:
        np.testing.assert_array_equal(
            left.train_indices[client_id], right.train_indices[client_id]
        )
        np.testing.assert_array_equal(
            left.test_indices[client_id], right.test_indices[client_id]
        )


def test_fixed_seed_reproduces_indices_and_metadata():
    train_targets = _targets(400)
    test_targets = _targets(100)
    first = generate_mixed_partition(train_targets, test_targets, _config())
    second = generate_mixed_partition(train_targets, test_targets, _config())
    _assert_same_partition(first, second)


def test_partition_uses_every_sample_once_without_replacement():
    train_targets = _targets(400)
    test_targets = _targets(100)
    result = generate_mixed_partition(train_targets, test_targets, _config())

    all_train = np.concatenate(list(result.train_indices.values()))
    all_test = np.concatenate(list(result.test_indices.values()))
    np.testing.assert_array_equal(np.sort(all_train), np.arange(len(train_targets)))
    np.testing.assert_array_equal(np.sort(all_test), np.arange(len(test_targets)))


def test_support_domain_and_local_class_constraints_hold():
    result = generate_mixed_partition(_targets(400), _targets(100), _config())
    local_class_counts = result.class_present.sum(axis=1)
    np.testing.assert_array_equal(local_class_counts, np.full(8, 2))

    for class_id, clients in result.class_support.items():
        assert len(clients) == 4
        domain_counts = np.bincount(result.domain_groups[clients], minlength=2)
        np.testing.assert_array_equal(domain_counts, np.asarray([2, 2]))
        np.testing.assert_array_equal(np.flatnonzero(result.class_present[:, class_id]), clients)


def test_class_support_range_can_produce_heterogeneous_client_degrees():
    config = PartitionConfig(
        num_clients=20,
        num_classes=10,
        alpha_label=0.5,
        alpha_quantity=0.7,
        clients_per_class=8,
        clients_per_class_per_domain=(4, 4),
        classes_per_client_range=(3, 6),
        clients_per_domain_group=(10, 10),
        min_train_samples_per_client=100,
        min_test_samples_per_client=20,
        seed_data=2026,
    )
    result = generate_mixed_partition(
        np.repeat(np.arange(10), 5000),
        np.repeat(np.arange(10), 1000),
        config,
    )
    local_class_counts = result.class_present.sum(axis=1)
    assert local_class_counts.min() >= 3
    assert local_class_counts.max() <= 6
    assert np.unique(local_class_counts).size > 1
    assert local_class_counts.sum() == 80


def test_minimum_sample_constraints_hold():
    result = generate_mixed_partition(_targets(400), _targets(100), _config())
    assert np.all(result.train_samples_per_client >= 50)
    assert np.all(result.test_samples_per_client >= 10)
    assert np.isclose(result.quantity_shares.sum(), 1.0)


def test_active_class_fraction_and_dominant_class_cap_hold():
    base = _config()
    config = PartitionConfig(
        **{
            **base.__dict__,
            "alpha_label": 2.0,
            "min_active_class_fraction": 0.1,
            "max_dominant_class_fraction": 0.9,
            "max_attempts": 5000,
        }
    )
    result = generate_mixed_partition(_targets(400), _targets(100), config)
    for counts in (result.train_class_counts, result.test_class_counts):
        fractions = counts / counts.sum(axis=1, keepdims=True)
        assert np.all(fractions[counts > 0] >= 0.1 - 1.0e-12)
        assert np.all(fractions.max(axis=1) <= 0.9 + 1.0e-12)


def test_different_seed_changes_partition():
    first = generate_mixed_partition(_targets(400), _targets(100), _config(2026))
    second = generate_mixed_partition(_targets(400), _targets(100), _config(2027))
    assert any(
        not np.array_equal(first.train_indices[k], second.train_indices[k])
        for k in first.train_indices
    )


def test_partition_metadata_can_be_saved(tmp_path):
    result = generate_mixed_partition(_targets(400), _targets(100), _config())
    output = tmp_path / "partition.json"
    result.save(output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["seed_data"] == 2026
    assert payload["label_projection_strength"] == 0.0
    assert len(payload["train_indices"]) == 8
    assert len(payload["class_support"]) == 4


def test_infeasible_class_support_fails_early():
    config = PartitionConfig(
        num_clients=8,
        num_classes=4,
        alpha_label=0.5,
        alpha_quantity=0.7,
        clients_per_class=2,
        clients_per_class_per_domain=(1, 1),
        classes_per_client_range=(2, 3),
        clients_per_domain_group=(4, 4),
        min_train_samples_per_client=1,
        min_test_samples_per_client=1,
        seed_data=2026,
    )
    with pytest.raises(ValueError, match="globally infeasible"):
        generate_mixed_partition(_targets(20), _targets(10), config)
