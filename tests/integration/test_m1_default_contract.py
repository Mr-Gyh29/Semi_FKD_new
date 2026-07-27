import numpy as np

from src.config.loader import load_yaml
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.models.registry import assign_architectures


def test_default_partition_and_model_assignment_contract():
    config = load_yaml("configs/default.yaml")
    data_config = config["data"]
    seed_data = config["randomness"]["seed_data"]
    seed_model = config["randomness"]["seed_model"]
    partition_config = PartitionConfig.from_mapping(data_config, seed_data)

    train_targets = np.repeat(np.arange(10), 5000)
    test_targets = np.repeat(np.arange(10), 1000)
    partition = generate_mixed_partition(
        train_targets, test_targets, partition_config
    )

    assert np.all(partition.train_samples_per_client >= 500)
    assert np.all(partition.test_samples_per_client >= 100)
    assert np.all((partition.class_present.sum(axis=1) >= 3))
    assert np.all((partition.class_present.sum(axis=1) <= 6))
    assert np.unique(partition.class_present.sum(axis=1)).size > 1
    assert partition.class_present.sum() == 10 * 8
    np.testing.assert_array_equal(
        np.bincount(partition.domain_groups, minlength=2), np.asarray([10, 10])
    )
    for clients in partition.class_support.values():
        np.testing.assert_array_equal(
            np.bincount(partition.domain_groups[clients], minlength=2),
            np.asarray([4, 4]),
        )

    mapping = assign_architectures(
        num_clients=data_config["num_clients"],
        architectures=config["models"]["architectures"],
        seed_model=seed_model,
        assignment=config["models"]["assignment"],
    )
    assert mapping.count("small_cnn") == 10
    assert mapping.count("tiny_cnn") == 10
