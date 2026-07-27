import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.reproduction.wang2023 import (
    WANG_MODEL_NAMES,
    build_pls_teachers,
    create_wang_model,
    msfkd_decision,
    msfkd_gradient_contribution,
    msfkd_threshold,
    partition_iid,
    partition_non_iid,
    select_pls_subsets,
    wang_fkd_loss,
    wang_supervised_loss,
)
from src.reproduction.wang2023.runner import WangRunConfig, run_wang2023
from src.reproduction.wang2023.pls import _class_objective


def test_wang_models_return_ordered_probability_networks():
    inputs = torch.randn(3, 1, 28, 28)
    parameter_counts = []
    for name in WANG_MODEL_NAMES:
        model = create_wang_model(name, seed=7)
        probabilities = model(inputs)
        assert probabilities.shape == (3, 10)
        torch.testing.assert_close(
            probabilities.sum(dim=1), torch.ones(3), atol=1e-6, rtol=0
        )
        assert bool((probabilities >= 0).all())
        parameter_counts.append(sum(item.numel() for item in model.parameters()))
        linear_layers = [
            layer for layer in model.classifier if isinstance(layer, torch.nn.Linear)
        ]
        assert len(linear_layers) == 3
        assert linear_layers[-1].out_features == 10
    assert parameter_counts[0] > parameter_counts[1] > parameter_counts[2]


def test_wang_probability_mse_matches_equations_two_and_three():
    probabilities = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    labels = torch.tensor([0, 2])
    supervised = wang_supervised_loss(probabilities, labels)
    expected_supervised = torch.tensor(
        (((0.7 - 1) ** 2 + 0.2**2 + 0.1**2)
        + (0.1**2 + 0.3**2 + (0.6 - 1) ** 2))
        / 2
    )
    torch.testing.assert_close(supervised, expected_supervised)

    teachers = torch.tensor(
        [[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.05, 0.15, 0.8]]
    )
    result = wang_fkd_loss(
        probabilities,
        labels,
        teachers,
        torch.tensor([True, False, True]),
        distillation_weight=1.0,
    )
    expected_kd = (
        (probabilities[0] - teachers[0]).square().sum()
        + (probabilities[1] - teachers[2]).square().sum()
    ) / 2
    torch.testing.assert_close(result.kd, expected_kd)
    torch.testing.assert_close(result.total, expected_supervised + expected_kd)
    assert result.samples_with_teacher == 2


def test_wang_runner_rejects_unknown_output_space():
    with pytest.raises(ValueError, match="output_space"):
        WangRunConfig(
            dataset_name="synthetic_mnist",
            partition="iid",
            method="il",
            seed=1,
            output_space="hidden_features",
        ).validate()


def test_wang_runner_rejects_negative_warmup():
    with pytest.raises(ValueError, match="warmup_local_epochs"):
        WangRunConfig(
            dataset_name="synthetic_mnist",
            partition="iid",
            method="il",
            seed=1,
            warmup_local_epochs=-1,
        ).validate()


def test_wang_iid_partition_is_reproducible_and_disjoint():
    targets = np.tile(np.arange(10), 100)
    first = partition_iid(
        targets,
        num_clients=5,
        samples_per_client=40,
        train_samples_per_client=20,
        seed=13,
    )
    second = partition_iid(
        targets,
        num_clients=5,
        samples_per_client=40,
        train_samples_per_client=20,
        seed=13,
    )
    all_indices = []
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left.train_indices, right.train_indices)
        np.testing.assert_array_equal(
            left.validation_indices, right.validation_indices
        )
        assert len(left.train_indices) == 20
        assert len(left.validation_indices) == 20
        assert left.class_counts.sum() == 40
        all_indices.extend(left.train_indices.tolist())
        all_indices.extend(left.validation_indices.tolist())
    assert len(all_indices) == len(set(all_indices))


def test_wang_result_records_source_sample_reuse():
    generator = torch.Generator().manual_seed(19)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method="il",
        seed=17,
        num_clients=3,
        training_epochs=1,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
        disjoint_across_clients=True,
    )
    result = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    assert result["schema_version"] == 3
    assert 0.0 <= result["records"][0]["mean_local_combined_accuracy"] <= 1.0
    assert result["source_sample_reuse"] == {
        "total_assignments": 60,
        "unique_source_samples": 60,
        "duplicate_assignments": 0,
        "maximum_source_sample_multiplicity": 1,
    }


def test_wang_non_iid_partition_obeys_sampled_support_and_no_leakage():
    targets = np.repeat(np.arange(10), 500)
    splits = partition_non_iid(
        targets,
        num_clients=8,
        min_classes=1,
        max_classes=4,
        min_samples_per_class=10,
        max_samples_per_class=20,
        seed=21,
    )
    all_indices = []
    for split in splits:
        support = np.flatnonzero(split.class_counts)
        assert 1 <= len(support) <= 4
        assert np.all(split.class_counts[support] >= 10)
        assert np.all(split.class_counts[support] <= 20)
        assert not np.intersect1d(
            split.train_indices, split.validation_indices
        ).size
        all_indices.extend(split.train_indices.tolist())
        all_indices.extend(split.validation_indices.tolist())
    assert len(all_indices) == len(set(all_indices))


def test_pls_history_is_monotone_and_teachers_are_leave_one_out():
    generator = torch.Generator().manual_seed(5)
    raw = torch.rand((5, 3, 3), generator=generator)
    probabilities = raw / raw.sum(dim=2, keepdim=True)
    counts = torch.tensor(
        [
            [20, 0, 10],
            [10, 10, 0],
            [15, 20, 10],
            [0, 10, 20],
            [5, 5, 5],
        ],
        dtype=torch.float32,
    )
    selection = select_pls_subsets(probabilities, counts)
    for history in selection.objective_history.values():
        assert list(history) == sorted(history)
    assert not bool((selection.selected_mask & (counts == 0)).any())

    teachers, has_teacher = build_pls_teachers(
        probabilities, counts, selection
    )
    assert teachers.shape == (5, 3, 3)
    assert has_teacher.shape == (5, 3)
    for student_id in range(5):
        for class_id in range(3):
            peers = selection.selected_mask[:, class_id].clone()
            peers[student_id] = False
            expected_available = bool(counts[student_id, class_id] > 0 and peers.any())
            assert bool(has_teacher[student_id, class_id]) == expected_available
            if expected_available:
                torch.testing.assert_close(
                    teachers[student_id, class_id],
                    probabilities[peers, class_id].mean(dim=0),
                )


def test_pls_can_enforce_equation_four_minimum_cardinality():
    generator = torch.Generator().manual_seed(71)
    raw = torch.rand((5, 3, 3), generator=generator)
    probabilities = raw / raw.sum(dim=2, keepdim=True)
    counts = torch.ones((5, 3))

    selection = select_pls_subsets(
        probabilities,
        counts,
        minimum_selected_per_class=2,
    )

    assert bool((selection.selected_mask.sum(dim=0) >= 2).all())
    teachers, has_teacher = build_pls_teachers(probabilities, counts, selection)
    assert teachers.shape == (5, 3, 3)
    assert bool(has_teacher.all())


def test_pls_rejects_negative_minimum_cardinality():
    probabilities = torch.full((2, 2, 2), 0.5)
    counts = torch.ones((2, 2))
    with pytest.raises(ValueError, match="minimum_selected_per_class"):
        select_pls_subsets(
            probabilities,
            counts,
            minimum_selected_per_class=-1,
        )


def test_vectorized_pls_objective_matches_leave_one_out_reference():
    generator = torch.Generator().manual_seed(43)
    raw = torch.rand((6, 4, 4), generator=generator)
    probabilities = raw / raw.sum(dim=2, keepdim=True)
    counts = torch.tensor(
        [
            [3, 0, 2, 1],
            [2, 4, 0, 0],
            [1, 2, 3, 0],
            [0, 1, 2, 4],
            [5, 0, 1, 2],
            [2, 3, 0, 1],
        ],
        dtype=torch.float32,
    )
    class_id = 0
    subset = torch.tensor([True, False, True, False, True, False])
    actual = _class_objective(
        probabilities, counts, subset, class_id, distillation_weight=0.7
    )

    target = torch.eye(4)[class_id]
    total_counts = counts.sum(dim=1)
    expected = 0.0
    for student_id in torch.nonzero(counts[:, class_id] > 0).flatten().tolist():
        peers = subset.clone()
        peers[student_id] = False
        residual = target - probabilities[student_id, class_id]
        if peers.any():
            teacher = probabilities[peers, class_id].mean(dim=0)
            residual = residual + 0.7 * (
                teacher - probabilities[student_id, class_id]
            )
        fraction = counts[student_id, class_id] / total_counts[student_id]
        expected += float(fraction.square() * residual.square().sum())
    assert actual == pytest.approx(expected, rel=1.0e-6, abs=1.0e-7)


def test_common_pls_teacher_uses_one_shared_average_for_every_student():
    probabilities = torch.tensor(
        [
            [[0.8, 0.2], [0.3, 0.7]],
            [[0.6, 0.4], [0.2, 0.8]],
            [[0.5, 0.5], [0.4, 0.6]],
        ]
    )
    counts = torch.ones((3, 2))
    selection = type("Selection", (), {})()
    selection.selected_mask = torch.tensor(
        [[True, False], [False, True], [True, True]]
    )
    teachers, available = build_pls_teachers(
        probabilities, counts, selection, teacher_mode="common"
    )
    expected_class_zero = probabilities[[0, 2], 0].mean(dim=0)
    for student_id in range(3):
        torch.testing.assert_close(teachers[student_id, 0], expected_class_zero)
    assert bool(available.all())


def test_msfkd_equations_28_and_31_are_kept_separate():
    supervised = torch.tensor([1.0, 0.0])
    increment = torch.tensor([0.5, 0.0])
    contribution = msfkd_gradient_contribution(supervised, increment)
    threshold = msfkd_threshold(
        supervised,
        increment,
        learning_rate=0.1,
        smoothness=2.0,
        strong_convexity=1.0,
        distillation_weight=1.0,
        sigma_supervised=0.0,
        sigma_kd=0.0,
    )
    assert contribution == pytest.approx(1.25)
    assert threshold == pytest.approx(0.4375)
    decision = msfkd_decision(
        supervised,
        increment,
        learning_rate=0.1,
        smoothness=2.0,
        strong_convexity=1.0,
        distillation_weight=1.0,
        sigma_supervised=0.0,
        sigma_kd=0.0,
    )
    assert decision.use_kd
    assert decision.contribution == pytest.approx(contribution)
    assert decision.threshold == pytest.approx(threshold)


def test_msfkd_threshold_rejects_singular_step_size():
    with pytest.raises(ValueError, match="singular"):
        msfkd_threshold(
            torch.ones(2),
            torch.ones(2),
            learning_rate=0.2,
            smoothness=5.0,
            strong_convexity=1.0,
            distillation_weight=1.0,
            sigma_supervised=0.01,
            sigma_kd=0.01,
        )


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_wang_runner_supports_deterministic_minibatch_standard_updates(optimizer):
    generator = torch.Generator().manual_seed(31)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method="il",
        seed=29,
        num_clients=3,
        training_epochs=2,
        optimizer=optimizer,
        local_batch_size=4,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
    )
    first = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    second = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    assert first["records"] == second["records"]
    record = first["records"][-1]
    assert 0.0 <= record["mean_local_training_accuracy"] <= 1.0
    assert set(record["validation_accuracy_by_architecture"]) == set(WANG_MODEL_NAMES)


@pytest.mark.parametrize("output_space", ["probabilities", "raw_logits"])
def test_wang_runner_reports_local_and_official_test_metrics(output_space):
    generator = torch.Generator().manual_seed(47)
    images = torch.randn((240, 1, 28, 28), generator=generator)
    targets = torch.arange(240) % 10
    train_dataset = TensorDataset(images[:200], targets[:200])
    test_dataset = TensorDataset(images[200:], targets[200:])
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method="il",
        seed=53,
        num_clients=3,
        training_epochs=1,
        optimizer="adam",
        local_batch_size=4,
        output_space=output_space,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
    )
    result = run_wang2023(
        train_dataset,
        targets[:200].numpy(),
        config,
        test_dataset=test_dataset,
        device="cpu",
    )
    official = result["official_test"]
    assert result["config"]["output_space"] == output_space
    assert 0.0 <= official["mean_accuracy"] <= 1.0
    assert official["mean_supervised_mse"] >= 0.0
    assert set(official["accuracy_by_architecture"]) == set(WANG_MODEL_NAMES)


def test_wang_runner_records_round_zero_supervised_warmup_separately():
    generator = torch.Generator().manual_seed(59)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method="pls",
        seed=61,
        num_clients=3,
        training_epochs=1,
        local_epochs_per_round=1,
        warmup_local_epochs=2,
        optimizer="adam",
        local_batch_size=4,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
    )
    result = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    assert result["initial_record"] is not None
    assert result["warmup_record"] is not None
    assert len(result["records"]) == 1
    assert result["records"][0]["epoch"] == 1
    assert result["config"]["warmup_local_epochs"] == 2


def test_wang_warmup_is_method_paired_before_teacher_assignment():
    generator = torch.Generator().manual_seed(67)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    records = []
    for method in ["il", "fd", "pls", "msfkd", "pls_msfkd"]:
        config = WangRunConfig(
            dataset_name="synthetic_mnist",
            partition="iid",
            method=method,
            seed=71,
            num_clients=3,
            training_epochs=1,
            local_epochs_per_round=1,
            warmup_local_epochs=2,
            optimizer="adam",
            local_batch_size=4,
            iid_samples_per_client=20,
            iid_train_samples_per_client=10,
        )
        result = run_wang2023(dataset, targets.numpy(), config, device="cpu")
        records.append(result["warmup_record"])
    assert records[1:] == records[:-1]


def test_wang_runner_supports_paired_multistep_msfkd_branches():
    generator = torch.Generator().manual_seed(37)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method="msfkd",
        seed=41,
        num_clients=3,
        training_epochs=2,
        local_epochs_per_round=2,
        optimizer="adam",
        local_batch_size=4,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
    )
    first = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    second = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    assert first["records"] == second["records"]


@pytest.mark.parametrize("method", ["il", "fd", "pls", "msfkd", "pls_msfkd"])
def test_wang_runner_smoke_closes_one_paper_epoch(method):
    generator = torch.Generator().manual_seed(4)
    images = torch.randn((200, 1, 28, 28), generator=generator)
    targets = torch.arange(200) % 10
    dataset = TensorDataset(images, targets)
    config = WangRunConfig(
        dataset_name="synthetic_mnist",
        partition="iid",
        method=method,
        seed=17,
        num_clients=3,
        training_epochs=1,
        iid_samples_per_client=20,
        iid_train_samples_per_client=10,
    )
    result = run_wang2023(dataset, targets.numpy(), config, device="cpu")
    assert result["config"]["method"] == method
    assert len(result["records"]) == 1
    assert len(result["split_summary"]) == 3
    record = result["records"][0]
    assert 0.0 <= record["mean_local_validation_accuracy"] <= 1.0
    assert record["mean_local_validation_loss"] >= 0.0
    if method == "il":
        assert record["clients_using_kd"] == 0
