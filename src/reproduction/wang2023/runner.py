"""Minimal paper-setting runner for IL, FD, PLS, MSFKD, and PLS+MSFKD."""

from __future__ import annotations

import copy
import csv
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .losses import wang_fkd_loss, wang_supervised_loss
from .models import WANG_MODEL_NAMES, create_wang_model
from .msfkd import msfkd_decision
from .partition import WangClientSplit, partition_iid, partition_non_iid
from .pls import PLSSelection, build_pls_teachers, select_pls_subsets


WANG_METHODS = ("il", "fd", "pls", "msfkd", "pls_msfkd")


@dataclass(frozen=True)
class WangRunConfig:
    dataset_name: str
    partition: str
    method: str
    seed: int
    num_clients: int = 50
    num_classes: int = 10
    training_epochs: int = 20
    local_epochs_per_round: int = 1
    warmup_local_epochs: int = 0
    learning_rate: float = 0.001
    optimizer: str = "sgd"
    local_batch_size: Optional[int] = None
    output_space: str = "probabilities"
    teacher_mode: str = "leave_one_out"
    pls_min_selected_per_class: int = 0
    distillation_weight: float = 1.0
    smoothness: float = 5.0
    strong_convexity: float = 1.0
    sigma_supervised: float = 0.01
    sigma_kd: float = 0.01
    iid_samples_per_client: int = 200
    iid_train_samples_per_client: int = 100
    non_iid_min_classes: int = 1
    non_iid_max_classes: int = 10
    non_iid_min_samples_per_class: int = 10
    non_iid_max_samples_per_class: int = 100
    disjoint_across_clients: bool = True

    def validate(self) -> None:
        if self.method not in WANG_METHODS:
            raise ValueError(f"Unknown Wang method {self.method!r}.")
        if self.partition not in {"iid", "non_iid"}:
            raise ValueError("partition must be iid or non_iid.")
        if self.num_clients <= 0 or self.num_classes != 10:
            raise ValueError("The paper setting requires positive clients and 10 classes.")
        if (
            self.training_epochs <= 0
            or self.local_epochs_per_round <= 0
            or self.warmup_local_epochs < 0
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "training_epochs, local_epochs_per_round, and learning_rate "
                "must be positive; warmup_local_epochs cannot be negative."
            )
        if self.optimizer not in {"sgd", "adam"}:
            raise ValueError("optimizer must be sgd or adam.")
        if self.local_batch_size is not None and self.local_batch_size <= 0:
            raise ValueError("local_batch_size must be positive or None.")
        if self.output_space not in {"probabilities", "raw_logits"}:
            raise ValueError("output_space must be probabilities or raw_logits.")
        if self.teacher_mode not in {"leave_one_out", "common"}:
            raise ValueError("teacher_mode must be leave_one_out or common.")
        if not 0 <= self.pls_min_selected_per_class <= self.num_clients:
            raise ValueError(
                "pls_min_selected_per_class must be between zero and num_clients."
            )
        if self.distillation_weight < 0:
            raise ValueError("distillation_weight cannot be negative.")


def assign_wang_architectures(num_clients: int, seed: int) -> list[str]:
    base, remainder = divmod(num_clients, len(WANG_MODEL_NAMES))
    assignments = []
    for index, name in enumerate(WANG_MODEL_NAMES):
        assignments.extend([name] * (base + (1 if index < remainder else 0)))
    rng = np.random.default_rng(seed)
    rng.shuffle(assignments)
    return assignments


def _configure_determinism(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _build_splits(
    targets: np.ndarray,
    config: WangRunConfig,
) -> list[WangClientSplit]:
    if config.partition == "iid":
        return partition_iid(
            targets,
            num_clients=config.num_clients,
            samples_per_client=config.iid_samples_per_client,
            train_samples_per_client=config.iid_train_samples_per_client,
            seed=config.seed,
            disjoint_across_clients=config.disjoint_across_clients,
        )
    return partition_non_iid(
        targets,
        num_clients=config.num_clients,
        min_classes=config.non_iid_min_classes,
        max_classes=config.non_iid_max_classes,
        min_samples_per_class=config.non_iid_min_samples_per_class,
        max_samples_per_class=config.non_iid_max_samples_per_class,
        seed=config.seed,
        disjoint_across_clients=config.disjoint_across_clients,
    )


def _source_sample_reuse_summary(
    splits: Sequence[WangClientSplit],
) -> dict[str, int]:
    assigned = np.concatenate(
        [
            np.concatenate((split.train_indices, split.validation_indices))
            for split in splits
        ]
    )
    _, multiplicities = np.unique(assigned, return_counts=True)
    return {
        "total_assignments": int(assigned.size),
        "unique_source_samples": int(multiplicities.size),
        "duplicate_assignments": int(assigned.size - multiplicities.size),
        "maximum_source_sample_multiplicity": int(multiplicities.max()),
    }


def _full_batch(dataset: Dataset, indices: Sequence[int]):
    subset = Subset(dataset, [int(index) for index in indices])
    return next(iter(DataLoader(subset, batch_size=len(subset), shuffle=False)))


def _model_output(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    output_space: str,
) -> torch.Tensor:
    if output_space == "probabilities":
        return model(inputs)
    if output_space == "raw_logits":
        forward_logits = getattr(model, "forward_logits", None)
        if forward_logits is None:
            raise TypeError("raw_logits requires a model.forward_logits method.")
        return forward_logits(inputs)
    raise ValueError("output_space must be probabilities or raw_logits.")


@torch.no_grad()
def compute_classwise_probabilities(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    num_classes: int,
    *,
    device: torch.device,
    output_space: str = "probabilities",
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    loader = DataLoader(
        Subset(dataset, [int(index) for index in indices]),
        batch_size=min(256, max(1, len(indices))),
        shuffle=False,
    )
    sums = torch.zeros((num_classes, num_classes), device=device)
    counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        outputs = _model_output(model, inputs, output_space)
        sums.index_add_(0, labels, outputs)
        counts.index_add_(0, labels, torch.ones_like(labels))
    means = torch.zeros_like(sums)
    present = counts > 0
    means[present] = sums[present] / counts[present].unsqueeze(1)
    return means.cpu(), counts.cpu()


@torch.no_grad()
def _evaluate_local(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    *,
    device: torch.device,
    output_space: str,
) -> tuple[float, float]:
    subset = Subset(dataset, [int(index) for index in indices])
    loader = DataLoader(
        subset,
        batch_size=min(256, len(subset)),
        shuffle=False,
    )
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        outputs = _model_output(model, inputs, output_space)
        batch_size = int(labels.numel())
        correct += int((outputs.argmax(dim=1) == labels).sum())
        total += batch_size
        loss_sum += float(wang_supervised_loss(outputs, labels)) * batch_size
    return correct / total, loss_sum / total


@torch.no_grad()
def _evaluate_official_test(
    models: Sequence[torch.nn.Module],
    architecture_map: Sequence[str],
    test_dataset: Dataset,
    config: WangRunConfig,
    *,
    device: torch.device,
) -> dict:
    indices = range(len(test_dataset))
    accuracies = []
    losses = []
    by_architecture: dict[str, list[float]] = {
        architecture: [] for architecture in WANG_MODEL_NAMES
    }
    for model, architecture in zip(models, architecture_map):
        accuracy, loss = _evaluate_local(
            model,
            test_dataset,
            indices,
            device=device,
            output_space=config.output_space,
        )
        accuracies.append(accuracy)
        losses.append(loss)
        by_architecture[architecture].append(accuracy)
    return {
        "mean_accuracy": float(np.mean(accuracies)),
        "mean_supervised_mse": float(np.mean(losses)),
        "accuracy_by_architecture": {
            architecture: float(np.mean(values))
            for architecture, values in by_architecture.items()
        },
    }


def _evaluate_client_models(
    models: Sequence[torch.nn.Module],
    architecture_map: Sequence[str],
    train_dataset: Dataset,
    splits: Sequence[WangClientSplit],
    config: WangRunConfig,
    *,
    device: torch.device,
) -> dict:
    validation_accuracies = []
    validation_losses = []
    training_accuracies = []
    combined_accuracies = []
    architecture_accuracies: dict[str, list[float]] = {
        architecture: [] for architecture in WANG_MODEL_NAMES
    }
    for model, split, architecture in zip(models, splits, architecture_map):
        training_accuracy, _ = _evaluate_local(
            model,
            train_dataset,
            split.train_indices,
            device=device,
            output_space=config.output_space,
        )
        validation_accuracy, validation_loss = _evaluate_local(
            model,
            train_dataset,
            split.validation_indices,
            device=device,
            output_space=config.output_space,
        )
        training_accuracies.append(training_accuracy)
        validation_accuracies.append(validation_accuracy)
        validation_losses.append(validation_loss)
        combined_accuracies.append(
            (
                training_accuracy * len(split.train_indices)
                + validation_accuracy * len(split.validation_indices)
            )
            / (len(split.train_indices) + len(split.validation_indices))
        )
        architecture_accuracies[architecture].append(validation_accuracy)
    return {
        "mean_local_training_accuracy": float(np.mean(training_accuracies)),
        "mean_local_validation_accuracy": float(np.mean(validation_accuracies)),
        "mean_local_combined_accuracy": float(np.mean(combined_accuracies)),
        "mean_local_validation_loss": float(np.mean(validation_losses)),
        "validation_accuracy_by_architecture": {
            architecture: float(np.mean(values))
            for architecture, values in architecture_accuracies.items()
        },
    }


def _flatten(gradients: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([gradient.detach().reshape(-1) for gradient in gradients])


def _create_optimizer(
    model: torch.nn.Module,
    config: WangRunConfig,
) -> torch.optim.Optimizer:
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate)


def _train_standard_epoch(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    teacher: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    config: WangRunConfig,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    shuffle_seed: int,
) -> dict:
    model.train()
    subset = Subset(dataset, [int(index) for index in indices])
    batch_size = config.local_batch_size or len(subset)
    generator = torch.Generator().manual_seed(shuffle_seed)
    sample_count = 0
    supervised_sum = 0.0
    kd_sum = 0.0
    total_sum = 0.0
    samples_with_teacher = 0
    for local_epoch in range(config.local_epochs_per_round):
        generator.manual_seed(shuffle_seed + local_epoch)
        loader = DataLoader(
            subset,
            batch_size=min(batch_size, len(subset)),
            shuffle=config.local_batch_size is not None,
            generator=generator,
        )
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = torch.as_tensor(labels, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            outputs = _model_output(model, inputs, config.output_space)
            loss = wang_fkd_loss(
                outputs,
                labels,
                teacher,
                has_teacher,
                config.distillation_weight,
            )
            loss.total.backward()
            optimizer.step()
            current_batch_size = int(labels.numel())
            sample_count += current_batch_size
            supervised_sum += float(loss.supervised.detach()) * current_batch_size
            kd_sum += float(loss.kd.detach()) * current_batch_size
            total_sum += float(loss.total.detach()) * current_batch_size
            samples_with_teacher += int(loss.samples_with_teacher)

    return {
        "supervised_loss": supervised_sum / sample_count,
        "kd_loss": kd_sum / sample_count,
        "total_loss": total_sum / sample_count,
        "used_kd": bool(samples_with_teacher),
        "msfkd_contribution": None,
        "msfkd_threshold": None,
    }


def _compute_msfkd_decision(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    teacher: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    config: WangRunConfig,
):
    model.train()
    parameters = tuple(model.parameters())
    outputs = _model_output(model, inputs, config.output_space)
    supervised = wang_supervised_loss(outputs, labels)
    supervised_gradients = torch.autograd.grad(
        supervised, parameters, retain_graph=True
    )
    if (
        teacher is None
        or has_teacher is None
        or config.distillation_weight == 0
        or not bool(has_teacher[labels].any())
    ):
        return None

    components = wang_fkd_loss(
        outputs,
        labels,
        teacher,
        has_teacher,
        config.distillation_weight,
    )
    total_gradients = torch.autograd.grad(components.total, parameters)
    supervised_vector = _flatten(supervised_gradients)
    total_vector = _flatten(total_gradients)
    increment_vector = (
        total_vector - supervised_vector
    ) / float(config.distillation_weight)
    decision = msfkd_decision(
        supervised_vector,
        increment_vector,
        learning_rate=config.learning_rate,
        smoothness=config.smoothness,
        strong_convexity=config.strong_convexity,
        distillation_weight=config.distillation_weight,
        sigma_supervised=config.sigma_supervised,
        sigma_kd=config.sigma_kd,
    )
    return decision


def _train_msfkd_epoch(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    teacher: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    config: WangRunConfig,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    shuffle_seed: int,
) -> dict:
    inputs, labels = _full_batch(dataset, indices)
    inputs = inputs.to(device)
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    decision = _compute_msfkd_decision(
        model, inputs, labels, teacher, has_teacher, config
    )
    if decision is None:
        update = _train_standard_epoch(
            model,
            dataset,
            indices,
            None,
            None,
            config,
            optimizer,
            device=device,
            shuffle_seed=shuffle_seed,
        )
        update["msfkd_contribution"] = 0.0
        return update

    start_model_state = copy.deepcopy(model.state_dict())
    start_optimizer_state = copy.deepcopy(optimizer.state_dict())

    il_update = _train_standard_epoch(
        model,
        dataset,
        indices,
        None,
        None,
        config,
        optimizer,
        device=device,
        shuffle_seed=shuffle_seed,
    )
    il_model_state = copy.deepcopy(model.state_dict())
    il_optimizer_state = copy.deepcopy(optimizer.state_dict())

    model.load_state_dict(start_model_state)
    optimizer.load_state_dict(start_optimizer_state)
    kd_update = _train_standard_epoch(
        model,
        dataset,
        indices,
        teacher,
        has_teacher,
        config,
        optimizer,
        device=device,
        shuffle_seed=shuffle_seed,
    )
    if decision.use_kd:
        selected = kd_update
    else:
        model.load_state_dict(il_model_state)
        optimizer.load_state_dict(il_optimizer_state)
        selected = il_update

    selected["used_kd"] = decision.use_kd
    selected["msfkd_contribution"] = decision.contribution
    selected["msfkd_threshold"] = decision.threshold
    return selected


def _all_predictions(
    models: Sequence[torch.nn.Module],
    dataset: Dataset,
    splits: Sequence[WangClientSplit],
    num_classes: int,
    device: torch.device,
    output_space: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = []
    counts = []
    for model, split in zip(models, splits):
        means, local_counts = compute_classwise_probabilities(
            model,
            dataset,
            split.train_indices,
            num_classes,
            device=device,
            output_space=output_space,
        )
        probabilities.append(means)
        counts.append(local_counts)
    return torch.stack(probabilities), torch.stack(counts)


def _teacher_assignment(
    probabilities: torch.Tensor,
    counts: torch.Tensor,
    config: WangRunConfig,
) -> tuple[torch.Tensor, torch.Tensor, Optional[PLSSelection]]:
    if config.method == "il":
        shape = probabilities.shape
        return (
            torch.zeros(shape, dtype=probabilities.dtype),
            torch.zeros(shape[:2], dtype=torch.bool),
            None,
        )
    if config.method in {"pls", "pls_msfkd"}:
        selection = select_pls_subsets(
            probabilities,
            counts,
            distillation_weight=config.distillation_weight,
            teacher_mode=config.teacher_mode,
            minimum_selected_per_class=config.pls_min_selected_per_class,
        )
    else:
        selection = PLSSelection(
            selected_mask=counts > 0,
            objective_history={class_id: tuple() for class_id in range(config.num_classes)},
        )
    teachers, has_teacher = build_pls_teachers(
        probabilities,
        counts,
        selection,
        teacher_mode=config.teacher_mode,
    )
    return teachers, has_teacher, selection


def run_wang2023(
    train_dataset: Dataset,
    train_targets: np.ndarray,
    config: WangRunConfig,
    *,
    test_dataset: Optional[Dataset] = None,
    device: torch.device | str = "cpu",
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    config.validate()
    device = torch.device(device)
    _configure_determinism(config.seed, device)
    splits = _build_splits(np.asarray(train_targets, dtype=np.int64), config)
    architecture_map = assign_wang_architectures(config.num_clients, config.seed + 1)
    models = [
        create_wang_model(
            architecture,
            num_classes=config.num_classes,
            seed=config.seed * 1000 + client_id,
        ).to(device)
        for client_id, architecture in enumerate(architecture_map)
    ]
    optimizers = [_create_optimizer(model, config) for model in models]
    initial_record = _evaluate_client_models(
        models,
        architecture_map,
        train_dataset,
        splits,
        config,
        device=device,
    )
    warmup_record = None
    if config.warmup_local_epochs > 0:
        warmup_config = replace(
            config,
            method="il",
            local_epochs_per_round=config.warmup_local_epochs,
        )
        for client_id, (model, split) in enumerate(zip(models, splits)):
            _train_standard_epoch(
                model,
                train_dataset,
                split.train_indices,
                None,
                None,
                warmup_config,
                optimizers[client_id],
                device=device,
                shuffle_seed=(
                    config.seed * 10_000_000 + 9_000_000 + client_id
                ),
            )
        warmup_record = _evaluate_client_models(
            models,
            architecture_map,
            train_dataset,
            splits,
            config,
            device=device,
        )
        if progress is not None:
            progress(
                f"warmup_local_epochs={config.warmup_local_epochs} "
                f"train_accuracy="
                f"{100.0 * warmup_record['mean_local_training_accuracy']:.3f}% "
                f"accuracy="
                f"{100.0 * warmup_record['mean_local_validation_accuracy']:.3f}%"
            )
    predictions, counts = _all_predictions(
        models,
        train_dataset,
        splits,
        config.num_classes,
        device,
        config.output_space,
    )
    records = []

    for epoch in range(config.training_epochs):
        teachers, has_teacher, selection = _teacher_assignment(
            predictions, counts, config
        )
        used_kd_count = 0
        for client_id, (model, split) in enumerate(zip(models, splits)):
            teacher = teachers[client_id].to(device)
            teacher_mask = has_teacher[client_id].to(device)
            if config.method == "il":
                teacher = None
                teacher_mask = None
            if config.method in {"msfkd", "pls_msfkd"}:
                update = _train_msfkd_epoch(
                    model,
                    train_dataset,
                    split.train_indices,
                    teacher,
                    teacher_mask,
                    config,
                    optimizers[client_id],
                    device=device,
                    shuffle_seed=(
                        config.seed * 1_000_000 + epoch * config.num_clients + client_id
                    ),
                )
            else:
                update = _train_standard_epoch(
                    model,
                    train_dataset,
                    split.train_indices,
                    teacher,
                    teacher_mask,
                    config,
                    optimizers[client_id],
                    device=device,
                    shuffle_seed=(
                        config.seed * 1_000_000 + epoch * config.num_clients + client_id
                    ),
                )
            used_kd_count += int(update["used_kd"])

        metrics = _evaluate_client_models(
            models,
            architecture_map,
            train_dataset,
            splits,
            config,
            device=device,
        )
        selected_entries = (
            int(selection.selected_mask.sum()) if selection is not None else None
        )
        selected_by_class = (
            selection.selected_mask.sum(dim=0).tolist()
            if selection is not None
            else None
        )
        objective_initial_by_class = (
            [
                history[0] if history else None
                for history in selection.objective_history.values()
            ]
            if selection is not None
            else None
        )
        objective_final_by_class = (
            [
                history[-1] if history else None
                for history in selection.objective_history.values()
            ]
            if selection is not None
            else None
        )
        record = {
            "epoch": epoch + 1,
            **metrics,
            "clients_using_kd": used_kd_count,
            "selected_class_logits": selected_entries,
            "selected_class_logits_by_class": selected_by_class,
            "pls_objective_initial_by_class": objective_initial_by_class,
            "pls_objective_final_by_class": objective_final_by_class,
        }
        records.append(record)
        if progress is not None:
            progress(
                f"epoch={epoch + 1}/{config.training_epochs} "
                f"train_accuracy={100.0 * record['mean_local_training_accuracy']:.3f}% "
                f"accuracy={100.0 * record['mean_local_validation_accuracy']:.3f}% "
                f"loss={record['mean_local_validation_loss']:.6f} "
                f"kd_clients={used_kd_count}"
            )
        predictions, counts = _all_predictions(
            models,
            train_dataset,
            splits,
            config.num_classes,
            device,
            config.output_space,
        )

    official_test = (
        _evaluate_official_test(
            models,
            architecture_map,
            test_dataset,
            config,
            device=device,
        )
        if test_dataset is not None
        else None
    )
    return {
        "schema_version": 3,
        "config": asdict(config),
        "architecture_map": architecture_map,
        "split_summary": [
            {
                "client_id": client_id,
                "train_size": int(len(split.train_indices)),
                "validation_size": int(len(split.validation_indices)),
                "class_counts": split.class_counts.tolist(),
            }
            for client_id, split in enumerate(splits)
        ],
        "source_sample_reuse": _source_sample_reuse_summary(splits),
        "initial_record": initial_record,
        "warmup_record": warmup_record,
        "records": records,
        "official_test": official_test,
    }


def write_wang_result(result: dict, output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "wang2023_result.json"
    csv_path = output / "wang2023_curve.csv"
    markdown_path = output / "wang2023_summary.md"

    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["records"][0]))
        writer.writeheader()
        writer.writerows(result["records"])

    config = result["config"]
    final = result["records"][-1]
    official_test = result.get("official_test")
    warmup_record = result.get("warmup_record")
    official_line = (
        (
            "- Final mean official-test accuracy: "
            f"`{100.0 * official_test['mean_accuracy']:.3f}%`"
        )
        if official_test is not None
        else "- Final mean official-test accuracy: `not evaluated`"
    )
    markdown_path.write_text(
        "\n".join(
            [
                "# Wang 2023 Reproduction Result",
                "",
                f"- Dataset: `{config['dataset_name']}`",
                f"- Partition: `{config['partition']}`",
                f"- Method: `{config['method']}`",
                f"- Seed: `{config['seed']}`",
                f"- Clients: `{config['num_clients']}`",
                f"- Epochs: `{config['training_epochs']}`",
                f"- Warmup local epochs: `{config['warmup_local_epochs']}`",
                f"- Output space: `{config['output_space']}`",
                (
                    "- Post-warmup local validation accuracy: "
                    f"`{100.0 * warmup_record['mean_local_validation_accuracy']:.3f}%`"
                    if warmup_record is not None
                    else "- Post-warmup local validation accuracy: `not used`"
                ),
                (
                    "- Final mean local validation accuracy: "
                    f"`{100.0 * final['mean_local_validation_accuracy']:.3f}%`"
                ),
                (
                    "- Final mean local validation supervised MSE: "
                    f"`{final['mean_local_validation_loss']:.6f}`"
                ),
                official_line,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(markdown_path),
    }
