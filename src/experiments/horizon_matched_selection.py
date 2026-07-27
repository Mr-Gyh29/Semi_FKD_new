"""Five-step teacher selection with disjoint selection and certification probes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.distillation.logits_cache import LogitsCache
from src.distillation.knowledge_carriers import (
    calibrated_probabilities,
    calibrated_probability_kd_loss,
    compute_relational_prototypes,
    relational_prototype_kd_loss,
)
from src.distillation.losses import supervised_squared_loss
from src.experiments.candidate_replay import (
    _evaluate_detailed,
    _restore_runtime,
    _select_pairs,
    _snapshot_runtime,
)
from src.experiments.fixed_assignment_horizon import (
    _copy_batches,
    _evaluate_batches,
    _sha256,
    _sign,
    _train_fixed_steps,
    stratified_adaptation_probe_positions,
)
from src.experiments.probe_certification import _teacher_candidates
from src.federation.server import _build_clients, _runtime_device, _seed_runtime
from src.logging.checkpoint import load_checkpoint
from src.metrics.tracker import MetricsTracker


def stratified_horizon_matched_positions(
    targets: Sequence[int],
    probe_fraction: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    """Create disjoint adaptation, selection-probe, and certification-probe sets."""

    labels = np.asarray(targets, dtype=np.int64)
    adaptation, probe_pool = stratified_adaptation_probe_positions(
        labels, probe_fraction, seed
    )
    rng = np.random.default_rng(seed + 1)
    selection: list[int] = []
    certification: list[int] = []
    probe_array = np.asarray(probe_pool, dtype=np.int64)
    for class_id in np.unique(labels[probe_array]):
        positions = probe_array[labels[probe_array] == class_id]
        if positions.size < 2:
            raise ValueError(
                f"Class {int(class_id)} needs at least two probe samples for "
                "selection/certification separation."
            )
        shuffled = rng.permutation(positions)
        certification_count = max(1, positions.size // 2)
        certification_count = min(certification_count, positions.size - 1)
        certification.extend(
            int(position) for position in shuffled[:certification_count]
        )
        selection.extend(int(position) for position in shuffled[certification_count:])
    rng.shuffle(selection)
    rng.shuffle(certification)
    sets = [set(adaptation), set(selection), set(certification)]
    if any(sets[left] & sets[right] for left in range(3) for right in range(left + 1, 3)):
        raise AssertionError("Horizon-matched data subsets overlap.")
    if set().union(*sets) != set(range(labels.size)):
        raise AssertionError("Horizon-matched split does not cover the local dataset.")
    return adaptation, selection, certification


def _copy_first_batches(loader, count: int):
    if count < 1:
        raise ValueError("count must be positive.")
    iterator = iter(loader)
    batches = []
    try:
        for _ in range(count):
            inputs, labels = next(iterator)
            batches.append(
                (
                    inputs.detach().cpu().clone(),
                    torch.as_tensor(labels).detach().cpu().clone(),
                )
            )
    except StopIteration as exc:
        raise ValueError(
            f"Adaptation loader has fewer than {count} batches."
        ) from exc
    return tuple(batches)


def _virtual_five_step_metrics(
    client,
    snapshot: Mapping[str, Any],
    adaptation_batches,
    selection_batches,
    certification_batches,
    teacher_logits: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    weight: float,
    *,
    include_certification: bool,
    include_test: bool,
    carrier: str = "c0_raw_logits",
    temperature: float = 1.0,
    student_reference_prototypes: Optional[torch.Tensor] = None,
    teacher_relation_validity: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    _restore_runtime(client, snapshot)
    try:
        if carrier == "c0_raw_logits":
            train = _train_fixed_steps(
                client,
                adaptation_batches,
                len(adaptation_batches),
                teacher_logits,
                has_teacher,
                weight,
            )
        else:
            train = _train_carrier_steps(
                client,
                adaptation_batches,
                teacher_logits,
                has_teacher,
                weight,
                carrier=carrier,
                temperature=temperature,
                student_reference_prototypes=student_reference_prototypes,
                teacher_relation_validity=teacher_relation_validity,
            )
        result = {
            "train": train,
            "selection": _evaluate_batches(client, selection_batches),
        }
        if include_certification:
            result["certification"] = _evaluate_batches(
                client, certification_batches
            )
        if include_test:
            result["test"] = _evaluate_detailed(client)
        return result
    finally:
        _restore_runtime(client, snapshot)


def _train_carrier_steps(
    client,
    batches,
    teacher_knowledge: Optional[torch.Tensor],
    has_teacher: Optional[torch.Tensor],
    weight: float,
    *,
    carrier: str,
    temperature: float,
    student_reference_prototypes: Optional[torch.Tensor],
    teacher_relation_validity: Optional[torch.Tensor],
) -> dict[str, Any]:
    """Execute the paired five-step update for C1 or C2."""

    client.model.train()
    supervised_sum = 0.0
    kd_sum = 0.0
    total_sum = 0.0
    samples = 0
    samples_with_teacher = 0
    for inputs, labels in batches:
        inputs = inputs.to(client.device)
        labels = torch.as_tensor(labels, dtype=torch.long, device=client.device).view(-1)
        client.optimizer.zero_grad()
        if carrier == "c1_calibrated_probability":
            logits = client.model(inputs)
            supervised = supervised_squared_loss(logits, labels)
            if teacher_knowledge is None:
                kd = logits.sum() * 0.0
                matched = 0
            else:
                kd, matched = calibrated_probability_kd_loss(
                    logits,
                    labels,
                    teacher_knowledge,
                    has_teacher,
                    temperature,
                )
        elif carrier == "c2_relational_prototype":
            if student_reference_prototypes is None or teacher_relation_validity is None:
                raise ValueError("C2 requires student prototypes and relation validity.")
            features = client.model.forward_features(inputs)
            logits = client.model.classifier[-1](features)
            supervised = supervised_squared_loss(logits, labels)
            if teacher_knowledge is None:
                kd = logits.sum() * 0.0
                matched = 0
            else:
                kd, matched = relational_prototype_kd_loss(
                    features,
                    labels,
                    student_reference_prototypes,
                    teacher_knowledge,
                    teacher_relation_validity,
                    has_teacher,
                )
        else:
            raise ValueError(f"Unknown carrier: {carrier!r}")
        total = supervised + float(weight) * kd
        total.backward()
        client.optimizer.step()
        batch_size = int(inputs.shape[0])
        supervised_sum += float(supervised.detach()) * batch_size
        kd_sum += float(kd.detach()) * batch_size
        total_sum += float(total.detach()) * batch_size
        samples += batch_size
        samples_with_teacher += matched
    return {
        "supervised_loss": supervised_sum / samples,
        "kd_loss": kd_sum / samples,
        "total_loss": total_sum / samples,
        "samples": samples,
        "samples_with_teacher": samples_with_teacher,
        "optimizer_steps": len(batches),
    }


def _greedy_five_step_assignment(
    client,
    snapshot: Mapping[str, Any],
    adaptation_batches,
    selection_batches,
    certification_batches,
    cache: LogitsCache,
    class_present: np.ndarray,
    train_class_counts: np.ndarray,
    weight: float,
    tolerance: float,
    il_metrics: Mapping[str, Any],
    *,
    carrier: str = "c0_raw_logits",
    temperature: float = 1.0,
    knowledge: Optional[torch.Tensor] = None,
    knowledge_validity: Optional[torch.Tensor] = None,
    student_reference_prototypes: Optional[torch.Tensor] = None,
    certification_gate: str = "loss",
    teacher_mix: str = "single",
) -> dict[str, Any]:
    num_classes = int(client.num_classes)
    student_id = int(client.client_id)
    teachers = torch.zeros((num_classes, num_classes), dtype=torch.float32)
    has_teacher = torch.zeros(num_classes, dtype=torch.bool)
    teacher_ids = torch.full((num_classes,), -1, dtype=torch.long)
    teacher_components: dict[str, list[int]] = {}
    teacher_component_weights: dict[str, list[float]] = {}
    relation_validity = torch.zeros(
        (num_classes, num_classes), dtype=torch.bool
    )
    il_selection_loss = float(il_metrics["selection"]["supervised_loss"])
    current_loss = il_selection_loss
    candidate_records = []
    class_order = sorted(
        (int(class_id) for class_id in np.flatnonzero(class_present[student_id])),
        key=lambda class_id: (-int(train_class_counts[student_id, class_id]), class_id),
    )

    for class_position, class_id in enumerate(class_order):
        candidate_records.append(
            {
                "class_position": class_position,
                "class_id": class_id,
                "teacher_id": -1,
                "is_null": True,
                "selection_loss": current_loss,
                "selection_benefit_vs_il": il_selection_loss - current_loss,
                "incremental_selection_benefit": 0.0,
            }
        )
        best_teacher = -1
        best_loss = current_loss
        best_logits = None
        best_validity = None
        best_components: list[int] = []
        best_component_weights: list[float] = []
        candidate_scores = []
        for teacher_id in _teacher_candidates(class_present, student_id, class_id):
            trial_teachers = teachers.clone()
            trial_mask = has_teacher.clone()
            source = cache.logits if knowledge is None else knowledge
            trial_teachers[class_id] = source[teacher_id, class_id]
            trial_mask[class_id] = True
            trial_validity = relation_validity.clone()
            if knowledge_validity is not None:
                trial_validity[class_id] = knowledge_validity[teacher_id, class_id]
                if student_reference_prototypes is not None:
                    trial_validity[class_id] &= (
                        student_reference_prototypes.norm(dim=1) > 0
                    )
            trial = _virtual_five_step_metrics(
                client,
                snapshot,
                adaptation_batches,
                selection_batches,
                certification_batches,
                trial_teachers,
                trial_mask,
                weight,
                include_certification=False,
                include_test=False,
                carrier=carrier,
                temperature=temperature,
                student_reference_prototypes=student_reference_prototypes,
                teacher_relation_validity=trial_validity,
            )
            trial_loss = float(trial["selection"]["supervised_loss"])
            candidate_records.append(
                {
                    "class_position": class_position,
                    "class_id": class_id,
                    "teacher_id": teacher_id,
                    "is_null": False,
                    "selection_loss": trial_loss,
                    "selection_benefit_vs_il": il_selection_loss - trial_loss,
                    "incremental_selection_benefit": current_loss - trial_loss,
                }
            )
            candidate_scores.append((trial_loss, teacher_id))
            if trial_loss < best_loss - tolerance or (
                abs(trial_loss - best_loss) <= tolerance
                and best_teacher >= 0
                and teacher_id < best_teacher
            ):
                best_teacher = teacher_id
                best_loss = trial_loss
                best_logits = source[teacher_id, class_id].clone()
                best_validity = (
                    None
                    if knowledge_validity is None
                    else knowledge_validity[teacher_id, class_id].clone()
                )
                best_components = [teacher_id]
                best_component_weights = [1.0]
        if teacher_mix in {"top2_uniform", "top2_weighted"} and len(candidate_scores) >= 2:
            selected_ids = [
                teacher_id
                for _, teacher_id in sorted(candidate_scores)[:2]
            ]
            source = cache.logits if knowledge is None else knowledge
            mix_weights = (
                ((0.5, 0.5),)
                if teacher_mix == "top2_uniform"
                else ((0.25, 0.75), (0.5, 0.5), (0.75, 0.25))
            )
            for component_weights in mix_weights:
                mixture = torch.tensor(
                    component_weights, dtype=source.dtype
                ).view(-1, 1)
                mixed_logits = (source[selected_ids, class_id] * mixture).sum(dim=0)
                trial_teachers = teachers.clone()
                trial_mask = has_teacher.clone()
                trial_teachers[class_id] = mixed_logits
                trial_mask[class_id] = True
                trial_validity = relation_validity.clone()
                if knowledge_validity is not None:
                    trial_validity[class_id] = knowledge_validity[
                        selected_ids, class_id
                    ].all(dim=0)
                    if student_reference_prototypes is not None:
                        trial_validity[class_id] &= (
                            student_reference_prototypes.norm(dim=1) > 0
                        )
                mixture_trial = _virtual_five_step_metrics(
                    client,
                    snapshot,
                    adaptation_batches,
                    selection_batches,
                    certification_batches,
                    trial_teachers,
                    trial_mask,
                    weight,
                    include_certification=False,
                    include_test=False,
                    carrier=carrier,
                    temperature=temperature,
                    student_reference_prototypes=student_reference_prototypes,
                    teacher_relation_validity=trial_validity,
                )
                mixture_loss = float(
                    mixture_trial["selection"]["supervised_loss"]
                )
                if mixture_loss < best_loss - tolerance:
                    best_teacher = selected_ids[0]
                    best_loss = mixture_loss
                    best_logits = mixed_logits.clone()
                    best_validity = (
                        None
                        if knowledge_validity is None
                        else trial_validity[class_id].clone()
                    )
                    best_components = selected_ids
                    best_component_weights = list(component_weights)
        if best_teacher >= 0:
            teachers[class_id] = best_logits
            has_teacher[class_id] = True
            teacher_ids[class_id] = best_teacher
            teacher_components[str(class_id)] = best_components
            teacher_component_weights[str(class_id)] = best_component_weights
            if best_validity is not None:
                relation_validity[class_id] = best_validity
            current_loss = best_loss

    if bool(has_teacher.any()):
        selected = _virtual_five_step_metrics(
            client,
            snapshot,
            adaptation_batches,
            selection_batches,
            certification_batches,
            teachers,
            has_teacher,
            weight,
            include_certification=True,
            include_test=True,
            carrier=carrier,
            temperature=temperature,
            student_reference_prototypes=student_reference_prototypes,
            teacher_relation_validity=relation_validity,
        )
    else:
        selected = dict(il_metrics)
    certification_benefit = float(
        il_metrics["certification"]["supervised_loss"]
        - selected["certification"]["supervised_loss"]
    )
    certification_accuracy_benefit = float(
        selected["certification"]["accuracy"]
        - il_metrics["certification"]["accuracy"]
    )
    if certification_gate == "loss":
        accepted = bool(has_teacher.any()) and certification_benefit > tolerance
    elif certification_gate == "accuracy":
        accepted = (
            bool(has_teacher.any())
            and certification_accuracy_benefit > tolerance
        )
    elif certification_gate == "hybrid":
        accepted = (
            bool(has_teacher.any())
            and certification_benefit > tolerance
            and certification_accuracy_benefit >= -tolerance
        )
    else:
        raise ValueError(f"Unknown certification gate: {certification_gate!r}")
    proposed_assignment = dict(teacher_components)
    return {
        "teacher_logits": teachers,
        "has_teacher": has_teacher,
        "teacher_ids": teacher_ids,
        "teacher_components": teacher_components,
        "teacher_component_weights": teacher_component_weights,
        "proposed_assignment": proposed_assignment,
        "committed_assignment": proposed_assignment if accepted else {},
        "class_order": class_order,
        "candidate_records": candidate_records,
        "accepted": accepted,
        "selection_benefit_vs_il": il_selection_loss - current_loss,
        "certification_benefit_vs_il": certification_benefit,
        "certification_accuracy_benefit_vs_il": certification_accuracy_benefit,
        "selected_metrics": selected,
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for weight in sorted({float(record["lambda"]) for record in records}):
        selected = [record for record in records if float(record["lambda"]) == weight]
        accepted = [record for record in selected if bool(record["accepted"])]
        summaries.append(
            {
                "lambda": weight,
                "student_count": len(selected),
                "acceptance_rate": float(np.mean([r["accepted"] for r in selected])),
                "mean_proposed_class_count": float(
                    np.mean([r["proposed_class_count"] for r in selected])
                ),
                "mean_committed_class_count": float(
                    np.mean([r["committed_class_count"] for r in selected])
                ),
                "mean_selection_benefit_vs_il": float(
                    np.mean([r["selection_benefit_vs_il"] for r in selected])
                ),
                "mean_certification_benefit_vs_il": float(
                    np.mean([r["certification_benefit_vs_il"] for r in selected])
                ),
                "mean_certification_accuracy_benefit_vs_il": float(
                    np.mean(
                        [
                            r.get("certification_accuracy_benefit_vs_il", 0.0)
                            for r in selected
                        ]
                    )
                ),
                "mean_raw_test_loss_benefit_vs_il": float(
                    np.mean([r["raw_test_loss_benefit_vs_il"] for r in selected])
                ),
                "mean_raw_test_accuracy_benefit_vs_il": float(
                    np.mean([r["raw_test_accuracy_benefit_vs_il"] for r in selected])
                ),
                "mean_committed_test_loss_benefit_vs_il": float(
                    np.mean([r["committed_test_loss_benefit_vs_il"] for r in selected])
                ),
                "mean_committed_test_accuracy_benefit_vs_il": float(
                    np.mean([r["committed_test_accuracy_benefit_vs_il"] for r in selected])
                ),
                "false_acceptance_rate": float(
                    np.mean([r["raw_test_loss_benefit_vs_il"] <= 0 for r in accepted])
                )
                if accepted
                else float("nan"),
                "accuracy_false_acceptance_rate": float(
                    np.mean(
                        [
                            r["raw_test_accuracy_benefit_vs_il"] < 0
                            for r in accepted
                        ]
                    )
                )
                if accepted
                else float("nan"),
                "certification_test_sign_agreement": float(
                    np.mean(
                        [
                            _sign(r["certification_benefit_vs_il"], 1.0e-12)
                            == _sign(r["raw_test_loss_benefit_vs_il"], 1.0e-12)
                            for r in accepted
                        ]
                    )
                )
                if accepted
                else float("nan"),
            }
        )
    return summaries


def run_horizon_matched_selection_replay(
    config: Mapping[str, Any],
    warmup_checkpoint: str | Path,
    reference_replay: str | Path,
    *,
    lambdas: Optional[Sequence[float]] = None,
    student_indices: Optional[list[int]] = None,
    all_clients: bool = False,
    probe_fraction: float = 0.2,
    split_seed: int = 6041,
    local_steps: int = 5,
    tolerance: float = 1.0e-12,
    carrier: str = "c0_raw_logits",
    temperature: float = 1.0,
    certification_gate: str = "loss",
    teacher_mix: str = "single",
    download: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    if local_steps != 5:
        raise ValueError("D006 currently fixes local_steps=5.")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative.")
    carriers = {
        "c0_raw_logits",
        "c1_calibrated_probability",
        "c2_relational_prototype",
    }
    if carrier not in carriers:
        raise ValueError(f"carrier must be one of {sorted(carriers)}.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if certification_gate not in {"loss", "accuracy", "hybrid"}:
        raise ValueError("certification_gate must be loss, accuracy, or hybrid.")
    if teacher_mix not in {"single", "top2_uniform", "top2_weighted"}:
        raise ValueError(
            "teacher_mix must be single, top2_uniform, or top2_weighted."
        )

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    reference_path = Path(reference_replay)
    reference = json.loads(reference_path.read_text())
    checkpoint_path = Path(warmup_checkpoint)
    checkpoint_sha = _sha256(checkpoint_path)
    if checkpoint_sha != reference["warmup_checkpoint_sha256"]:
        raise ValueError("Reference replay and warm-up checkpoint do not match.")
    selected_lambdas = (
        [float(value) for value in reference["lambdas"]]
        if lambdas is None
        else [float(value) for value in lambdas]
    )
    if not selected_lambdas or any(value <= 0 for value in selected_lambdas):
        raise ValueError("lambdas must be positive.")

    seed = int(config["experiment"]["seeds"][0])
    _seed_runtime(seed)
    device = _runtime_device(config)
    data_config = config["data"]
    bundle = load_datasets(
        data_config["dataset"],
        data_config["root"],
        download=download,
        debug_subset=bool(data_config["debug_subset"]),
        debug_train_samples=int(data_config["debug_train_samples"]),
        debug_test_samples=int(data_config["debug_test_samples"]),
        seed_data=int(config["randomness"]["seed_data"]),
    )
    partition = generate_mixed_partition(
        bundle.train_targets,
        bundle.test_targets,
        PartitionConfig.from_mapping(
            data_config, int(config["randomness"]["seed_data"])
        ),
    )
    clients, architectures = _build_clients(config, bundle, partition, device)
    expected_present = torch.as_tensor(partition.class_present, dtype=torch.bool)
    cache = LogitsCache(len(clients), int(data_config["num_classes"]), expected_present)
    tracker = MetricsTracker()
    resumed = load_checkpoint(checkpoint_path, clients, cache, tracker, architectures)
    if resumed.completed_rounds != 0:
        raise ValueError("D006 requires a zero-round warm-up checkpoint.")
    knowledge = None
    knowledge_validity = None
    relational_results = None
    if carrier == "c1_calibrated_probability":
        knowledge = calibrated_probabilities(cache.logits, temperature)
    elif carrier == "c2_relational_prototype":
        relational_results = [
            compute_relational_prototypes(
                client.model,
                client.logits_loader,
                int(data_config["num_classes"]),
                device=device,
            )
            for client in clients
        ]
        knowledge = torch.stack([item.relations for item in relational_results])
        knowledge_validity = torch.stack(
            [
                item.class_present[:, None] & item.class_present[None, :]
                for item in relational_results
            ]
        )

    if all_clients:
        students = [
            {
                "student_id": client_id,
                "domain_group": int(partition.domain_groups[client_id]),
                "architecture": architectures[client_id],
                "local_classes": np.flatnonzero(
                    partition.class_present[client_id]
                ).tolist(),
            }
            for client_id in range(len(clients))
        ]
    else:
        replay_pairs = _select_pairs(
            partition.class_present,
            partition.train_class_counts,
            partition.test_class_counts,
            partition.domain_groups,
            architectures,
            len(reference["students"]),
        )
        students = [
            {
                "student_id": pair.student_id,
                "domain_group": pair.domain_group,
                "architecture": pair.architecture,
                "local_classes": np.flatnonzero(
                    partition.class_present[pair.student_id]
                ).tolist(),
            }
            for pair in replay_pairs
        ]
        if [item["student_id"] for item in students] != [
            item["student_id"] for item in reference["students"]
        ]:
            raise ValueError("Current config does not reproduce the reference students.")
    selected_indices = (
        list(range(len(students)))
        if student_indices is None
        else [int(index) for index in student_indices]
    )
    if (
        not selected_indices
        or len(set(selected_indices)) != len(selected_indices)
        or min(selected_indices) < 0
        or max(selected_indices) >= len(students)
    ):
        raise ValueError("student_indices are invalid.")

    records = []
    candidate_records = []
    split_audits = []
    for student_index in selected_indices:
        student = students[student_index]
        student_id = int(student["student_id"])
        client = clients[student_id]
        train_dataset = client.train_loader.dataset
        logits_dataset = client.logits_loader.dataset
        if getattr(train_dataset, "indices", None) != getattr(
            logits_dataset, "indices", None
        ):
            raise ValueError("Train and deterministic views must share source indices.")
        source_indices = np.asarray(train_dataset.indices, dtype=np.int64)
        local_targets = bundle.train_targets[source_indices]
        adaptation_positions, selection_positions, certification_positions = (
            stratified_horizon_matched_positions(
                local_targets, probe_fraction, split_seed + student_id
            )
        )
        adaptation_loader = DataLoader(
            Subset(train_dataset, adaptation_positions),
            batch_size=int(config["training"]["batch_size"]),
            shuffle=True,
            generator=torch.Generator().manual_seed(split_seed + student_id),
            drop_last=False,
            num_workers=0,
        )
        selection_loader = DataLoader(
            Subset(logits_dataset, selection_positions),
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        certification_loader = DataLoader(
            Subset(logits_dataset, certification_positions),
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        snapshot = _snapshot_runtime(client)
        _restore_runtime(client, snapshot)
        adaptation_batches = _copy_first_batches(adaptation_loader, local_steps)
        selection_batches = _copy_batches(selection_loader)
        certification_batches = _copy_batches(certification_loader)
        _restore_runtime(client, snapshot)
        split_audits.append(
            {
                "student_index": student_index,
                "student_id": student_id,
                "adaptation_samples": len(adaptation_positions),
                "selection_samples": len(selection_positions),
                "certification_samples": len(certification_positions),
                "local_steps": local_steps,
            }
        )
        il_metrics = _virtual_five_step_metrics(
            client,
            snapshot,
            adaptation_batches,
            selection_batches,
            certification_batches,
            None,
            None,
            0.0,
            include_certification=True,
            include_test=True,
            carrier=carrier,
            temperature=temperature,
            student_reference_prototypes=(
                None
                if relational_results is None
                else relational_results[student_id].prototypes
            ),
            teacher_relation_validity=torch.zeros(
                (int(data_config["num_classes"]), int(data_config["num_classes"])),
                dtype=torch.bool,
            ),
        )
        emit(
            f"student={student_id} split={len(adaptation_positions)}/"
            f"{len(selection_positions)}/{len(certification_positions)}"
        )

        for weight in selected_lambdas:
            selected = _greedy_five_step_assignment(
                client,
                snapshot,
                adaptation_batches,
                selection_batches,
                certification_batches,
                cache,
                partition.class_present,
                partition.train_class_counts,
                weight,
                tolerance,
                il_metrics,
                carrier=carrier,
                temperature=temperature,
                knowledge=knowledge,
                knowledge_validity=knowledge_validity,
                student_reference_prototypes=(
                    None
                    if relational_results is None
                    else relational_results[student_id].prototypes
                ),
                certification_gate=certification_gate,
                teacher_mix=teacher_mix,
            )
            for candidate in selected["candidate_records"]:
                candidate_records.append(
                    {
                        "student_index": student_index,
                        "student_id": student_id,
                        "lambda": weight,
                        **candidate,
                    }
                )
            raw = selected["selected_metrics"]
            raw_test_loss_benefit = float(
                il_metrics["test"]["supervised_loss"]
                - raw["test"]["supervised_loss"]
            )
            raw_test_accuracy_benefit = float(
                raw["test"]["accuracy"] - il_metrics["test"]["accuracy"]
            )
            accepted = bool(selected["accepted"])
            records.append(
                {
                    "student_index": student_index,
                    "student_id": student_id,
                    "domain_group": int(student["domain_group"]),
                    "architecture": student["architecture"],
                    "local_classes": student["local_classes"],
                    "lambda": weight,
                    "local_steps": local_steps,
                    "proposed_assignment": selected["proposed_assignment"],
                    "committed_assignment": selected["committed_assignment"],
                    "proposed_assignment_weights": selected[
                        "teacher_component_weights"
                    ],
                    "committed_assignment_weights": (
                        selected["teacher_component_weights"] if accepted else {}
                    ),
                    "class_order": selected["class_order"],
                    "proposed_class_count": len(selected["proposed_assignment"]),
                    "committed_class_count": len(selected["committed_assignment"]),
                    "accepted": accepted,
                    "selection_benefit_vs_il": selected[
                        "selection_benefit_vs_il"
                    ],
                    "certification_benefit_vs_il": selected[
                        "certification_benefit_vs_il"
                    ],
                    "certification_accuracy_benefit_vs_il": selected[
                        "certification_accuracy_benefit_vs_il"
                    ],
                    "raw_test_loss_benefit_vs_il": raw_test_loss_benefit,
                    "raw_test_accuracy_benefit_vs_il": raw_test_accuracy_benefit,
                    "committed_test_loss_benefit_vs_il": (
                        raw_test_loss_benefit if accepted else 0.0
                    ),
                    "committed_test_accuracy_benefit_vs_il": (
                        raw_test_accuracy_benefit if accepted else 0.0
                    ),
                    "certification_test_loss_sign_agreement": (
                        _sign(selected["certification_benefit_vs_il"], tolerance)
                        == _sign(raw_test_loss_benefit, tolerance)
                    ),
                    "il_selection_loss": il_metrics["selection"][
                        "supervised_loss"
                    ],
                    "selected_selection_loss": raw["selection"][
                        "supervised_loss"
                    ],
                    "il_certification_loss": il_metrics["certification"][
                        "supervised_loss"
                    ],
                    "selected_certification_loss": raw["certification"][
                        "supervised_loss"
                    ],
                    "il_certification_accuracy": il_metrics["certification"][
                        "accuracy"
                    ],
                    "selected_certification_accuracy": raw["certification"][
                        "accuracy"
                    ],
                }
            )
            emit(
                f"student={student_id} lambda={weight:g} "
                f"accepted={int(accepted)} classes="
                f"{len(selected['proposed_assignment'])} complete"
            )

    return {
        "schema_version": 1,
        "warmup_checkpoint": str(checkpoint_path.resolve()),
        "warmup_checkpoint_sha256": checkpoint_sha,
        "reference_replay": str(reference_path.resolve()),
        "reference_replay_sha256": _sha256(reference_path),
        "lambdas": selected_lambdas,
        "probe_fraction": float(probe_fraction),
        "split_seed": int(split_seed),
        "local_steps": int(local_steps),
        "tolerance": float(tolerance),
        "carrier": carrier,
        "temperature": float(temperature),
        "certification_gate": certification_gate,
        "teacher_mix": teacher_mix,
        "selected_student_indices": selected_indices,
        "student_scope": "all_clients" if all_clients else "representative",
        "students": [students[index] for index in selected_indices],
        "split_audits": split_audits,
        "records": records,
        "candidate_records": candidate_records,
        "summaries": _aggregate(records),
    }


def merge_horizon_matched_selection_replays(
    paths: Sequence[str | Path],
) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two D006 shards are required.")
    shards = [json.loads(Path(path).read_text()) for path in paths]
    compatibility = (
        "schema_version",
        "warmup_checkpoint_sha256",
        "reference_replay_sha256",
        "lambdas",
        "probe_fraction",
        "split_seed",
        "local_steps",
        "tolerance",
    )
    reference = shards[0]
    reference_carrier = reference.get("carrier", "c0_raw_logits")
    reference_temperature = float(reference.get("temperature", 1.0))
    reference_gate = reference.get("certification_gate", "loss")
    reference_teacher_mix = reference.get("teacher_mix", "single")
    reference_scope = reference.get("student_scope", "representative")
    if any(
        any(shard[key] != reference[key] for key in compatibility)
        for shard in shards[1:]
    ):
        raise ValueError("D006 shards are incompatible.")
    if any(
        shard.get("carrier", "c0_raw_logits") != reference_carrier
        or float(shard.get("temperature", 1.0)) != reference_temperature
        or shard.get("certification_gate", "loss") != reference_gate
        or shard.get("teacher_mix", "single") != reference_teacher_mix
        for shard in shards[1:]
    ):
        raise ValueError("D006 shards use incompatible knowledge carriers.")
    if any(
        shard.get("student_scope", "representative") != reference_scope
        for shard in shards[1:]
    ):
        raise ValueError("D006 shards use incompatible student scopes.")
    seen = set()
    students = []
    split_audits = []
    records = []
    candidate_records = []
    for shard in shards:
        indices = [int(index) for index in shard["selected_student_indices"]]
        if any(index in seen for index in indices):
            raise ValueError("D006 shards overlap.")
        seen.update(indices)
        students.extend(zip(indices, shard["students"]))
        split_audits.extend(shard["split_audits"])
        records.extend(shard["records"])
        candidate_records.extend(shard["candidate_records"])
    students.sort(key=lambda item: item[0])
    split_audits.sort(key=lambda item: int(item["student_index"]))
    records.sort(key=lambda item: (int(item["student_index"]), float(item["lambda"])))
    candidate_records.sort(
        key=lambda item: (
            int(item["student_index"]),
            float(item["lambda"]),
            int(item["class_position"]),
            int(item["teacher_id"]),
        )
    )
    return {
        **{key: reference[key] for key in compatibility},
        "carrier": reference_carrier,
        "temperature": reference_temperature,
        "certification_gate": reference_gate,
        "teacher_mix": reference_teacher_mix,
        "warmup_checkpoint": reference["warmup_checkpoint"],
        "reference_replay": reference["reference_replay"],
        "selected_student_indices": [index for index, _ in students],
        "student_scope": reference_scope,
        "students": [student for _, student in students],
        "split_audits": split_audits,
        "records": records,
        "candidate_records": candidate_records,
        "summaries": _aggregate(records),
    }


def write_horizon_matched_selection_replay(
    result: Mapping[str, Any], output_dir: str | Path
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "horizon_matched_selection.json"
    csv_path = output / "horizon_matched_selection.csv"
    candidate_csv_path = output / "horizon_matched_candidates.csv"
    markdown_path = output / "horizon_matched_selection.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    records = [dict(record) for record in result["records"]]
    for record in records:
        for key in (
            "local_classes",
            "proposed_assignment",
            "committed_assignment",
            "proposed_assignment_weights",
            "committed_assignment_weights",
            "class_order",
        ):
            record[key] = json.dumps(record[key], sort_keys=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    candidates = [dict(record) for record in result["candidate_records"]]
    with candidate_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)

    lines = [
        "# Horizon-Matched Five-Step Teacher Selection",
        "",
        f"- Students: `{len(result['students'])}`",
        f"- Student scope: `{result.get('student_scope', 'representative')}`",
        f"- Lambdas: `{result['lambdas']}`",
        f"- Local steps: `{result['local_steps']}`",
        f"- Knowledge carrier: `{result.get('carrier', 'c0_raw_logits')}`",
        f"- Temperature: `{result.get('temperature', 1.0)}`",
        f"- Certification gate: `{result.get('certification_gate', 'loss')}`",
        f"- Teacher mix: `{result.get('teacher_mix', 'single')}`",
        f"- Split: `{1-result['probe_fraction']:.1f} adaptation / "
        "selection and certification halves of the probe pool`",
        f"- Checkpoint SHA-256: `{result['warmup_checkpoint_sha256']}`",
        f"- Reference replay SHA-256: `{result['reference_replay_sha256']}`",
        "",
        "## Aggregate Results",
        "",
        "| Lambda | Acceptance | Proposed classes | Committed classes | Selection benefit | Certification benefit | Raw test loss benefit | Raw test accuracy benefit | Committed test loss benefit | Committed test accuracy benefit | False acceptance |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in result["summaries"]:
        lines.append(
            f"| {summary['lambda']:.2f} | {summary['acceptance_rate']:.3f} | "
            f"{summary['mean_proposed_class_count']:.3f} | "
            f"{summary['mean_committed_class_count']:.3f} | "
            f"{summary['mean_selection_benefit_vs_il']:.6f} | "
            f"{summary['mean_certification_benefit_vs_il']:.6f} | "
            f"{summary['mean_raw_test_loss_benefit_vs_il']:.6f} | "
            f"{summary['mean_raw_test_accuracy_benefit_vs_il']:.6f} | "
            f"{summary['mean_committed_test_loss_benefit_vs_il']:.6f} | "
            f"{summary['mean_committed_test_accuracy_benefit_vs_il']:.6f} | "
            f"{summary['false_acceptance_rate']:.3f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "candidate_csv": str(candidate_csv_path),
        "markdown": str(markdown_path),
    }
