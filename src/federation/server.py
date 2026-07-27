"""M6 synchronous end-to-end PFKD experiment state machine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.datasets import DatasetBundle, build_client_dataset, load_datasets
from src.data.partition import PartitionConfig, PartitionResult, generate_mixed_partition
from src.distillation.convergence_value import compute_xi_proxy
from src.distillation.logits_cache import LogitsCache, LogitsCacheSnapshot
from src.metrics.classification import aggregate_local_evaluations
from src.logging.checkpoint import load_checkpoint, save_checkpoint
from src.metrics.tracker import MetricsTracker
from src.models.registry import build_client_models
from src.resource_allocation.base import ResourceProblem
from src.resource_allocation.registry import build_resource_strategy
from src.teacher_selection.base import TeacherSelectionState
from src.teacher_selection.registry import build_teacher_strategy
from src.wireless.channel import NormalizedRayleighChannel
from src.wireless.computation import generate_computation_profile
from src.wireless.latency import realize_resource_outcome
from src.wireless.payload import compute_logit_payload_bits

from .client import LocalClient, model_state_digest
from .coordinator import commit_successful_logits, execute_successful_updates


@dataclass(frozen=True)
class ExperimentRunResult:
    partition: PartitionResult
    final_cache: LogitsCacheSnapshot
    round_records: list[dict[str, Any]]
    client_records: list[dict[str, Any]]


def _runtime_device(config: Mapping[str, Any]) -> torch.device:
    requested = str(config["runtime"]["device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device=cuda but CUDA is unavailable.")
    return torch.device(requested)


def _seed_runtime(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _solver_diagnostics(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep solver diagnostics JSON-safe while excluding vector-valued results."""

    keys = (
        "solver",
        "solver_status",
        "solver_used",
        "is_optimal",
        "converged",
        "objective",
        "upper_bound",
        "relative_gap",
        "nodes_explored",
        "nodes_pruned",
        "elapsed_s",
        "iterations",
        "unused_bandwidth",
    )
    diagnostics = {key: metadata[key] for key in keys if key in metadata}
    diagnostics["iteration_trace"] = metadata.get("iteration_trace", [])
    return diagnostics


def _build_clients(
    config: Mapping[str, Any],
    bundle: DatasetBundle,
    partition: PartitionResult,
    device: torch.device,
) -> tuple[list[LocalClient], list[str]]:
    data_config = config["data"]
    models, architectures = build_client_models(
        data_config["num_clients"],
        config["models"]["architectures"],
        data_config["num_classes"],
        config["randomness"]["seed_model"],
        config["models"]["assignment"],
    )
    clients = []
    for client_id, model in enumerate(models):
        domain_group = int(partition.domain_groups[client_id])
        common = {
            "domain_group": domain_group,
            "domain_specs": data_config["domain_transforms"],
            "seed_data": config["randomness"]["seed_data"],
        }
        train_dataset = build_client_dataset(
            bundle.train,
            partition.train_indices[client_id],
            train=True,
            **common,
        )
        logits_dataset = build_client_dataset(
            bundle.train,
            partition.train_indices[client_id],
            train=False,
            **common,
        )
        test_dataset = build_client_dataset(
            bundle.test,
            partition.test_indices[client_id],
            train=False,
            **common,
        )
        generator = torch.Generator().manual_seed(
            int(config["randomness"]["seed_data"]) + client_id
        )
        batch_size = int(config["training"]["batch_size"])
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
            num_workers=0,
        )
        logits_loader = DataLoader(
            logits_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )
        clients.append(
            LocalClient(
                client_id,
                model,
                train_loader,
                logits_loader,
                test_loader,
                data_config["num_classes"],
                config["training"],
                device=device,
            )
        )
    return clients, architectures


def _initialize_cache(
    config: Mapping[str, Any],
    clients: list[LocalClient],
    expected_present: torch.Tensor,
) -> tuple[LogitsCache, torch.Tensor]:
    if int(config["training"]["warmup_rounds"]) < 1:
        raise ValueError("M6 requires at least one local warm-up round.")
    latest_results = None
    for warmup_step in range(int(config["training"]["warmup_rounds"])):
        latest_results = [
            client.train_warmup_step(warmup_step) for client in clients
        ]
    if latest_results is None:  # pragma: no cover - guarded above
        raise RuntimeError("Warm-up did not produce initial client logits.")

    cache = LogitsCache(
        len(clients), int(config["data"]["num_classes"]), expected_present
    )
    uploads = {
        client_id: result.classwise_logits.to_sparse_upload(client_id, -1)
        for client_id, result in enumerate(latest_results)
    }
    all_clients = torch.ones(len(clients), dtype=torch.bool)
    cache.apply_sparse_round(
        -1,
        uploads,
        scheduled=all_clients,
        success=all_clients,
    )
    cache.assert_fully_initialized()
    predictions = torch.stack(
        [result.classwise_predictions for result in latest_results]
    )
    return cache, predictions


def _worst_fraction_accuracy(evaluations, fraction: float) -> float:
    if not 0 < fraction <= 1:
        raise ValueError("worst_client_fraction must lie in (0, 1].")
    count = max(1, int(np.ceil(len(evaluations) * fraction)))
    return float(np.mean(sorted(result.accuracy for result in evaluations)[:count]))


def run_synchronous_experiment(
    config: Mapping[str, Any],
    *,
    run_dir: Optional[str | Path] = None,
    dataset_bundle: Optional[DatasetBundle] = None,
    download: bool = False,
    resume: bool = False,
    warmup_checkpoint: Optional[str | Path] = None,
) -> ExperimentRunResult:
    """Run warm-up followed by synchronous PFKD communication rounds."""

    if len(config["experiment"]["seeds"]) != 1:
        raise ValueError("One executable run must contain exactly one experiment seed.")

    seed = int(config["experiment"]["seeds"][0])
    _seed_runtime(seed)
    device = _runtime_device(config)
    data_config = config["data"]
    bundle = dataset_bundle or load_datasets(
        data_config["dataset"],
        data_config["root"],
        download=download,
        debug_subset=bool(data_config["debug_subset"]),
        debug_train_samples=int(data_config["debug_train_samples"]),
        debug_test_samples=int(data_config["debug_test_samples"]),
        seed_data=int(config["randomness"]["seed_data"]),
    )
    if bundle.num_classes != int(data_config["num_classes"]):
        raise ValueError("Dataset and configured class counts do not match.")
    partition = generate_mixed_partition(
        bundle.train_targets,
        bundle.test_targets,
        PartitionConfig.from_mapping(
            data_config, int(config["randomness"]["seed_data"])
        ),
    )
    clients, architectures = _build_clients(config, bundle, partition, device)
    expected_present = torch.as_tensor(partition.class_present, dtype=torch.bool)
    tracker = MetricsTracker()
    if run_dir is not None:
        output = Path(run_dir)
        partition.save(output / "partition.json")
        (output / "architecture_mapping.json").write_text(
            json.dumps(
                {
                    "seed_model": int(config["randomness"]["seed_model"]),
                    "client_architectures": {
                        str(client_id): architecture
                        for client_id, architecture in enumerate(architectures)
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    if resume:
        if run_dir is None:
            raise ValueError("resume=True requires run_dir.")
        cache = LogitsCache(
            len(clients), int(data_config["num_classes"]), expected_present
        )
        resumed = load_checkpoint(
            Path(run_dir) / "checkpoint_last.pt",
            clients,
            cache,
            tracker,
            architectures,
        )
        prediction_cache = resumed.prediction_cache
        start_round = resumed.completed_rounds
    else:
        warmup_path = Path(warmup_checkpoint) if warmup_checkpoint else None
        if warmup_path is not None and warmup_path.name != "checkpoint_last.pt":
            raise ValueError("warmup_checkpoint must end with checkpoint_last.pt.")
        if warmup_path is not None and warmup_path.exists():
            cache = LogitsCache(
                len(clients), int(data_config["num_classes"]), expected_present
            )
            warmed = load_checkpoint(
                warmup_path,
                clients,
                cache,
                tracker,
                architectures,
            )
            if warmed.completed_rounds != 0 or tracker.round_records:
                raise ValueError("Warm-up checkpoint must not contain PFKD rounds.")
            prediction_cache = warmed.prediction_cache
        else:
            cache, prediction_cache = _initialize_cache(
                config, clients, expected_present
            )
            if warmup_path is not None:
                save_checkpoint(
                    warmup_path.parent,
                    clients,
                    cache,
                    prediction_cache,
                    tracker,
                    0,
                    architectures,
                )
        start_round = 0

    teacher_strategy = build_teacher_strategy(config)
    resource_strategy = build_resource_strategy(config)
    computation = generate_computation_profile(
        architectures,
        config["computation"],
        int(config["randomness"]["seed_channel"]),
    )
    payload = compute_logit_payload_bits(
        partition.class_present,
        int(data_config["num_classes"]),
        int(config["distillation"]["quantization_bits"]),
        int(config["distillation"]["protocol_overhead_bits"]),
    )
    channel = NormalizedRayleighChannel(
        int(data_config["num_clients"]),
        config["wireless"]["average_channel_gain_range"],
        int(config["randomness"]["seed_channel"]),
    )
    configured_weight = float(config["distillation"]["weight"])
    effective_weight = (
        0.0
        if config["teacher_selection"]["method"] == "independent_local"
        else configured_weight
    )

    total_rounds = int(config["training"]["rounds"])
    if start_round > total_rounds:
        raise ValueError("Checkpoint has more completed rounds than configured training.rounds.")
    checkpoint_interval = int(config["logging"]["checkpoint_interval"])
    for round_idx in range(start_round, total_rounds):
        state = TeacherSelectionState.from_cache(
            cache.snapshot(),
            round_idx=round_idx,
            distillation_weight=effective_weight,
            classwise_predictions=prediction_cache,
            class_counts=torch.as_tensor(partition.train_class_counts),
        )
        assignment = teacher_strategy.select(state)
        xi_result = compute_xi_proxy(
            state,
            assignment,
            prediction_source=config["teacher_selection"]["prediction_source"],
        )
        xi_proxy = xi_result.xi_proxy.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(xi_proxy).all() or np.any(xi_proxy < 0):
            raise RuntimeError("M6 produced invalid xi_proxy before scheduling.")

        configured_local_steps = config["training"].get("local_steps")
        if configured_local_steps is None:
            resource_num_samples = partition.train_samples_per_client
            resource_local_epochs = int(config["training"]["local_epochs"])
        else:
            resource_num_samples = np.minimum(
                partition.train_samples_per_client,
                int(configured_local_steps) * int(config["training"]["batch_size"]),
            )
            resource_local_epochs = 1
        problem = ResourceProblem(
            num_samples=resource_num_samples,
            cycles_per_sample=computation.cycles_per_sample,
            cpu_frequency_hz=computation.cpu_frequency_hz,
            logit_payload_bits=payload,
            utility=xi_proxy,
            candidate_mask=np.ones(len(clients), dtype=bool),
            local_epochs=resource_local_epochs,
            total_bandwidth_hz=float(config["wireless"]["total_bandwidth_hz"]),
            latency_threshold_s=float(config["wireless"]["latency_threshold_s"]),
            normalized_transmit_power=float(
                config["wireless"]["normalized_transmit_power"]
            ),
            normalized_noise_variance=float(
                config["wireless"]["normalized_noise_variance"]
            ),
            downlink_latency_s=float(config["wireless"]["downlink_latency_s"]),
        )
        if config["wireless"]["csi_mode"] == "instantaneous":
            realized_csi = channel.sample_round(round_idx)
            allocation_csi = realized_csi
            average_for_outcome = None
        else:
            allocation_csi = channel.statistical_csi()
            decision_preview = resource_strategy.allocate(
                problem, allocation_csi, round_idx
            )
            realized_csi = channel.sample_round(round_idx)
            average_for_outcome = allocation_csi.average_channel_gain
        if config["wireless"]["csi_mode"] == "instantaneous":
            decision = resource_strategy.allocate(problem, allocation_csi, round_idx)
        else:
            decision = decision_preview
        outcome = realize_resource_outcome(
            problem,
            decision,
            realized_csi.channel_gain,
            average_channel_gain=average_for_outcome,
        )

        before_digests = [model_state_digest(client.model) for client in clients]
        updates = execute_successful_updates(
            {client.client_id: client for client in clients},
            outcome,
            lambda client_id, client: client.train_one_round(
                round_idx,
                assignment.teacher_logits[client_id],
                assignment.has_teacher[client_id],
                effective_weight,
            ),
        )
        for client_id, client in enumerate(clients):
            if not outcome.success[client_id] and (
                model_state_digest(client.model) != before_digests[client_id]
            ):
                raise RuntimeError("A failed client model changed during the round.")
        commit_successful_logits(cache, round_idx, updates, outcome)
        for client_id, result in updates.items():
            prediction_cache[client_id] = result.classwise_predictions

        evaluations = [client.evaluate() for client in clients]
        aggregate = aggregate_local_evaluations(evaluations)
        success_mask = np.asarray(outcome.success, dtype=bool)
        scheduled_mask = np.asarray(decision.scheduled, dtype=bool)
        success_probability = np.asarray(
            decision.metadata.get(
                "success_probability", np.zeros(problem.num_clients)
            ),
            dtype=np.float64,
        )
        round_metrics = {
            "round_idx": round_idx,
            "avg_local_acc": aggregate["avg_local_accuracy"],
            "avg_local_supervised_loss": aggregate["avg_local_supervised_loss"],
            "sample_weighted_accuracy": aggregate["sample_weighted_accuracy"],
            "worst20_avg_local_acc": _worst_fraction_accuracy(
                evaluations, float(config["evaluation"]["worst_client_fraction"])
            ),
            "xi_proxy_sum": float(xi_proxy.sum()),
            "utility_ins": float(xi_proxy[scheduled_mask].sum()),
            "utility_sta": float(np.dot(xi_proxy, success_probability)),
            "utility_realized": float(xi_proxy[success_mask].sum()),
            "total_allocated_bandwidth": float(decision.bandwidth_ratio.sum()),
            "num_scheduled": int(scheduled_mask.sum()),
            "num_successful": int(success_mask.sum()),
            "mean_train_supervised_loss": float(
                np.mean([result.supervised_loss for result in updates.values()])
                if updates else 0.0
            ),
            "mean_train_kd_loss": float(
                np.mean([result.kd_loss for result in updates.values()])
                if updates else 0.0
            ),
        }
        client_metrics = []
        for client_id, evaluation in enumerate(evaluations):
            update = updates.get(client_id)
            client_metrics.append(
                {
                    "round_idx": round_idx,
                    "client_id": client_id,
                    "local_accuracy": evaluation.accuracy,
                    "local_supervised_loss": evaluation.supervised_loss,
                    "xi_proxy": float(xi_proxy[client_id]),
                    "scheduled": int(scheduled_mask[client_id]),
                    "success": int(success_mask[client_id]),
                    "bandwidth_ratio": float(decision.bandwidth_ratio[client_id]),
                    "compute_s": float(outcome.compute_s[client_id]),
                    "transmit_s": float(outcome.transmit_s[client_id]),
                    "total_s": float(outcome.total_s[client_id]),
                    "train_total_loss": update.total_loss if update else 0.0,
                    "update_applied": int(update is not None),
                }
            )
        tracker.record_round(
            round_metrics,
            client_metrics,
            {
                "teacher_weights": assignment.teacher_weights.cpu().numpy(),
                "teacher_logits": assignment.teacher_logits.cpu().numpy(),
                "has_teacher": assignment.has_teacher.cpu().numpy(),
                "xi_proxy": xi_proxy,
            },
            {
                "channel_gain": realized_csi.channel_gain,
                "average_channel_gain": realized_csi.average_channel_gain,
                "bandwidth_ratio": decision.bandwidth_ratio,
                "scheduled": scheduled_mask,
                "success": success_mask,
                "success_probability": success_probability,
                "compute_s": outcome.compute_s,
                "transmit_s": outcome.transmit_s,
                "total_s": outcome.total_s,
                "solver_status": np.asarray(
                    str(decision.metadata.get("solver_status", "not_applicable"))
                ),
                "solver_objective": np.asarray(
                    float(decision.metadata.get("objective", 0.0))
                ),
                "solver_diagnostics_json": np.asarray(
                    json.dumps(
                        _solver_diagnostics(decision.metadata),
                        sort_keys=True,
                    )
                ),
            },
        )

        completed_rounds = round_idx + 1
        if (
            run_dir is not None
            and bool(config["logging"]["save_checkpoints"])
            and completed_rounds % checkpoint_interval == 0
        ):
            tracker.write(run_dir)
            save_checkpoint(
                run_dir,
                clients,
                cache,
                prediction_cache,
                tracker,
                completed_rounds,
                architectures,
            )

    if run_dir is not None:
        tracker.write(run_dir)
        if bool(config["logging"]["save_checkpoints"]):
            save_checkpoint(
                run_dir,
                clients,
                cache,
                prediction_cache,
                tracker,
                len(tracker.round_records),
                architectures,
            )
    return ExperimentRunResult(
        partition=partition,
        final_cache=cache.snapshot(),
        round_records=tracker.round_records,
        client_records=tracker.client_records,
    )
