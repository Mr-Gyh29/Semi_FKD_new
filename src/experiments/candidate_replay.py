"""Frozen-state replay of every candidate teacher for selected student classes."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
from torch.nn import functional

from src.data.datasets import load_datasets
from src.data.partition import PartitionConfig, generate_mixed_partition
from src.distillation.logits_cache import LogitsCache
from src.distillation.losses import pfkd_loss
from src.federation.server import _build_clients, _runtime_device, _seed_runtime
from src.logging.checkpoint import load_checkpoint
from src.metrics.tracker import MetricsTracker


@dataclass(frozen=True)
class ReplayPair:
    student_id: int
    class_id: int
    domain_group: int
    architecture: str


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman_correlation(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    x_rank = _rankdata(np.asarray(x, dtype=float))
    y_rank = _rankdata(np.asarray(y, dtype=float))
    if np.std(x_rank) == 0 or np.std(y_rank) == 0:
        return float("nan")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _snapshot_runtime(client) -> dict[str, Any]:
    generator = getattr(client.train_loader, "generator", None)
    return {
        "model": copy.deepcopy(client.model.state_dict()),
        "optimizer": copy.deepcopy(client.optimizer.state_dict()),
        "loader_generator": None if generator is None else generator.get_state().clone(),
        "numpy_rng": copy.deepcopy(np.random.get_state()),
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None,
    }


def _restore_runtime(client, snapshot: Mapping[str, Any]) -> None:
    client.model.load_state_dict(snapshot["model"])
    client.optimizer.load_state_dict(snapshot["optimizer"])
    for state in client.optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(client.device)
    generator = getattr(client.train_loader, "generator", None)
    if snapshot["loader_generator"] is not None:
        if generator is None:
            raise ValueError("Replay snapshot requires a train-loader generator.")
        generator.set_state(snapshot["loader_generator"])
    np.random.set_state(snapshot["numpy_rng"])
    torch.set_rng_state(snapshot["torch_rng"])
    if torch.cuda.is_available() and snapshot["cuda_rng"] is not None:
        states = snapshot["cuda_rng"]
        if torch.cuda.device_count() == len(states):
            torch.cuda.set_rng_state_all(states)
        elif torch.cuda.device_count() == 1:
            torch.cuda.set_rng_state(states[0], device=0)
        else:
            raise ValueError("Replay CUDA topology differs from the snapshot.")


def _evaluate_detailed(client) -> dict[str, Any]:
    class_samples = np.zeros(client.num_classes, dtype=np.int64)
    class_correct = np.zeros(client.num_classes, dtype=np.int64)
    class_loss_sum = np.zeros(client.num_classes, dtype=np.float64)
    was_training = client.model.training
    client.model.eval()
    try:
        with torch.no_grad():
            for inputs, labels in client.test_loader:
                inputs = inputs.to(client.device)
                labels = torch.as_tensor(labels, device=client.device, dtype=torch.long)
                logits = client.model(inputs)
                targets = functional.one_hot(
                    labels, num_classes=client.num_classes
                ).to(logits.dtype)
                losses = (logits - targets).square().sum(dim=1)
                predictions = logits.argmax(dim=1)
                for class_id in labels.unique().tolist():
                    mask = labels == class_id
                    class_samples[class_id] += int(mask.sum())
                    class_correct[class_id] += int((predictions[mask] == labels[mask]).sum())
                    class_loss_sum[class_id] += float(losses[mask].sum())
    finally:
        client.model.train(was_training)
    if not class_samples.sum():
        raise ValueError("Replay evaluation loader is empty.")
    class_accuracy = np.divide(
        class_correct,
        class_samples,
        out=np.full(client.num_classes, np.nan),
        where=class_samples > 0,
    )
    class_loss = np.divide(
        class_loss_sum,
        class_samples,
        out=np.full(client.num_classes, np.nan),
        where=class_samples > 0,
    )
    return {
        "accuracy": float(class_correct.sum() / class_samples.sum()),
        "supervised_loss": float(class_loss_sum.sum() / class_samples.sum()),
        "class_accuracy": class_accuracy,
        "class_supervised_loss": class_loss,
        "class_samples": class_samples,
    }


def _train_one_epoch(
    client,
    teacher_logits: torch.Tensor | None,
    has_teacher: torch.Tensor | None,
    distillation_weight: float,
) -> dict[str, float]:
    client.model.train()
    supervised_sum = 0.0
    kd_sum = 0.0
    total_sum = 0.0
    grad_norm_sum = 0.0
    samples = 0
    steps = 0
    for inputs, labels in client.train_loader:
        inputs = inputs.to(client.device)
        labels = torch.as_tensor(labels, device=client.device, dtype=torch.long)
        client.optimizer.zero_grad()
        logits = client.model(inputs)
        components = pfkd_loss(
            logits,
            labels,
            teacher_logits,
            has_teacher,
            distillation_weight,
        )
        components.total.backward()
        grad_norm_sum += sum(
            float(parameter.grad.detach().square().sum())
            for parameter in client.model.parameters()
            if parameter.grad is not None
        )
        client.optimizer.step()
        batch_size = int(inputs.shape[0])
        supervised_sum += float(components.supervised.detach()) * batch_size
        kd_sum += float(components.kd.detach()) * batch_size
        total_sum += float(components.total.detach()) * batch_size
        samples += batch_size
        steps += 1
    if not samples or not steps:
        raise ValueError("Replay training loader is empty.")
    return {
        "train_supervised_loss": supervised_sum / samples,
        "train_kd_loss": kd_sum / samples,
        "train_total_loss": total_sum / samples,
        "mean_grad_norm_sq": grad_norm_sum / steps,
    }


def _select_pairs(
    class_present: np.ndarray,
    train_class_counts: np.ndarray,
    test_class_counts: np.ndarray,
    domains: np.ndarray,
    architectures: list[str],
    max_pairs: int,
) -> list[ReplayPair]:
    selected: list[ReplayPair] = []
    used_classes: set[int] = set()
    strata = sorted({(int(domains[k]), architectures[k]) for k in range(len(domains))})
    for domain_group, architecture in strata:
        candidates = [
            client_id
            for client_id in range(len(domains))
            if int(domains[client_id]) == domain_group
            and architectures[client_id] == architecture
        ]
        eligible_by_client = {}
        for student_id in candidates:
            class_options = []
            for class_id in np.flatnonzero(class_present[student_id]):
                peer_count = int(class_present[:, class_id].sum()) - 1
                test_count = int(test_class_counts[student_id, class_id])
                if peer_count > 0 and test_count > 0:
                    class_options.append(
                        (class_id in used_classes, -test_count, int(class_id))
                    )
            if class_options:
                eligible_by_client[student_id] = class_options
        if not eligible_by_client:
            continue
        totals = train_class_counts.sum(axis=1)
        median_total = float(np.median([totals[k] for k in eligible_by_client]))
        student_id = min(
            eligible_by_client,
            key=lambda client_id: (abs(totals[client_id] - median_total), client_id),
        )
        _, _, class_id = min(eligible_by_client[student_id])
        selected.append(
            ReplayPair(student_id, class_id, domain_group, architecture)
        )
        used_classes.add(class_id)
        if len(selected) >= max_pairs:
            break
    if not selected:
        raise ValueError("No eligible student-class replay pairs were found.")
    return selected


def _pair_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    score = [float(record["surrogate_score"]) for record in records]
    metrics = (
        "mean_grad_norm_sq",
        "loss_benefit_vs_supervised",
        "accuracy_benefit_vs_supervised",
        "class_loss_benefit_vs_supervised",
        "class_accuracy_benefit_vs_supervised",
    )
    correlations = {
        metric: spearman_correlation(score, [float(record[metric]) for record in records])
        for metric in metrics
    }
    selected = max(records, key=lambda record: (record["surrogate_score"], -record["teacher_id"]))
    summary = {
        "student_id": selected["student_id"],
        "class_id": selected["class_id"],
        "candidate_count": len(records),
        "surrogate_teacher_id": selected["teacher_id"],
        "spearman": correlations,
    }
    for metric in metrics[1:]:
        oracle = max(records, key=lambda record: (record[metric], -record["teacher_id"]))
        summary[f"oracle_{metric}_teacher_id"] = oracle["teacher_id"]
        summary[f"top1_regret_{metric}"] = float(oracle[metric] - selected[metric])
        summary[f"top1_hit_{metric}"] = bool(oracle["teacher_id"] == selected["teacher_id"])
    return summary


def run_candidate_replay(
    config: Mapping[str, Any],
    warmup_checkpoint: str | Path,
    *,
    max_pairs: int = 4,
    pair_indices: Optional[list[int]] = None,
    download: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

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
    resumed = load_checkpoint(
        warmup_checkpoint, clients, cache, tracker, architectures
    )
    if resumed.completed_rounds != 0:
        raise ValueError("Candidate replay requires a zero-round warm-up checkpoint.")

    all_pairs = _select_pairs(
        partition.class_present,
        partition.train_class_counts,
        partition.test_class_counts,
        partition.domain_groups,
        architectures,
        max_pairs,
    )
    if pair_indices is None:
        pairs = all_pairs
    else:
        if not pair_indices or len(set(pair_indices)) != len(pair_indices):
            raise ValueError("pair_indices must be a nonempty unique list.")
        if min(pair_indices) < 0 or max(pair_indices) >= len(all_pairs):
            raise ValueError("pair_indices fall outside the selected pair list.")
        pairs = [all_pairs[index] for index in pair_indices]
    emit(
        "selected_pairs="
        + ",".join(f"{pair.student_id}:{pair.class_id}" for pair in pairs)
    )
    weight = float(config["distillation"]["weight"])
    identity = torch.eye(int(data_config["num_classes"]), dtype=torch.float32)
    records = []
    baselines = []
    for pair_index, pair in enumerate(pairs):
        emit(
            f"pair={pair_index + 1}/{len(pairs)} student={pair.student_id} "
            f"class={pair.class_id} baseline=running"
        )
        client = clients[pair.student_id]
        snapshot = _snapshot_runtime(client)
        before = _evaluate_detailed(client)

        _restore_runtime(client, snapshot)
        baseline_train = _train_one_epoch(client, None, None, 0.0)
        baseline_after = _evaluate_detailed(client)
        baselines.append(
            {
                "pair_index": pair_index,
                "student_id": pair.student_id,
                "class_id": pair.class_id,
                "before_accuracy": before["accuracy"],
                "before_supervised_loss": before["supervised_loss"],
                "before_class_accuracy": float(before["class_accuracy"][pair.class_id]),
                "before_class_supervised_loss": float(
                    before["class_supervised_loss"][pair.class_id]
                ),
                "supervised_post_accuracy": baseline_after["accuracy"],
                "supervised_post_loss": baseline_after["supervised_loss"],
                "supervised_post_class_accuracy": float(
                    baseline_after["class_accuracy"][pair.class_id]
                ),
                "supervised_post_class_loss": float(
                    baseline_after["class_supervised_loss"][pair.class_id]
                ),
                **baseline_train,
            }
        )
        emit(
            f"pair={pair_index + 1}/{len(pairs)} student={pair.student_id} "
            f"class={pair.class_id} baseline=complete"
        )

        candidates = np.flatnonzero(partition.class_present[:, pair.class_id])
        candidates = candidates[candidates != pair.student_id]
        for candidate_index, teacher_id in enumerate(candidates.tolist()):
            _restore_runtime(client, snapshot)
            teachers = torch.zeros(
                (int(data_config["num_classes"]), int(data_config["num_classes"])),
                dtype=torch.float32,
                device=device,
            )
            teacher_mask = torch.zeros(
                int(data_config["num_classes"]), dtype=torch.bool, device=device
            )
            teachers[pair.class_id] = cache.logits[teacher_id, pair.class_id].to(device)
            teacher_mask[pair.class_id] = True
            train = _train_one_epoch(client, teachers, teacher_mask, weight)
            after = _evaluate_detailed(client)
            residual = (
                identity[pair.class_id]
                - resumed.prediction_cache[pair.student_id, pair.class_id]
                + weight
                * (
                    cache.logits[teacher_id, pair.class_id]
                    - cache.logits[pair.student_id, pair.class_id]
                )
            )
            records.append(
                {
                    "pair_index": pair_index,
                    "student_id": pair.student_id,
                    "class_id": pair.class_id,
                    "student_domain": pair.domain_group,
                    "student_architecture": pair.architecture,
                    "teacher_id": teacher_id,
                    "teacher_domain": int(partition.domain_groups[teacher_id]),
                    "teacher_architecture": architectures[teacher_id],
                    "same_domain": int(
                        partition.domain_groups[teacher_id] == pair.domain_group
                    ),
                    "same_architecture": int(
                        architectures[teacher_id] == pair.architecture
                    ),
                    "teacher_class_samples": int(
                        partition.train_class_counts[teacher_id, pair.class_id]
                    ),
                    "surrogate_score": float(residual.square().sum()),
                    **train,
                    "post_accuracy": after["accuracy"],
                    "post_supervised_loss": after["supervised_loss"],
                    "post_class_accuracy": float(after["class_accuracy"][pair.class_id]),
                    "post_class_supervised_loss": float(
                        after["class_supervised_loss"][pair.class_id]
                    ),
                    "loss_benefit_vs_supervised": float(
                        baseline_after["supervised_loss"] - after["supervised_loss"]
                    ),
                    "accuracy_benefit_vs_supervised": float(
                        after["accuracy"] - baseline_after["accuracy"]
                    ),
                    "class_loss_benefit_vs_supervised": float(
                        baseline_after["class_supervised_loss"][pair.class_id]
                        - after["class_supervised_loss"][pair.class_id]
                    ),
                    "class_accuracy_benefit_vs_supervised": float(
                        after["class_accuracy"][pair.class_id]
                        - baseline_after["class_accuracy"][pair.class_id]
                    ),
                }
            )
            emit(
                f"pair={pair_index + 1}/{len(pairs)} candidate="
                f"{candidate_index + 1}/{len(candidates)} teacher={teacher_id} complete"
            )

    pair_summaries = []
    for pair_index in range(len(pairs)):
        pair_summaries.append(
            _pair_summary(
                [record for record in records if record["pair_index"] == pair_index]
            )
        )
    correlation_keys = list(pair_summaries[0]["spearman"])
    aggregate_spearman = {
        key: float(np.nanmean([item["spearman"][key] for item in pair_summaries]))
        for key in correlation_keys
    }
    hit_keys = [key for key in pair_summaries[0] if key.startswith("top1_hit_")]
    top1_hit_rate = {
        key[len("top1_hit_") :]: float(
            np.mean([item[key] for item in pair_summaries])
        )
        for key in hit_keys
    }
    return {
        "warmup_checkpoint": str(Path(warmup_checkpoint).resolve()),
        "distillation_weight": weight,
        "pair_count": len(pairs),
        "selected_pair_indices": (
            list(range(len(all_pairs))) if pair_indices is None else pair_indices
        ),
        "candidate_replay_count": len(records),
        "pairs": [pair.__dict__ for pair in pairs],
        "baselines": baselines,
        "candidate_records": records,
        "pair_summaries": pair_summaries,
        "aggregate_spearman": aggregate_spearman,
        "top1_hit_rate": top1_hit_rate,
    }


def write_candidate_replay(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "candidate_replay.json"
    csv_path = output / "candidate_replay.csv"
    markdown_path = output / "candidate_replay.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    records = list(result["candidate_records"])
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# Frozen-State Candidate Replay",
        "",
        f"- Pairs: `{result['pair_count']}`",
        f"- Candidate updates: `{result['candidate_replay_count']}`",
        f"- Lambda: `{result['distillation_weight']}`",
        "",
        "## Aggregate Spearman Correlation",
        "",
    ]
    for key, value in result["aggregate_spearman"].items():
        lines.append(f"- `{key}`: `{value:.6f}`")
    lines.extend(["", "## Surrogate Top-1 Hit Rate", ""])
    for key, value in result["top1_hit_rate"].items():
        lines.append(f"- `{key}`: `{value:.3f}`")
    lines.extend(
        [
            "",
            "## Pair Details",
            "",
            "| Student | Class | Candidates | Surrogate teacher | rho(loss) | rho(acc) | rho(class loss) | rho(class acc) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in result["pair_summaries"]:
        rho = item["spearman"]
        lines.append(
            f"| {item['student_id']} | {item['class_id']} | {item['candidate_count']} | "
            f"{item['surrogate_teacher_id']} | {rho['loss_benefit_vs_supervised']:.3f} | "
            f"{rho['accuracy_benefit_vs_supervised']:.3f} | "
            f"{rho['class_loss_benefit_vs_supervised']:.3f} | "
            f"{rho['class_accuracy_benefit_vs_supervised']:.3f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(markdown_path)}


def merge_candidate_replays(paths: list[str | Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two replay shards are required for merging.")
    shards = [json.loads(Path(path).read_text()) for path in paths]
    checkpoints = {shard["warmup_checkpoint"] for shard in shards}
    weights = {float(shard["distillation_weight"]) for shard in shards}
    if len(checkpoints) != 1 or len(weights) != 1:
        raise ValueError("Replay shards use incompatible checkpoints or lambda values.")

    entries = []
    seen_indices = set()
    for shard in shards:
        original_indices = shard["selected_pair_indices"]
        if len(original_indices) != len(shard["pairs"]):
            raise ValueError("Replay shard pair metadata is inconsistent.")
        for local_index, original_index in enumerate(original_indices):
            if original_index in seen_indices:
                raise ValueError("Replay shards contain overlapping pair indices.")
            seen_indices.add(original_index)
            baseline = next(
                item for item in shard["baselines"] if item["pair_index"] == local_index
            )
            records = [
                item
                for item in shard["candidate_records"]
                if item["pair_index"] == local_index
            ]
            entries.append(
                (original_index, shard["pairs"][local_index], baseline, records)
            )
    entries.sort(key=lambda item: item[0])

    pairs = []
    baselines = []
    records = []
    pair_summaries = []
    for merged_index, (_, pair, baseline, pair_records) in enumerate(entries):
        pairs.append(pair)
        baseline = dict(baseline)
        baseline["pair_index"] = merged_index
        baselines.append(baseline)
        normalized_records = []
        for record in pair_records:
            record = dict(record)
            record["pair_index"] = merged_index
            records.append(record)
            normalized_records.append(record)
        pair_summaries.append(_pair_summary(normalized_records))

    correlation_keys = list(pair_summaries[0]["spearman"])
    aggregate_spearman = {
        key: float(np.nanmean([item["spearman"][key] for item in pair_summaries]))
        for key in correlation_keys
    }
    hit_keys = [key for key in pair_summaries[0] if key.startswith("top1_hit_")]
    top1_hit_rate = {
        key[len("top1_hit_") :]: float(
            np.mean([item[key] for item in pair_summaries])
        )
        for key in hit_keys
    }
    return {
        "warmup_checkpoint": next(iter(checkpoints)),
        "distillation_weight": next(iter(weights)),
        "pair_count": len(pairs),
        "candidate_replay_count": len(records),
        "selected_pair_indices": [item[0] for item in entries],
        "pairs": pairs,
        "baselines": baselines,
        "candidate_records": records,
        "pair_summaries": pair_summaries,
        "aggregate_spearman": aggregate_spearman,
        "top1_hit_rate": top1_hit_rate,
    }
