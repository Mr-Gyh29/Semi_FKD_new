"""IID and non-IID client splits from Wang et al. Section V-A3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WangClientSplit:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    class_counts: np.ndarray


def _targets_array(targets: Sequence[int]) -> np.ndarray:
    values = np.asarray(targets, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("targets must be a nonempty one-dimensional sequence.")
    if int(values.min()) < 0:
        raise ValueError("targets cannot contain negative classes.")
    return values


def _make_split(
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
    targets: np.ndarray,
    num_classes: int,
) -> WangClientSplit:
    train = np.asarray(train_indices, dtype=np.int64)
    validation = np.asarray(validation_indices, dtype=np.int64)
    if np.intersect1d(train, validation).size:
        raise ValueError("A client's train and validation indices must be disjoint.")
    combined = np.concatenate((train, validation))
    counts = np.bincount(targets[combined], minlength=num_classes)
    return WangClientSplit(train, validation, counts.astype(np.int64))


def partition_iid(
    targets: Sequence[int],
    *,
    num_clients: int = 50,
    samples_per_client: int = 200,
    train_samples_per_client: int = 100,
    seed: int = 0,
    disjoint_across_clients: bool = True,
) -> list[WangClientSplit]:
    values = _targets_array(targets)
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")
    if not 0 < train_samples_per_client < samples_per_client:
        raise ValueError("train samples must be between zero and total samples.")
    required = num_clients * samples_per_client
    if disjoint_across_clients and required > values.size:
        raise ValueError("Not enough samples for a disjoint IID allocation.")

    rng = np.random.default_rng(seed)
    if disjoint_across_clients:
        selected = rng.permutation(values.size)[:required].reshape(
            num_clients, samples_per_client
        )
    else:
        selected = np.stack(
            [
                rng.choice(values.size, size=samples_per_client, replace=False)
                for _ in range(num_clients)
            ]
        )

    num_classes = int(values.max()) + 1
    splits = []
    for indices in selected:
        indices = rng.permutation(indices)
        splits.append(
            _make_split(
                indices[:train_samples_per_client],
                indices[train_samples_per_client:],
                values,
                num_classes,
            )
        )
    return splits


def partition_non_iid(
    targets: Sequence[int],
    *,
    num_clients: int = 50,
    min_classes: int = 1,
    max_classes: int = 10,
    min_samples_per_class: int = 10,
    max_samples_per_class: int = 100,
    seed: int = 0,
    disjoint_across_clients: bool = True,
) -> list[WangClientSplit]:
    values = _targets_array(targets)
    num_classes = int(values.max()) + 1
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")
    if not 1 <= min_classes <= max_classes <= num_classes:
        raise ValueError("Invalid local class-count range.")
    if not 2 <= min_samples_per_class <= max_samples_per_class:
        raise ValueError("Each selected class needs at least two samples.")

    rng = np.random.default_rng(seed)
    pools = {
        class_id: rng.permutation(np.flatnonzero(values == class_id)).tolist()
        for class_id in range(num_classes)
    }
    offsets = {class_id: 0 for class_id in range(num_classes)}
    splits = []

    for _ in range(num_clients):
        local_class_count = int(rng.integers(min_classes, max_classes + 1))
        local_classes = rng.choice(
            num_classes, size=local_class_count, replace=False
        )
        train_indices = []
        validation_indices = []
        for class_id_value in local_classes:
            class_id = int(class_id_value)
            count = int(
                rng.integers(min_samples_per_class, max_samples_per_class + 1)
            )
            if disjoint_across_clients:
                start = offsets[class_id]
                stop = start + count
                if stop > len(pools[class_id]):
                    raise ValueError(
                        f"Class {class_id} is exhausted by the non-IID allocation."
                    )
                chosen = np.asarray(pools[class_id][start:stop], dtype=np.int64)
                offsets[class_id] = stop
            else:
                chosen = rng.choice(pools[class_id], size=count, replace=False)
            chosen = rng.permutation(chosen)
            train_count = count // 2
            train_indices.extend(chosen[:train_count].tolist())
            validation_indices.extend(chosen[train_count:].tolist())

        rng.shuffle(train_indices)
        rng.shuffle(validation_indices)
        splits.append(
            _make_split(
                train_indices,
                validation_indices,
                values,
                num_classes,
            )
        )
    return splits
