"""Deterministic mixed label/domain/quantity client partitioning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PartitionConfig:
    num_clients: int
    num_classes: int
    alpha_label: float
    alpha_quantity: float
    clients_per_class: int
    clients_per_class_per_domain: tuple[int, ...]
    classes_per_client_range: tuple[int, int]
    clients_per_domain_group: tuple[int, ...]
    min_train_samples_per_client: int
    min_test_samples_per_client: int
    seed_data: int
    min_active_class_fraction: float = 0.0
    max_dominant_class_fraction: float = 1.0
    max_label_projection_strength: float = 1.0
    max_attempts: int = 1000

    @classmethod
    def from_mapping(
        cls,
        data_config: Mapping[str, Any],
        seed_data: int,
    ) -> "PartitionConfig":
        return cls(
            num_clients=int(data_config["num_clients"]),
            num_classes=int(data_config["num_classes"]),
            alpha_label=float(data_config["alpha_label"]),
            alpha_quantity=float(data_config["alpha_quantity"]),
            clients_per_class=int(data_config["clients_per_class"]),
            clients_per_class_per_domain=tuple(
                int(value) for value in data_config["clients_per_class_per_domain"]
            ),
            classes_per_client_range=tuple(
                int(value) for value in data_config["classes_per_client_range"]
            ),
            clients_per_domain_group=tuple(
                int(value) for value in data_config["clients_per_domain_group"]
            ),
            min_train_samples_per_client=int(
                data_config["min_train_samples_per_client"]
            ),
            min_test_samples_per_client=int(
                data_config["min_test_samples_per_client"]
            ),
            seed_data=int(seed_data),
            min_active_class_fraction=float(
                data_config.get("min_active_class_fraction", 0.0)
            ),
            max_dominant_class_fraction=float(
                data_config.get("max_dominant_class_fraction", 1.0)
            ),
            max_label_projection_strength=float(
                data_config.get("max_label_projection_strength", 1.0)
            ),
            max_attempts=int(data_config.get("partition_max_attempts", 1000)),
        )


@dataclass
class PartitionResult:
    train_indices: dict[int, np.ndarray]
    test_indices: dict[int, np.ndarray]
    domain_groups: np.ndarray
    quantity_shares: np.ndarray
    class_support: dict[int, np.ndarray]
    train_class_counts: np.ndarray
    test_class_counts: np.ndarray
    class_present: np.ndarray
    seed_data: int
    label_projection_strength: float = 0.0

    @property
    def train_samples_per_client(self) -> np.ndarray:
        return self.train_class_counts.sum(axis=1)

    @property
    def test_samples_per_client(self) -> np.ndarray:
        return self.test_class_counts.sum(axis=1)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "train_indices": {
                str(client): indices.tolist()
                for client, indices in self.train_indices.items()
            },
            "test_indices": {
                str(client): indices.tolist()
                for client, indices in self.test_indices.items()
            },
            "domain_groups": self.domain_groups.tolist(),
            "quantity_shares": self.quantity_shares.tolist(),
            "class_support": {
                str(class_id): clients.tolist()
                for class_id, clients in self.class_support.items()
            },
            "train_class_counts": self.train_class_counts.tolist(),
            "test_class_counts": self.test_class_counts.tolist(),
            "class_present": self.class_present.astype(int).tolist(),
            "seed_data": self.seed_data,
            "label_projection_strength": self.label_projection_strength,
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_serializable(), handle, sort_keys=True)


def _validate_config(config: PartitionConfig, train_size: int, test_size: int) -> None:
    if config.num_clients < 2 or config.num_classes < 1:
        raise ValueError("Partition requires at least two clients and one class.")
    if config.alpha_label <= 0 or config.alpha_quantity <= 0:
        raise ValueError("Dirichlet concentration parameters must be positive.")
    if not 0 <= config.min_active_class_fraction < 1:
        raise ValueError("min_active_class_fraction must lie in [0, 1).")
    if not 0 < config.max_dominant_class_fraction <= 1:
        raise ValueError("max_dominant_class_fraction must lie in (0, 1].")
    if config.min_active_class_fraction > config.max_dominant_class_fraction:
        raise ValueError("Minimum active-class fraction exceeds dominant-class cap.")
    if not 0 <= config.max_label_projection_strength <= 1:
        raise ValueError("max_label_projection_strength must lie in [0, 1].")
    if sum(config.clients_per_domain_group) != config.num_clients:
        raise ValueError("Domain group sizes must sum to num_clients.")
    if len(config.clients_per_class_per_domain) != len(
        config.clients_per_domain_group
    ):
        raise ValueError("Each domain group requires one class-support quota.")
    if sum(config.clients_per_class_per_domain) != config.clients_per_class:
        raise ValueError("Per-domain support quotas must sum to clients_per_class.")
    if any(
        quota > size
        for quota, size in zip(
            config.clients_per_class_per_domain,
            config.clients_per_domain_group,
        )
    ):
        raise ValueError("A class-support quota exceeds its domain group size.")
    min_classes, max_classes = config.classes_per_client_range
    memberships = config.num_classes * config.clients_per_class
    if not (
        config.num_clients * min_classes
        <= memberships
        <= config.num_clients * max_classes
    ):
        raise ValueError("Class-support constraints are globally infeasible.")
    for group_size, quota in zip(
        config.clients_per_domain_group,
        config.clients_per_class_per_domain,
    ):
        group_memberships = config.num_classes * quota
        if not (
            group_size * min_classes
            <= group_memberships
            <= group_size * max_classes
        ):
            raise ValueError(
                "Class-support constraints are infeasible within a domain group."
            )
    if config.num_clients * config.min_train_samples_per_client > train_size:
        raise ValueError("Minimum train-sample constraint exceeds dataset size.")
    if config.num_clients * config.min_test_samples_per_client > test_size:
        raise ValueError("Minimum test-sample constraint exceeds dataset size.")


def _assign_domain_groups(config: PartitionConfig, rng: np.random.Generator) -> np.ndarray:
    clients = rng.permutation(config.num_clients)
    groups = np.empty(config.num_clients, dtype=np.int64)
    start = 0
    for group_id, size in enumerate(config.clients_per_domain_group):
        groups[clients[start : start + size]] = group_id
        start += size
    return groups


def _sample_group_class_targets(
    group_size: int,
    num_classes: int,
    quota_per_class: int,
    class_range: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample heterogeneous client degrees with the required fixed total."""

    min_classes, max_classes = class_range
    total = num_classes * quota_per_class
    targets = np.full(group_size, min_classes, dtype=np.int64)
    remaining = total - int(targets.sum())
    while remaining:
        candidates = np.flatnonzero(targets < max_classes)
        if not len(candidates):
            raise RuntimeError("Unable to sample feasible client class targets.")
        client_id = int(rng.choice(candidates))
        targets[client_id] += 1
        remaining -= 1

    # When the fixed total permits heterogeneity, avoid the degenerate all-equal
    # degree sequence produced by the previous least-loaded construction.
    if (
        group_size > 1
        and min_classes < max_classes
        and np.unique(targets).size == 1
        and targets[0] > min_classes
        and targets[0] < max_classes
    ):
        lower, upper = rng.choice(group_size, size=2, replace=False)
        targets[int(lower)] -= 1
        targets[int(upper)] += 1
    return targets


def _realize_group_support(
    targets: np.ndarray,
    num_classes: int,
    quota_per_class: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Realize client targets as a binary class-client incidence matrix."""

    remaining = targets.copy()
    incidence = np.zeros((num_classes, len(targets)), dtype=bool)
    for class_id in rng.permutation(num_classes):
        candidates = np.flatnonzero(remaining > 0)
        if len(candidates) < quota_per_class:
            return None
        tie_break = rng.random(len(candidates))
        order = np.lexsort((tie_break, -remaining[candidates]))
        chosen = candidates[order[:quota_per_class]]
        incidence[int(class_id), chosen] = True
        remaining[chosen] -= 1
    if np.any(remaining):
        return None
    return incidence


def _generate_class_support(
    config: PartitionConfig,
    domain_groups: np.ndarray,
    rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    for _ in range(config.max_attempts):
        incidence = np.zeros(
            (config.num_classes, config.num_clients), dtype=bool
        )
        feasible = True
        for group_id, quota in enumerate(config.clients_per_class_per_domain):
            group_clients = np.flatnonzero(domain_groups == group_id)
            targets = _sample_group_class_targets(
                len(group_clients),
                config.num_classes,
                quota,
                config.classes_per_client_range,
                rng,
            )
            group_incidence = _realize_group_support(
                targets, config.num_classes, quota, rng
            )
            if group_incidence is None:
                feasible = False
                break
            incidence[:, group_clients] = group_incidence
        if feasible:
            support = {
                class_id: np.flatnonzero(incidence[class_id])
                for class_id in range(config.num_classes)
            }
            return support
    raise RuntimeError("Unable to generate class support within configured constraints.")


def _quantity_shares(
    config: PartitionConfig,
    train_size: int,
    test_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    floor = max(
        config.min_train_samples_per_client / train_size,
        config.min_test_samples_per_client / test_size,
    )
    residual = 1.0 - config.num_clients * floor
    if residual < -1e-12:
        raise ValueError("Minimum sample constraints leave no feasible quantity shares.")
    if residual <= 1e-12:
        return np.full(config.num_clients, 1.0 / config.num_clients)
    draw = rng.dirichlet(
        np.full(config.num_clients, config.alpha_quantity, dtype=np.float64)
    )
    return floor + residual * draw


def _allocate_counts(weights: np.ndarray, total: int) -> np.ndarray:
    if total < len(weights):
        raise ValueError("A class has fewer samples than support clients.")
    remaining = total - len(weights)
    expected = weights * remaining
    counts = np.floor(expected).astype(np.int64) + 1
    remainder = total - int(counts.sum())
    if remainder:
        fractions = expected - np.floor(expected)
        counts[np.argsort(-fractions, kind="stable")[:remainder]] += 1
    return counts


def _partition_one_split(
    targets: np.ndarray,
    class_support: Mapping[int, np.ndarray],
    class_weights: Mapping[int, np.ndarray],
    num_clients: int,
    num_classes: int,
    rng: np.random.Generator,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    client_indices = [[] for _ in range(num_clients)]
    counts = np.zeros((num_clients, num_classes), dtype=np.int64)
    for class_id in range(num_classes):
        indices = np.flatnonzero(targets == class_id)
        rng.shuffle(indices)
        clients = class_support[class_id]
        allocations = _allocate_counts(class_weights[class_id], len(indices))
        start = 0
        for client_id, count in zip(clients, allocations):
            stop = start + int(count)
            client_indices[int(client_id)].extend(indices[start:stop].tolist())
            counts[int(client_id), class_id] = int(count)
            start = stop

    result = {}
    for client_id, indices in enumerate(client_indices):
        array = np.asarray(indices, dtype=np.int64)
        rng.shuffle(array)
        result[client_id] = array
    return result, counts


def _count_matrix(
    targets: np.ndarray,
    class_support: Mapping[int, np.ndarray],
    class_weights: Mapping[int, np.ndarray],
    num_clients: int,
    num_classes: int,
) -> np.ndarray:
    counts = np.zeros((num_clients, num_classes), dtype=np.int64)
    totals = np.bincount(targets, minlength=num_classes)
    for class_id in range(num_classes):
        clients = class_support[class_id]
        counts[clients, class_id] = _allocate_counts(
            class_weights[class_id], int(totals[class_id])
        )
    return counts


def _satisfies_fraction_constraints(
    counts: np.ndarray,
    min_active_fraction: float,
    max_dominant_fraction: float,
) -> bool:
    totals = counts.sum(axis=1)
    if np.any(totals <= 0):
        return False
    fractions = counts / totals[:, None]
    active = counts > 0
    if min_active_fraction > 0 and np.any(
        fractions[active] + 1.0e-12 < min_active_fraction
    ):
        return False
    return bool(
        np.all(fractions.max(axis=1) <= max_dominant_fraction + 1.0e-12)
    )


def _candidate_satisfies_constraints(
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    class_support: Mapping[int, np.ndarray],
    class_weights: Mapping[int, np.ndarray],
    config: PartitionConfig,
) -> bool:
    train_counts = _count_matrix(
        train_targets,
        class_support,
        class_weights,
        config.num_clients,
        config.num_classes,
    )
    test_counts = _count_matrix(
        test_targets,
        class_support,
        class_weights,
        config.num_clients,
        config.num_classes,
    )
    return bool(
        np.all(
            train_counts.sum(axis=1) >= config.min_train_samples_per_client
        )
        and np.all(
            test_counts.sum(axis=1) >= config.min_test_samples_per_client
        )
        and _satisfies_fraction_constraints(
            train_counts,
            config.min_active_class_fraction,
            config.max_dominant_class_fraction,
        )
        and _satisfies_fraction_constraints(
            test_counts,
            config.min_active_class_fraction,
            config.max_dominant_class_fraction,
        )
    )


def _project_class_weights(
    raw_weights: Mapping[int, np.ndarray],
    class_support: Mapping[int, np.ndarray],
    quantity_shares: np.ndarray,
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    config: PartitionConfig,
) -> tuple[dict[int, np.ndarray], float] | None:
    """Find the lightest deterministic projection satisfying local fractions."""

    steps = int(round(config.max_label_projection_strength / 0.05))
    strengths = np.linspace(
        0.0, config.max_label_projection_strength, steps + 1
    )
    for strength in strengths:
        candidate = {}
        for class_id, clients in class_support.items():
            quantity_only = quantity_shares[clients]
            quantity_only = quantity_only / quantity_only.sum()
            weights = (
                (1.0 - strength) * raw_weights[class_id]
                + strength * quantity_only
            )
            candidate[class_id] = weights / weights.sum()
        if _candidate_satisfies_constraints(
            train_targets,
            test_targets,
            class_support,
            candidate,
            config,
        ):
            return candidate, float(strength)
    return None


def generate_mixed_partition(
    train_targets: Sequence[int] | np.ndarray,
    test_targets: Sequence[int] | np.ndarray,
    config: PartitionConfig,
) -> PartitionResult:
    """Generate one reproducible mixed label/domain/quantity partition."""

    train_targets = np.asarray(train_targets, dtype=np.int64)
    test_targets = np.asarray(test_targets, dtype=np.int64)
    _validate_config(config, len(train_targets), len(test_targets))
    expected_classes = np.arange(config.num_classes)
    if not np.array_equal(np.unique(train_targets), expected_classes):
        raise ValueError("Training targets must contain every configured class.")
    if not np.array_equal(np.unique(test_targets), expected_classes):
        raise ValueError("Test targets must contain every configured class.")

    rng = np.random.default_rng(config.seed_data)
    domain_groups = _assign_domain_groups(config, rng)
    class_support = _generate_class_support(config, domain_groups, rng)

    for _ in range(config.max_attempts):
        quantity_shares = _quantity_shares(
            config, len(train_targets), len(test_targets), rng
        )
        raw_class_weights = {}
        for class_id, clients in class_support.items():
            label_draw = rng.dirichlet(
                np.full(len(clients), config.alpha_label, dtype=np.float64)
            )
            weights = label_draw * quantity_shares[clients]
            raw_class_weights[class_id] = weights / weights.sum()

        legacy_unconstrained = (
            config.min_active_class_fraction == 0.0
            and config.max_dominant_class_fraction == 1.0
        )
        if legacy_unconstrained:
            class_weights = raw_class_weights
            projection_strength = 0.0
        else:
            projected = _project_class_weights(
                raw_class_weights,
                class_support,
                quantity_shares,
                train_targets,
                test_targets,
                config,
            )
            if projected is None:
                continue
            class_weights, projection_strength = projected

        train_indices, train_counts = _partition_one_split(
            train_targets,
            class_support,
            class_weights,
            config.num_clients,
            config.num_classes,
            rng,
        )
        test_indices, test_counts = _partition_one_split(
            test_targets,
            class_support,
            class_weights,
            config.num_clients,
            config.num_classes,
            rng,
        )
        if (
            np.all(train_counts.sum(axis=1) >= config.min_train_samples_per_client)
            and np.all(test_counts.sum(axis=1) >= config.min_test_samples_per_client)
        ):
            return PartitionResult(
                train_indices=train_indices,
                test_indices=test_indices,
                domain_groups=domain_groups,
                quantity_shares=quantity_shares,
                class_support=class_support,
                train_class_counts=train_counts,
                test_class_counts=test_counts,
                class_present=train_counts > 0,
                seed_data=config.seed_data,
                label_projection_strength=projection_strength,
            )
    raise RuntimeError(
        "Unable to satisfy minimum sample constraints; relax the minima or skew strengths."
    )
