"""Dataset entry points and index-preserving client subsets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from torch.utils.data import Dataset, Subset


@dataclass(frozen=True)
class DatasetBundle:
    train: Dataset
    test: Dataset
    train_targets: np.ndarray
    test_targets: np.ndarray
    num_classes: int
    input_shape: tuple[int, int, int]
    name: str


class IndexedTransformDataset(Dataset):
    """Expose selected source indices while applying a client-specific transform."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        transform: Optional[Callable[[Any], Any]] = None,
        transform_seed: Optional[int] = None,
    ) -> None:
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.transform = transform
        self.transform_seed = transform_seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source_index = self.indices[item]
        image, target = self.dataset[source_index]
        if self.transform is not None:
            if self.transform_seed is None:
                image = self.transform(image)
            else:
                import torch

                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(self.transform_seed) + source_index)
                    image = self.transform(image)
        return image, int(target)


def build_client_dataset(
    dataset: Dataset,
    indices: Sequence[int],
    *,
    domain_group: int,
    domain_specs: Sequence[dict[str, Any]],
    train: bool,
    seed_data: int,
) -> IndexedTransformDataset:
    """Construct one client split with stochastic train and stable test transforms."""

    from .transforms import build_cifar_client_transform

    transform = build_cifar_client_transform(
        domain_group=domain_group,
        domain_specs=domain_specs,
        train=train,
    )
    return IndexedTransformDataset(
        dataset=dataset,
        indices=indices,
        transform=transform,
        transform_seed=None if train else seed_data,
    )


def _stratified_subset_indices(
    targets: np.ndarray,
    subset_size: int,
    seed: int,
) -> np.ndarray:
    if subset_size <= 0:
        raise ValueError("Debug subset size must be positive.")
    if subset_size >= len(targets):
        return np.arange(len(targets), dtype=np.int64)

    rng = np.random.default_rng(seed)
    classes = np.unique(targets)
    base, remainder = divmod(subset_size, len(classes))
    selected = []
    for offset, class_id in enumerate(classes):
        candidates = np.flatnonzero(targets == class_id)
        count = base + (1 if offset < remainder else 0)
        if count > len(candidates):
            raise ValueError(f"Class {class_id} has only {len(candidates)} debug samples.")
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def _subset_dataset(dataset: Dataset, targets: np.ndarray, indices: np.ndarray):
    return Subset(dataset, indices.tolist()), targets[indices]


def load_datasets(
    name: str,
    root: str | Path,
    *,
    download: bool = False,
    debug_subset: bool = False,
    debug_train_samples: int = 5000,
    debug_test_samples: int = 1000,
    seed_data: int = 2026,
) -> DatasetBundle:
    """Load raw CIFAR-10 data; client transforms are applied after partitioning."""

    normalized_name = name.lower().replace("-", "").replace("_", "")
    if normalized_name != "cifar10":
        raise ValueError(f"M1 supports CIFAR-10 only, received {name!r}.")

    from torchvision.datasets import CIFAR10

    train = CIFAR10(root=str(root), train=True, transform=None, download=download)
    test = CIFAR10(root=str(root), train=False, transform=None, download=download)
    train_targets = np.asarray(train.targets, dtype=np.int64)
    test_targets = np.asarray(test.targets, dtype=np.int64)

    if debug_subset:
        train_indices = _stratified_subset_indices(
            train_targets, debug_train_samples, seed_data
        )
        test_indices = _stratified_subset_indices(
            test_targets, debug_test_samples, seed_data + 1
        )
        train, train_targets = _subset_dataset(train, train_targets, train_indices)
        test, test_targets = _subset_dataset(test, test_targets, test_indices)

    return DatasetBundle(
        train=train,
        test=test,
        train_targets=train_targets,
        test_targets=test_targets,
        num_classes=10,
        input_shape=(3, 32, 32),
        name="CIFAR10",
    )
