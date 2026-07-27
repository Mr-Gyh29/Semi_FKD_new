"""Dataset loading for the isolated Wang et al. reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WangDatasetBundle:
    train: Dataset
    test: Dataset
    train_targets: np.ndarray
    test_targets: np.ndarray
    name: str


def load_wang_dataset(
    name: str,
    root: str | Path,
    *,
    download: bool = False,
) -> WangDatasetBundle:
    """Load MNIST/Fashion-MNIST with ToTensor and no extra normalization."""

    from torchvision import transforms
    from torchvision.datasets import FashionMNIST, MNIST

    normalized = name.lower().replace("-", "").replace("_", "")
    constructors = {
        "mnist": ("MNIST", MNIST),
        "fashionmnist": ("FashionMNIST", FashionMNIST),
        "fmnist": ("FashionMNIST", FashionMNIST),
    }
    try:
        canonical_name, constructor = constructors[normalized]
    except KeyError as exc:
        raise ValueError("Wang reproduction supports MNIST and Fashion-MNIST.") from exc

    transform = transforms.ToTensor()
    train = constructor(
        root=str(root), train=True, transform=transform, download=download
    )
    test = constructor(
        root=str(root), train=False, transform=transform, download=download
    )
    return WangDatasetBundle(
        train=train,
        test=test,
        train_targets=np.asarray(train.targets, dtype=np.int64),
        test_targets=np.asarray(test.targets, dtype=np.int64),
        name=canonical_name,
    )
