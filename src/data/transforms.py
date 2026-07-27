"""Client domain transforms kept separate from train-only augmentation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torchvision import transforms
from torchvision.transforms import functional as vision_functional


class AdjustContrast:
    def __init__(self, factor: float) -> None:
        if factor <= 0:
            raise ValueError("Contrast factor must be positive.")
        self.factor = float(factor)

    def __call__(self, image: Any):
        return vision_functional.adjust_contrast(image, self.factor)


class AddGaussianNoise:
    def __init__(self, standard_deviation: float) -> None:
        if standard_deviation < 0:
            raise ValueError("Noise standard deviation cannot be negative.")
        self.standard_deviation = float(standard_deviation)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.standard_deviation == 0:
            return tensor
        return tensor + torch.randn_like(tensor) * self.standard_deviation


def build_cifar_client_transform(
    domain_group: int,
    domain_specs: Sequence[Mapping[str, Any]],
    *,
    train: bool,
):
    """Build raw image -> domain shift -> train augmentation -> normalization."""

    if not 0 <= domain_group < len(domain_specs):
        raise ValueError(f"Unknown domain group: {domain_group}")
    spec = domain_specs[domain_group]
    name = str(spec.get("name", "clean"))

    domain_ops = []
    tensor_domain_ops = []
    if name == "clean":
        pass
    elif name == "low_contrast_gaussian_noise":
        domain_ops.append(AdjustContrast(float(spec.get("contrast", 0.65))))
        tensor_domain_ops.append(AddGaussianNoise(float(spec.get("noise_std", 0.08))))
    else:
        raise ValueError(f"Unsupported CIFAR-10 domain transform: {name!r}")

    train_ops = []
    if train:
        train_ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )

    return transforms.Compose(
        domain_ops
        + [transforms.ToTensor()]
        + tensor_domain_ops
        + train_ops
        + [
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616),
            )
        ]
    )
