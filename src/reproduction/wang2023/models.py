"""The three LeNet-style heterogeneous CNNs described by Wang et al."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class WangModelSpec:
    conv1_channels: int
    conv2_channels: int
    hidden_width: int


WANG_MODEL_SPECS = {
    "wang_cnn_large": WangModelSpec(10, 20, 50),
    "wang_cnn_medium": WangModelSpec(5, 10, 25),
    "wang_cnn_small": WangModelSpec(2, 4, 10),
}
WANG_MODEL_NAMES = tuple(WANG_MODEL_SPECS)


class WangCNN(nn.Module):
    """Two 5x5 convolutions, two hidden FC layers, and a softmax output."""

    def __init__(self, spec: WangModelSpec, num_classes: int = 10) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be at least two.")
        self.features = nn.Sequential(
            nn.Conv2d(1, spec.conv1_channels, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(spec.conv1_channels, spec.conv2_channels, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        flattened_width = spec.conv2_channels * 4 * 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_width, flattened_width),
            nn.ReLU(),
            nn.Linear(flattened_width, spec.hidden_width),
            nn.ReLU(),
            nn.Linear(spec.hidden_width, num_classes),
        )

    def forward_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(inputs), dim=1)


def create_wang_model(
    name: str,
    *,
    num_classes: int = 10,
    seed: int | None = None,
) -> WangCNN:
    try:
        spec = WANG_MODEL_SPECS[name]
    except KeyError as exc:
        choices = ", ".join(WANG_MODEL_NAMES)
        raise ValueError(f"Unknown Wang model {name!r}; choose from {choices}.") from exc
    if seed is None:
        return WangCNN(spec, num_classes=num_classes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return WangCNN(spec, num_classes=num_classes)
