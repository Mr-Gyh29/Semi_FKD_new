"""Model lookup and deterministic client architecture assignment."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .architectures import SmallCNNCIFAR, TinyCNNCIFAR


MODEL_REGISTRY = {
    "small_cnn": SmallCNNCIFAR,
    "tiny_cnn": TinyCNNCIFAR,
}


def create_model(name: str, num_classes: int, seed: int | None = None):
    try:
        constructor = MODEL_REGISTRY[name]
    except KeyError as exc:
        choices = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model architecture {name!r}; choose from {choices}.") from exc

    if seed is None:
        return constructor(num_classes=num_classes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return constructor(num_classes=num_classes)


def assign_architectures(
    num_clients: int,
    architectures: Sequence[str],
    seed_model: int,
    assignment: str = "balanced",
) -> list[str]:
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")
    if not architectures:
        raise ValueError("At least one architecture is required.")
    if any(name not in MODEL_REGISTRY for name in architectures):
        unknown = sorted(set(architectures) - set(MODEL_REGISTRY))
        raise ValueError(f"Unknown model architectures: {unknown}")
    if assignment != "balanced":
        raise ValueError(f"Unsupported architecture assignment: {assignment!r}")

    base, remainder = divmod(num_clients, len(architectures))
    mapping = []
    for index, name in enumerate(architectures):
        mapping.extend([name] * (base + (1 if index < remainder else 0)))
    rng = np.random.default_rng(seed_model)
    rng.shuffle(mapping)
    return mapping


def build_client_models(
    num_clients: int,
    architectures: Sequence[str],
    num_classes: int,
    seed_model: int,
    assignment: str = "balanced",
):
    mapping = assign_architectures(
        num_clients=num_clients,
        architectures=architectures,
        seed_model=seed_model,
        assignment=assignment,
    )
    models = [
        create_model(name, num_classes=num_classes, seed=seed_model + client_id)
        for client_id, name in enumerate(mapping)
    ]
    return models, mapping
