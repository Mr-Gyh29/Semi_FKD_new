"""Atomic checkpoint save and exact synchronous-run restoration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch


CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class ResumeState:
    completed_rounds: int
    prediction_cache: torch.Tensor
    architectures: list[str]


def _optimizer_to_device(optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _restore_cuda_rng_states(saved_states) -> None:
    """Restore the logical primary CUDA stream across visibility changes."""

    if not torch.cuda.is_available() or saved_states is None:
        return
    states = list(saved_states)
    visible_count = torch.cuda.device_count()
    if visible_count == len(states):
        torch.cuda.set_rng_state_all(states)
        return
    if visible_count == 1 and states:
        # A run resumed under CUDA_VISIBLE_DEVICES=<id> still continues the
        # original logical cuda:0 computation stream.
        torch.cuda.set_rng_state(states[0], device=0)
        return
    raise ValueError(
        "Checkpoint CUDA RNG topology is incompatible with visible devices."
    )


def _loader_generator_state(client) -> Optional[torch.Tensor]:
    generator = getattr(client.train_loader, "generator", None)
    return None if generator is None else generator.get_state()


def save_checkpoint(
    run_dir: str | Path,
    clients,
    cache,
    prediction_cache: torch.Tensor,
    tracker,
    completed_rounds: int,
    architectures: Sequence[str],
) -> Path:
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "checkpoint_last.pt"
    temporary = output / "checkpoint_last.pt.tmp"
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "completed_rounds": int(completed_rounds),
        "architectures": list(architectures),
        "client_models": {
            int(client.client_id): {
                key: value.detach().cpu()
                for key, value in client.model.state_dict().items()
            }
            for client in clients
        },
        "client_optimizers": {
            int(client.client_id): client.optimizer.state_dict() for client in clients
        },
        "train_generator_states": {
            int(client.client_id): _loader_generator_state(client)
            for client in clients
        },
        "logits_cache": cache.logits.clone(),
        "class_present": cache.class_present.clone(),
        "updated_round": cache.updated_round.clone(),
        "prediction_cache": torch.as_tensor(prediction_cache).clone(),
        "tracker": tracker.state_dict(),
        "rng": {
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        },
    }
    torch.save(payload, temporary)
    temporary.replace(target)
    return target


def load_checkpoint(
    checkpoint_path: str | Path,
    clients,
    cache,
    tracker,
    expected_architectures: Sequence[str],
) -> ResumeState:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    payload = torch.load(path, map_location="cpu")
    if int(payload.get("checkpoint_version", -1)) != CHECKPOINT_VERSION:
        raise ValueError("Unsupported or missing checkpoint_version.")
    architectures = list(payload["architectures"])
    if architectures != list(expected_architectures):
        raise ValueError("Checkpoint architecture mapping differs from this run.")
    client_ids = {int(client.client_id) for client in clients}
    if set(payload["client_models"]) != client_ids:
        raise ValueError("Checkpoint client model IDs do not match this run.")

    for client in clients:
        client_id = int(client.client_id)
        client.model.load_state_dict(payload["client_models"][client_id])
        client.optimizer.load_state_dict(payload["client_optimizers"][client_id])
        _optimizer_to_device(client.optimizer, client.device)
        generator_state = payload["train_generator_states"].get(client_id)
        generator = getattr(client.train_loader, "generator", None)
        if generator_state is not None:
            if generator is None:
                raise ValueError("Checkpoint contains a missing train-loader generator.")
            generator.set_state(generator_state)

    for name in ("logits_cache", "class_present", "updated_round"):
        expected = getattr(cache, {
            "logits_cache": "logits",
            "class_present": "class_present",
            "updated_round": "updated_round",
        }[name])
        restored = torch.as_tensor(payload[name], dtype=expected.dtype)
        if restored.shape != expected.shape:
            raise ValueError(f"Checkpoint {name} shape does not match this run.")
        expected.copy_(restored)
    if cache.expected_class_present is not None and not torch.equal(
        cache.class_present, cache.expected_class_present
    ):
        raise ValueError("Checkpoint class_present differs from the regenerated partition.")
    cache.assert_fully_initialized()

    prediction_cache = torch.as_tensor(
        payload["prediction_cache"], dtype=torch.float32
    ).clone()
    if prediction_cache.shape != cache.logits.shape:
        raise ValueError("Checkpoint prediction_cache must have shape [K, M, M].")
    tracker.load_state_dict(payload["tracker"])

    rng = payload["rng"]
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    _restore_cuda_rng_states(rng.get("torch_cuda"))
    completed_rounds = int(payload["completed_rounds"])
    if completed_rounds < 0 or completed_rounds != len(tracker.round_records):
        raise ValueError("Checkpoint completed_rounds disagrees with tracker history.")
    return ResumeState(completed_rounds, prediction_cache, architectures)
