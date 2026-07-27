"""Gate local execution and logits commits by realized wireless success."""

from __future__ import annotations

from typing import Callable, Mapping, TypeVar

import numpy as np
import torch

from src.distillation.logits_cache import LogitsCache
from src.resource_allocation.base import ResourceOutcome

from .state import LocalUpdateResult


ClientT = TypeVar("ClientT")


def successful_client_ids(outcome: ResourceOutcome) -> list[int]:
    return np.flatnonzero(np.asarray(outcome.success, dtype=bool)).tolist()


def execute_successful_updates(
    clients: Mapping[int, ClientT],
    outcome: ResourceOutcome,
    update_fn: Callable[[int, ClientT], LocalUpdateResult],
) -> dict[int, LocalUpdateResult]:
    """Invoke local training only for clients whose realized update succeeds."""

    successful = successful_client_ids(outcome)
    missing = sorted(set(successful) - set(clients))
    if missing:
        raise ValueError(f"Missing client objects for successful clients: {missing}")
    results = {}
    for client_id in successful:
        result = update_fn(client_id, clients[client_id])
        if result.client_id != client_id or not result.committed:
            raise ValueError("Local update result does not match the successful client.")
        results[client_id] = result
    return results


def commit_successful_logits(
    cache: LogitsCache,
    round_idx: int,
    updates: Mapping[int, LocalUpdateResult],
    outcome: ResourceOutcome,
) -> None:
    """Commit exactly the successful clients' sparse class-wise logits."""

    expected = set(successful_client_ids(outcome))
    actual = set(updates)
    if actual != expected:
        raise ValueError(
            f"Update keys must equal successful clients; expected {sorted(expected)}, "
            f"received {sorted(actual)}."
        )
    uploads = {}
    for client_id, result in updates.items():
        if result.client_id != client_id or result.round_idx != round_idx:
            raise ValueError("Update client or round metadata mismatch.")
        uploads[client_id] = result.classwise_logits.to_sparse_upload(
            client_id, round_idx
        )
    cache.apply_sparse_round(
        round_idx,
        uploads,
        scheduled=torch.as_tensor(outcome.decision.scheduled, dtype=torch.bool),
        success=torch.as_tensor(outcome.success, dtype=torch.bool),
    )
