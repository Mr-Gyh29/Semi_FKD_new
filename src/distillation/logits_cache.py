"""Persistent server-side class-wise logits cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import torch

from .classwise_logits import SparseLogitsUpload


NEVER_UPDATED = -2
INITIAL_UPLOAD_ROUND = -1


@dataclass(frozen=True)
class LogitsCacheSnapshot:
    logits: torch.Tensor
    class_present: torch.Tensor
    updated_round: torch.Tensor


class LogitsCache:
    """Store latest successful uploads; invalid zero rows remain masked."""

    def __init__(
        self,
        num_clients: int,
        num_classes: int,
        expected_class_present: Optional[torch.Tensor] = None,
    ) -> None:
        if num_clients <= 0 or num_classes <= 0:
            raise ValueError("num_clients and num_classes must be positive.")
        self.num_clients = int(num_clients)
        self.num_classes = int(num_classes)
        self.logits = torch.zeros(
            (num_clients, num_classes, num_classes), dtype=torch.float32
        )
        self.class_present = torch.zeros(
            (num_clients, num_classes), dtype=torch.bool
        )
        self.updated_round = torch.full(
            (num_clients, num_classes), NEVER_UPDATED, dtype=torch.long
        )
        self.expected_class_present = None
        if expected_class_present is not None:
            expected = torch.as_tensor(expected_class_present, dtype=torch.bool)
            if expected.shape != (num_clients, num_classes):
                raise ValueError(
                    "expected_class_present must have shape [num_clients, num_classes]."
                )
            self.expected_class_present = expected.clone()

    def snapshot(self) -> LogitsCacheSnapshot:
        return LogitsCacheSnapshot(
            logits=self.logits.clone(),
            class_present=self.class_present.clone(),
            updated_round=self.updated_round.clone(),
        )

    def valid_clients_for_class(
        self,
        class_id: int,
        *,
        exclude_client: Optional[int] = None,
    ) -> torch.Tensor:
        if not 0 <= class_id < self.num_classes:
            raise IndexError(f"class_id out of range: {class_id}")
        valid = self.class_present[:, class_id].clone()
        if exclude_client is not None:
            if not 0 <= exclude_client < self.num_clients:
                raise IndexError(f"exclude_client out of range: {exclude_client}")
            valid[exclude_client] = False
        return valid

    def is_fully_initialized(self) -> bool:
        if self.expected_class_present is not None:
            return bool(torch.equal(self.class_present, self.expected_class_present))
        return bool(self.class_present.any(dim=1).all())

    def assert_fully_initialized(self) -> None:
        if not self.is_fully_initialized():
            missing = self._missing_expected_positions()
            raise RuntimeError(f"Logits cache is not fully initialized; missing {missing}.")

    def _missing_expected_positions(self) -> list[list[int]]:
        if self.expected_class_present is None:
            missing_clients = torch.nonzero(
                ~self.class_present.any(dim=1), as_tuple=False
            ).flatten()
            return [[int(client)] for client in missing_clients]
        missing = self.expected_class_present & ~self.class_present
        return torch.nonzero(missing, as_tuple=False).tolist()

    def _validate_round(self, round_idx: int) -> None:
        if round_idx < INITIAL_UPLOAD_ROUND:
            raise ValueError(f"round_idx must be >= {INITIAL_UPLOAD_ROUND}.")

    def _validate_dense_client(
        self,
        client_id: int,
        logits: torch.Tensor,
        class_present: torch.Tensor,
        round_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_round(round_idx)
        if not 0 <= client_id < self.num_clients:
            raise IndexError(f"client_id out of range: {client_id}")
        dense_logits = torch.as_tensor(logits, dtype=torch.float32)
        mask = torch.as_tensor(class_present, dtype=torch.bool)
        if dense_logits.shape != (self.num_classes, self.num_classes):
            raise ValueError("Client logits must have shape [M, M].")
        if mask.shape != (self.num_classes,):
            raise ValueError("Client class_present must have shape [M].")
        if self.expected_class_present is not None and not torch.equal(
            mask, self.expected_class_present[client_id]
        ):
            raise ValueError(
                f"Client {client_id} upload mask differs from its data class indicator."
            )
        if torch.count_nonzero(dense_logits[~mask]):
            raise ValueError("Invalid class rows must be zero placeholders.")
        if not torch.isfinite(dense_logits[mask]).all():
            raise ValueError("Uploaded logits contain non-finite values.")
        previous = self.updated_round[client_id, mask]
        if previous.numel() and bool((previous >= round_idx).any()):
            raise ValueError(
                f"Client {client_id} already has an upload from round {round_idx} or later."
            )
        return dense_logits.clone(), mask.clone()

    def _commit_dense_client(
        self,
        client_id: int,
        logits: torch.Tensor,
        class_present: torch.Tensor,
        round_idx: int,
    ) -> None:
        self.logits[client_id].zero_()
        self.logits[client_id, class_present] = logits[class_present]
        self.class_present[client_id] = class_present
        self.updated_round[client_id].fill_(NEVER_UPDATED)
        self.updated_round[client_id, class_present] = round_idx

    def apply_dense_round(
        self,
        round_idx: int,
        client_logits: torch.Tensor,
        client_class_present: torch.Tensor,
        scheduled: torch.Tensor,
        success: torch.Tensor,
    ) -> None:
        """Update only clients for which scheduled AND success is true."""

        dense = torch.as_tensor(client_logits, dtype=torch.float32)
        masks = torch.as_tensor(client_class_present, dtype=torch.bool)
        scheduled = torch.as_tensor(scheduled, dtype=torch.bool)
        success = torch.as_tensor(success, dtype=torch.bool)
        if dense.shape != self.logits.shape:
            raise ValueError("client_logits must have shape [K, M, M].")
        if masks.shape != self.class_present.shape:
            raise ValueError("client_class_present must have shape [K, M].")
        if scheduled.shape != (self.num_clients,) or success.shape != (
            self.num_clients,
        ):
            raise ValueError("scheduled and success must have shape [K].")

        effective = scheduled & success
        pending = []
        for client_id in torch.nonzero(effective, as_tuple=False).flatten().tolist():
            logits, mask = self._validate_dense_client(
                client_id,
                dense[client_id],
                masks[client_id],
                round_idx,
            )
            pending.append((client_id, logits, mask))
        for client_id, logits, mask in pending:
            self._commit_dense_client(client_id, logits, mask, round_idx)

    def apply_sparse_round(
        self,
        round_idx: int,
        uploads: Mapping[int, SparseLogitsUpload],
        scheduled: torch.Tensor,
        success: torch.Tensor,
    ) -> None:
        """Reconstruct sparse successful uploads into the dense internal cache."""

        scheduled = torch.as_tensor(scheduled, dtype=torch.bool)
        success = torch.as_tensor(success, dtype=torch.bool)
        if scheduled.shape != (self.num_clients,) or success.shape != (
            self.num_clients,
        ):
            raise ValueError("scheduled and success must have shape [K].")
        effective_ids = torch.nonzero(
            scheduled & success, as_tuple=False
        ).flatten().tolist()
        missing = sorted(set(effective_ids) - set(uploads))
        if missing:
            raise ValueError(f"Missing sparse uploads for successful clients: {missing}")

        pending = []
        for client_id in effective_ids:
            upload = uploads[client_id]
            if upload.client_id != client_id or upload.round_idx != round_idx:
                raise ValueError("Sparse upload client_id or round_idx mismatch.")
            class_ids = torch.as_tensor(upload.class_ids, dtype=torch.long)
            rows = torch.as_tensor(upload.logits, dtype=torch.float32)
            if class_ids.ndim != 1 or rows.shape != (
                class_ids.numel(),
                self.num_classes,
            ):
                raise ValueError("Sparse upload shapes are inconsistent.")
            if class_ids.numel() != torch.unique(class_ids).numel():
                raise ValueError("Sparse upload class_ids must be unique.")
            if class_ids.numel() and (
                int(class_ids.min()) < 0 or int(class_ids.max()) >= self.num_classes
            ):
                raise ValueError("Sparse upload class_ids are out of range.")
            mask = torch.zeros(self.num_classes, dtype=torch.bool)
            mask[class_ids] = True
            dense = torch.zeros(
                (self.num_classes, self.num_classes), dtype=torch.float32
            )
            dense[class_ids] = rows
            dense, mask = self._validate_dense_client(
                client_id, dense, mask, round_idx
            )
            pending.append((client_id, dense, mask))
        for client_id, dense, mask in pending:
            self._commit_dense_client(client_id, dense, mask, round_idx)
