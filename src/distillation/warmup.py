"""Explicit pre-round warm-up and initial-cache bootstrap state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .logits_cache import LogitsCache


class WarmupPhase(str, Enum):
    LOCAL_WARMUP = "local_warmup"
    INITIAL_UPLOAD = "initial_upload"
    READY = "ready"


@dataclass
class WarmupTracker:
    required_local_rounds: int
    completed_local_rounds: int = 0
    initial_upload_complete: bool = False

    def __post_init__(self) -> None:
        if self.required_local_rounds < 0:
            raise ValueError("required_local_rounds cannot be negative.")
        if not 0 <= self.completed_local_rounds <= self.required_local_rounds:
            raise ValueError("completed_local_rounds is outside the valid range.")

    @property
    def phase(self) -> WarmupPhase:
        if self.completed_local_rounds < self.required_local_rounds:
            return WarmupPhase.LOCAL_WARMUP
        if not self.initial_upload_complete:
            return WarmupPhase.INITIAL_UPLOAD
        return WarmupPhase.READY

    @property
    def distillation_enabled(self) -> bool:
        return self.phase is WarmupPhase.READY

    def record_local_round(self) -> None:
        if self.phase is not WarmupPhase.LOCAL_WARMUP:
            raise RuntimeError("All configured local warm-up rounds are already complete.")
        self.completed_local_rounds += 1

    def mark_initial_upload_complete(self, cache: LogitsCache) -> None:
        if self.phase is WarmupPhase.LOCAL_WARMUP:
            raise RuntimeError("Initial upload cannot precede local warm-up completion.")
        if self.initial_upload_complete:
            raise RuntimeError("Initial upload is already marked complete.")
        cache.assert_fully_initialized()
        self.initial_upload_complete = True
