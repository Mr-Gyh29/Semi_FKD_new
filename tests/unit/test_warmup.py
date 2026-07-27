import pytest
import torch

from src.distillation.logits_cache import LogitsCache
from src.distillation.warmup import WarmupPhase, WarmupTracker


EXPECTED = torch.tensor([[True, False], [False, True]])


def _complete_initial_cache():
    cache = LogitsCache(2, 2, EXPECTED)
    logits = torch.zeros((2, 2, 2))
    cache.apply_dense_round(
        -1,
        logits,
        EXPECTED,
        scheduled=torch.ones(2, dtype=torch.bool),
        success=torch.ones(2, dtype=torch.bool),
    )
    return cache


def test_three_local_rounds_then_initial_upload_then_ready():
    tracker = WarmupTracker(required_local_rounds=3)
    assert tracker.phase is WarmupPhase.LOCAL_WARMUP
    assert not tracker.distillation_enabled
    for _ in range(3):
        tracker.record_local_round()
    assert tracker.phase is WarmupPhase.INITIAL_UPLOAD
    tracker.mark_initial_upload_complete(_complete_initial_cache())
    assert tracker.phase is WarmupPhase.READY
    assert tracker.distillation_enabled


def test_initial_upload_cannot_precede_local_warmup():
    tracker = WarmupTracker(required_local_rounds=1)
    with pytest.raises(RuntimeError, match="cannot precede"):
        tracker.mark_initial_upload_complete(_complete_initial_cache())


def test_incomplete_cache_cannot_finish_bootstrap():
    tracker = WarmupTracker(required_local_rounds=0)
    cache = LogitsCache(2, 2, EXPECTED)
    with pytest.raises(RuntimeError, match="not fully initialized"):
        tracker.mark_initial_upload_complete(cache)


def test_extra_warmup_round_is_rejected():
    tracker = WarmupTracker(required_local_rounds=1)
    tracker.record_local_round()
    with pytest.raises(RuntimeError, match="already complete"):
        tracker.record_local_round()
