import pytest
import torch

from src.distillation.classwise_logits import SparseLogitsUpload
from src.distillation.logits_cache import (
    INITIAL_UPLOAD_ROUND,
    NEVER_UPDATED,
    LogitsCache,
)


EXPECTED = torch.tensor(
    [
        [True, True, False],
        [False, True, True],
        [True, False, True],
    ]
)


def _dense_logits(offset=0.0):
    logits = torch.zeros((3, 3, 3))
    for client_id in range(3):
        for class_id in torch.nonzero(EXPECTED[client_id], as_tuple=False).flatten():
            logits[client_id, class_id] = torch.tensor(
                [client_id, int(class_id), offset], dtype=torch.float32
            )
    return logits


def _initialized_cache():
    cache = LogitsCache(3, 3, EXPECTED)
    cache.apply_dense_round(
        INITIAL_UPLOAD_ROUND,
        _dense_logits(),
        EXPECTED,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.ones(3, dtype=torch.bool),
    )
    return cache


def test_cache_shapes_and_never_updated_sentinel():
    cache = LogitsCache(3, 3, EXPECTED)
    assert cache.logits.shape == (3, 3, 3)
    assert cache.class_present.shape == (3, 3)
    assert cache.updated_round.shape == (3, 3)
    assert torch.all(cache.updated_round == NEVER_UPDATED)
    assert not cache.class_present.any()


def test_initial_upload_populates_only_expected_rows():
    cache = _initialized_cache()
    assert cache.is_fully_initialized()
    assert torch.equal(cache.class_present, EXPECTED)
    assert torch.all(cache.updated_round[EXPECTED] == INITIAL_UPLOAD_ROUND)
    assert torch.all(cache.updated_round[~EXPECTED] == NEVER_UPDATED)
    assert torch.count_nonzero(cache.logits[~EXPECTED]) == 0


def test_only_scheduled_and_successful_client_updates_cache():
    cache = _initialized_cache()
    before = cache.snapshot()
    cache.apply_dense_round(
        0,
        _dense_logits(offset=9.0),
        EXPECTED,
        scheduled=torch.tensor([True, True, False]),
        success=torch.tensor([True, False, True]),
    )
    assert torch.all(cache.updated_round[0, EXPECTED[0]] == 0)
    torch.testing.assert_allclose(cache.logits[1], before.logits[1])
    torch.testing.assert_allclose(cache.logits[2], before.logits[2])
    assert torch.all(cache.updated_round[1, EXPECTED[1]] == -1)
    assert torch.all(cache.updated_round[2, EXPECTED[2]] == -1)


def test_failed_later_round_preserves_stale_cache():
    cache = _initialized_cache()
    before = cache.snapshot()
    cache.apply_dense_round(
        0,
        _dense_logits(offset=5.0),
        EXPECTED,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.zeros(3, dtype=torch.bool),
    )
    assert torch.equal(cache.logits, before.logits)
    assert torch.equal(cache.updated_round, before.updated_round)


def test_valid_zero_row_is_returned_as_valid_peer():
    cache = _initialized_cache()
    assert torch.count_nonzero(cache.logits[0, 0]) == 0
    valid = cache.valid_clients_for_class(0, exclude_client=2)
    assert torch.equal(valid, torch.tensor([True, False, False]))


def test_sparse_round_reconstructs_internal_dense_matrix():
    cache = LogitsCache(3, 3, EXPECTED)
    dense = _dense_logits()
    uploads = {}
    for client_id in range(3):
        class_ids = torch.nonzero(EXPECTED[client_id], as_tuple=False).flatten()
        uploads[client_id] = SparseLogitsUpload(
            client_id=client_id,
            round_idx=-1,
            class_ids=class_ids,
            logits=dense[client_id, class_ids],
        )
    cache.apply_sparse_round(
        -1,
        uploads,
        scheduled=torch.ones(3, dtype=torch.bool),
        success=torch.ones(3, dtype=torch.bool),
    )
    assert torch.equal(cache.logits, dense)
    assert torch.equal(cache.class_present, EXPECTED)


def test_missing_successful_sparse_upload_is_rejected_atomically():
    cache = LogitsCache(3, 3, EXPECTED)
    with pytest.raises(ValueError, match="Missing sparse uploads"):
        cache.apply_sparse_round(
            -1,
            uploads={},
            scheduled=torch.tensor([True, False, False]),
            success=torch.tensor([True, False, False]),
        )
    assert not cache.class_present.any()


def test_upload_mask_must_match_data_class_indicator():
    cache = LogitsCache(3, 3, EXPECTED)
    wrong_mask = EXPECTED.clone()
    wrong_mask[0, 2] = True
    with pytest.raises(ValueError, match="differs from its data class indicator"):
        cache.apply_dense_round(
            -1,
            _dense_logits(),
            wrong_mask,
            scheduled=torch.tensor([True, False, False]),
            success=torch.tensor([True, False, False]),
        )


def test_nonzero_invalid_placeholder_is_rejected():
    cache = LogitsCache(3, 3, EXPECTED)
    logits = _dense_logits()
    logits[0, 2, 0] = 1.0
    with pytest.raises(ValueError, match="Invalid class rows must be zero"):
        cache.apply_dense_round(
            -1,
            logits,
            EXPECTED,
            scheduled=torch.tensor([True, False, False]),
            success=torch.tensor([True, False, False]),
        )
