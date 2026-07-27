import torch

from src.logging.checkpoint import _restore_cuda_rng_states


def test_single_visible_gpu_restores_original_primary_rng(monkeypatch):
    calls = []
    first = torch.arange(4, dtype=torch.uint8)
    second = torch.arange(4, 8, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state",
        lambda state, device=0: calls.append((state.clone(), device)),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda states: (_ for _ in ()).throw(AssertionError("wrong restore path")),
    )

    _restore_cuda_rng_states([first, second])

    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0], first)
    assert calls[0][1] == 0
