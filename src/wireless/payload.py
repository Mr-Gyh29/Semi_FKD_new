"""Sparse class-wise logits upload size."""

from __future__ import annotations

import numpy as np


def compute_logit_payload_bits(
    class_present,
    num_classes: int,
    quantization_bits: int,
    protocol_overhead_bits: int = 0,
) -> np.ndarray:
    present = np.asarray(class_present, dtype=bool)
    if present.ndim != 2 or present.shape[1] != num_classes:
        raise ValueError("class_present must have shape [K, M].")
    if num_classes <= 0 or quantization_bits <= 0:
        raise ValueError("num_classes and quantization_bits must be positive.")
    if protocol_overhead_bits < 0:
        raise ValueError("protocol_overhead_bits cannot be negative.")
    local_class_count = present.sum(axis=1, dtype=np.int64)
    payload = (
        local_class_count * int(num_classes) * int(quantization_bits)
        + int(protocol_overhead_bits)
    )
    if np.any(payload <= 0):
        raise ValueError("Every client must upload at least one class-wise logits row.")
    return payload.astype(np.float64)
