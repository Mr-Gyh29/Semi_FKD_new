"""Core wireless resource-allocation contracts.

Concrete strategies live in ``baselines``, ``instantaneous``, and ``registry``.
Keeping package initialization lightweight avoids a wireless-latency import cycle.
"""

from .base import (
    AllocationDecision,
    ResourceAllocationStrategy,
    ResourceOutcome,
    ResourceProblem,
)
__all__ = [
    "AllocationDecision",
    "ResourceAllocationStrategy",
    "ResourceOutcome",
    "ResourceProblem",
]
