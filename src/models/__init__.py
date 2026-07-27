"""Heterogeneous local model architectures and deterministic registry."""

from .architectures import SmallCNNCIFAR, TinyCNNCIFAR
from .registry import assign_architectures, build_client_models, create_model

__all__ = [
    "SmallCNNCIFAR",
    "TinyCNNCIFAR",
    "assign_architectures",
    "build_client_models",
    "create_model",
]
