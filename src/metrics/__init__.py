"""Classification metrics and cross-client aggregation."""

from .classification import aggregate_local_evaluations, evaluate_classification
from .tracker import MetricsTracker

__all__ = [
    "MetricsTracker",
    "aggregate_local_evaluations",
    "evaluate_classification",
]
