"""Local client lifecycle for synchronous personalized FKD."""

from .client import LocalClient, build_sgd_optimizer
from .coordinator import commit_successful_logits, execute_successful_updates
from .state import LocalEvaluationResult, LocalUpdateResult

__all__ = [
    "LocalClient",
    "LocalEvaluationResult",
    "LocalUpdateResult",
    "build_sgd_optimizer",
    "commit_successful_logits",
    "execute_successful_updates",
]
from .server import ExperimentRunResult, run_synchronous_experiment

__all__ = ["ExperimentRunResult", "run_synchronous_experiment"]
