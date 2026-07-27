"""Paper-faithful primitives for the Wang et al. JSTSP 2023 reproduction."""

from .losses import WangLossComponents, wang_fkd_loss, wang_supervised_loss
from .models import WANG_MODEL_NAMES, WangCNN, create_wang_model
from .msfkd import (
    MSFKDDecision,
    msfkd_decision,
    msfkd_gradient_contribution,
    msfkd_threshold,
)
from .partition import WangClientSplit, partition_iid, partition_non_iid
from .pls import PLSSelection, build_pls_teachers, select_pls_subsets
from .runner import (
    WANG_METHODS,
    WangRunConfig,
    assign_wang_architectures,
    run_wang2023,
    write_wang_result,
)

__all__ = [
    "MSFKDDecision",
    "PLSSelection",
    "WANG_MODEL_NAMES",
    "WANG_METHODS",
    "WangCNN",
    "WangClientSplit",
    "WangLossComponents",
    "WangRunConfig",
    "assign_wang_architectures",
    "build_pls_teachers",
    "create_wang_model",
    "msfkd_decision",
    "msfkd_gradient_contribution",
    "msfkd_threshold",
    "partition_iid",
    "partition_non_iid",
    "run_wang2023",
    "select_pls_subsets",
    "wang_fkd_loss",
    "wang_supervised_loss",
    "write_wang_result",
]
