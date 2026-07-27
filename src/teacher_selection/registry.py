"""Configuration-driven teacher strategy registry."""

from __future__ import annotations

from typing import Any, Mapping

from .average_logits import AverageLogitsTeacher
from .fixed_oracle import FixedOracleTeacher
from .independent import IndependentLearning
from .proposed import ProposedPersonalizedTeacher
from .random_teacher import RandomTeacher
from .shared_class import SharedClassTeacher


def build_teacher_strategy(config: Mapping[str, Any]):
    teacher_config = config["teacher_selection"]
    method = teacher_config["method"]
    if method == "independent_local":
        return IndependentLearning()
    if method == "random_teacher":
        return RandomTeacher(config["randomness"]["seed_teacher"])
    if method == "average_logits":
        return AverageLogitsTeacher()
    if method == "shared_teacher_per_class":
        return SharedClassTeacher(
            prediction_source=teacher_config.get(
                "prediction_source", "cached_logits"
            ),
            improvement_tolerance=float(
                teacher_config.get("pls_improvement_tolerance", 1.0e-12)
            ),
            tie_breaking=teacher_config.get(
                "tie_breaking", "lowest_client_id"
            ),
        )
    if method == "fixed_oracle":
        return FixedOracleTeacher(
            teacher_config["oracle_assignment_path"],
            float(teacher_config["oracle_lambda"]),
        )
    if method in {"proposed", "proposed_teacher"}:
        return ProposedPersonalizedTeacher(
            prediction_source=teacher_config.get(
                "prediction_source", "cached_logits"
            ),
            tie_breaking=teacher_config.get(
                "tie_breaking", "lowest_client_id"
            ),
        )
    raise ValueError(f"Unknown teacher_selection.method: {method!r}")
