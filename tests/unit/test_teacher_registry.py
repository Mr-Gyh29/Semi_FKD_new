from copy import deepcopy

import pytest

from src.config.loader import load_yaml
from src.teacher_selection.average_logits import AverageLogitsTeacher
from src.teacher_selection.independent import IndependentLearning
from src.teacher_selection.proposed import ProposedPersonalizedTeacher
from src.teacher_selection.random_teacher import RandomTeacher
from src.teacher_selection.registry import build_teacher_strategy
from src.teacher_selection.shared_class import SharedClassTeacher


@pytest.mark.parametrize(
    ("method", "expected_type"),
    [
        ("independent_local", IndependentLearning),
        ("random_teacher", RandomTeacher),
        ("average_logits", AverageLogitsTeacher),
        ("shared_teacher_per_class", SharedClassTeacher),
        ("proposed", ProposedPersonalizedTeacher),
    ],
)
def test_registry_constructs_configured_strategy(method, expected_type):
    config = deepcopy(load_yaml("configs/default.yaml"))
    config["teacher_selection"]["method"] = method
    strategy = build_teacher_strategy(config)
    assert isinstance(strategy, expected_type)
