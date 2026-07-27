"""Teacher-selection strategies for the synchronous PFKD workflow."""

from .average_logits import AverageLogitsTeacher
from .base import TeacherAssignment, TeacherSelectionState, TeacherSelectionStrategy
from .independent import IndependentLearning
from .proposed import ProposedPersonalizedTeacher
from .random_teacher import RandomTeacher
from .registry import build_teacher_strategy
from .shared_class import SharedClassTeacher

__all__ = [
    "AverageLogitsTeacher",
    "IndependentLearning",
    "ProposedPersonalizedTeacher",
    "RandomTeacher",
    "SharedClassTeacher",
    "TeacherAssignment",
    "TeacherSelectionState",
    "TeacherSelectionStrategy",
    "build_teacher_strategy",
]
