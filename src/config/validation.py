"""M0 configuration validation."""

from __future__ import annotations

from typing import Any, Mapping

from .loader import ConfigError


ALLOWED_NULL_PATHS = {("experiment", "description")}

INSTANTANEOUS_METHODS = {
    "proposed_instantaneous",
    "instantaneous_channel_greedy",
    "instantaneous_random_bandwidth",
    "instantaneous_equal_bandwidth",
}

STATISTICAL_METHODS = {
    "proposed_statistical",
    "statistical_random_bandwidth",
    "statistical_equal_bandwidth",
}

TEACHER_METHODS = {
    "independent_local",
    "random_teacher",
    "average_logits",
    "shared_teacher_per_class",
    "proposed",
    "proposed_teacher",
}

REQUIRED_FIELDS = [
    "experiment.name",
    "experiment.seeds",
    "data.dataset",
    "data.num_clients",
    "data.num_classes",
    "data.partition",
    "data.alpha_label",
    "data.alpha_quantity",
    "models.architectures",
    "models.num_architectures",
    "training.rounds",
    "training.local_epochs",
    "training.batch_size",
    "training.learning_rate",
    "distillation.weight",
    "distillation.supervised_loss",
    "distillation.kd_loss",
    "teacher_selection.method",
    "wireless.csi_mode",
    "wireless.total_bandwidth_hz",
    "wireless.latency_threshold_s",
    "resource_allocation.method",
    "logging.output_root",
]


def _get(config: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"Missing required config field: {dotted_path}")
        current = current[part]
    return current


def _walk(config: Any, path: tuple[str, ...] = ()):
    if isinstance(config, Mapping):
        for key, value in config.items():
            yield from _walk(value, path + (str(key),))
    elif isinstance(config, list):
        for index, value in enumerate(config):
            yield from _walk(value, path + (str(index),))
    else:
        yield path, config


def validate_required_fields(config: Mapping[str, Any]) -> None:
    for field in REQUIRED_FIELDS:
        _get(config, field)


def validate_type_and_range(config: Mapping[str, Any]) -> None:
    checks = {
        "data.num_clients": lambda v: isinstance(v, int) and v >= 2,
        "data.num_classes": lambda v: isinstance(v, int) and v > 0,
        "data.alpha_label": lambda v: isinstance(v, (int, float)) and v > 0,
        "data.alpha_quantity": lambda v: isinstance(v, (int, float)) and v > 0,
        "training.rounds": lambda v: isinstance(v, int) and v > 0,
        "training.local_epochs": lambda v: isinstance(v, int) and v > 0,
        "training.batch_size": lambda v: isinstance(v, int) and v > 0,
        "training.learning_rate": lambda v: isinstance(v, (int, float)) and v > 0,
        "distillation.weight": lambda v: isinstance(v, (int, float)) and v >= 0,
        "wireless.total_bandwidth_hz": lambda v: isinstance(v, (int, float)) and v > 0,
        "wireless.latency_threshold_s": lambda v: isinstance(v, (int, float)) and v > 0,
    }
    for field, predicate in checks.items():
        value = _get(config, field)
        if not predicate(value):
            raise ConfigError(f"Invalid value for {field}: {value!r}")

    seeds = _get(config, "experiment.seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ConfigError("experiment.seeds must be a nonempty list of integers.")

    architectures = _get(config, "models.architectures")
    if not isinstance(architectures, list) or not architectures:
        raise ConfigError("models.architectures must be a nonempty list.")
    num_architectures = _get(config, "models.num_architectures")
    if not isinstance(num_architectures, int) or num_architectures != len(architectures):
        raise ConfigError("models.num_architectures must equal len(models.architectures).")


def validate_method_compatibility(config: Mapping[str, Any]) -> None:
    teacher_method = _get(config, "teacher_selection.method")
    if teacher_method not in TEACHER_METHODS:
        raise ConfigError(f"Unknown teacher_selection.method: {teacher_method}")

    if teacher_method == "independent_local" and _get(config, "distillation.weight") != 0:
        raise ConfigError("independent_local requires distillation.weight=0 in M0 config.")

    csi_mode = _get(config, "wireless.csi_mode")
    resource_method = _get(config, "resource_allocation.method")
    if csi_mode == "instantaneous":
        if resource_method not in INSTANTANEOUS_METHODS:
            raise ConfigError(
                f"Resource method {resource_method!r} is incompatible with instantaneous CSI."
            )
    elif csi_mode == "statistical":
        if resource_method not in STATISTICAL_METHODS:
            raise ConfigError(
                f"Resource method {resource_method!r} is incompatible with statistical CSI."
            )
    else:
        raise ConfigError(f"Unknown wireless.csi_mode: {csi_mode}")


def _contains_path(config: Mapping[str, Any], dotted_path: str) -> bool:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False
        current = current[part]
    return True


def validate_no_forbidden_fields(config: Mapping[str, Any]) -> None:
    if _contains_path(config, "distillation.temperature"):
        raise ConfigError("Forbidden config field: distillation.temperature")


def find_unresolved_values(config: Mapping[str, Any]) -> list[str]:
    unresolved = []
    for path, value in _walk(config):
        if path in ALLOWED_NULL_PATHS:
            continue
        if value is None or value == "TBD":
            unresolved.append(".".join(path))
    return unresolved


def validate_config(config: Mapping[str, Any]) -> None:
    validate_required_fields(config)
    validate_no_forbidden_fields(config)
    unresolved = find_unresolved_values(config)
    if unresolved:
        raise ConfigError(f"Unresolved config values: {', '.join(unresolved)}")
    validate_type_and_range(config)
    validate_method_compatibility(config)
