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
    "fixed_oracle",
}

REQUIRED_FIELDS = [
    "experiment.name",
    "experiment.seeds",
    "randomness.seed_data",
    "randomness.seed_model",
    "data.dataset",
    "data.num_clients",
    "data.num_classes",
    "data.partition",
    "data.alpha_label",
    "data.alpha_quantity",
    "data.min_active_class_fraction",
    "data.max_dominant_class_fraction",
    "data.max_label_projection_strength",
    "models.architectures",
    "models.num_architectures",
    "training.rounds",
    "training.local_epochs",
    "training.batch_size",
    "training.optimizer",
    "training.learning_rate",
    "training.momentum",
    "training.weight_decay",
    "training.scheduler",
    "training.warmup_rounds",
    "distillation.weight",
    "distillation.supervised_loss",
    "distillation.supervised_target",
    "distillation.squared_loss_reduction",
    "distillation.kd_loss",
    "teacher_selection.method",
    "teacher_selection.tie_breaking",
    "teacher_selection.prediction_source",
    "wireless.csi_mode",
    "wireless.total_bandwidth_hz",
    "wireless.latency_threshold_s",
    "wireless.normalized_transmit_power",
    "wireless.normalized_noise_variance",
    "wireless.average_channel_gain_range",
    "computation.cpu_frequency_hz_range",
    "computation.cycles_per_sample_by_arch",
    "computation.compute_factor_range",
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
        "data.min_active_class_fraction": lambda v: isinstance(v, (int, float))
        and 0 <= v < 1,
        "data.max_dominant_class_fraction": lambda v: isinstance(v, (int, float))
        and 0 < v <= 1,
        "data.max_label_projection_strength": lambda v: isinstance(v, (int, float))
        and 0 <= v <= 1,
        "randomness.seed_data": lambda v: isinstance(v, int) and v >= 0,
        "randomness.seed_model": lambda v: isinstance(v, int) and v >= 0,
        "training.rounds": lambda v: isinstance(v, int) and v > 0,
        "training.local_epochs": lambda v: isinstance(v, int) and v > 0,
        "training.batch_size": lambda v: isinstance(v, int) and v > 0,
        "training.learning_rate": lambda v: isinstance(v, (int, float)) and v > 0,
        "training.warmup_rounds": lambda v: isinstance(v, int) and v >= 0,
        "distillation.weight": lambda v: isinstance(v, (int, float)) and v >= 0,
        "wireless.total_bandwidth_hz": lambda v: isinstance(v, (int, float)) and v > 0,
        "wireless.latency_threshold_s": lambda v: isinstance(v, (int, float)) and v > 0,
        "wireless.normalized_transmit_power": lambda v: isinstance(v, (int, float)) and v > 0,
        "wireless.normalized_noise_variance": lambda v: isinstance(v, (int, float)) and v > 0,
        "logging.checkpoint_interval": lambda v: isinstance(v, int) and v > 0,
    }
    for field, predicate in checks.items():
        value = _get(config, field)
        if not predicate(value):
            raise ConfigError(f"Invalid value for {field}: {value!r}")
    if _contains_path(config, "training.local_steps"):
        local_steps = _get(config, "training.local_steps")
        if not isinstance(local_steps, int) or local_steps <= 0:
            raise ConfigError("training.local_steps must be a positive integer.")
        if _get(config, "training.local_epochs") != 1:
            raise ConfigError(
                "training.local_epochs must be 1 when training.local_steps is set."
            )
    if not isinstance(_get(config, "logging.save_checkpoints"), bool):
        raise ConfigError("logging.save_checkpoints must be boolean.")

    seeds = _get(config, "experiment.seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ConfigError("experiment.seeds must be a nonempty list of integers.")

    architectures = _get(config, "models.architectures")
    if not isinstance(architectures, list) or not architectures:
        raise ConfigError("models.architectures must be a nonempty list.")
    num_architectures = _get(config, "models.num_architectures")
    if not isinstance(num_architectures, int) or num_architectures != len(architectures):
        raise ConfigError("models.num_architectures must equal len(models.architectures).")

    for field in (
        "wireless.average_channel_gain_range",
        "computation.cpu_frequency_hz_range",
        "computation.compute_factor_range",
    ):
        value = _get(config, field)
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(item, (int, float)) and item > 0 for item in value)
            or value[0] > value[1]
        ):
            raise ConfigError(f"{field} must be a positive [min, max] pair.")

    quantization_bits = _get(config, "distillation.quantization_bits")
    overhead_bits = _get(config, "distillation.protocol_overhead_bits")
    if not isinstance(quantization_bits, int) or quantization_bits <= 0:
        raise ConfigError("distillation.quantization_bits must be positive.")
    if not isinstance(overhead_bits, int) or overhead_bits < 0:
        raise ConfigError("distillation.protocol_overhead_bits cannot be negative.")

    cycles = _get(config, "computation.cycles_per_sample_by_arch")
    if not isinstance(cycles, Mapping):
        raise ConfigError("computation.cycles_per_sample_by_arch must be a mapping.")
    missing_cycles = sorted(set(architectures) - set(cycles))
    if missing_cycles:
        raise ConfigError(f"Missing cycles-per-sample entries: {missing_cycles}")
    if not all(isinstance(value, (int, float)) and value > 0 for value in cycles.values()):
        raise ConfigError("All cycles-per-sample values must be positive.")

    concentration = _get(
        config, "resource_allocation.random_bandwidth.dirichlet_concentration"
    )
    if not isinstance(concentration, (int, float)) or concentration <= 0:
        raise ConfigError("Random bandwidth Dirichlet concentration must be positive.")

    bnb_checks = {
        "resource_allocation.bnb.relative_gap": lambda v: isinstance(
            v, (int, float)
        )
        and v >= 0,
        "resource_allocation.bnb.max_nodes": lambda v: isinstance(v, int) and v > 0,
        "resource_allocation.bnb.timeout_s": lambda v: isinstance(v, (int, float))
        and v > 0,
    }
    for field, predicate in bnb_checks.items():
        value = _get(config, field)
        if not predicate(value):
            raise ConfigError(f"Invalid value for {field}: {value!r}")

    sca_checks = {
        "resource_allocation.sca.max_iterations": lambda v: isinstance(v, int)
        and v > 0,
        "resource_allocation.sca.tolerance": lambda v: isinstance(v, (int, float))
        and v > 0,
        "resource_allocation.sca.beta_floor": lambda v: isinstance(v, (int, float))
        and v >= 0,
    }
    for field, predicate in sca_checks.items():
        value = _get(config, field)
        if not predicate(value):
            raise ConfigError(f"Invalid value for {field}: {value!r}")
    if _get(config, "resource_allocation.sca.initialization") != "equal":
        raise ConfigError("resource_allocation.sca.initialization must be equal.")
    solver = _get(config, "resource_allocation.sca.solver")
    if not isinstance(solver, str) or not solver.strip():
        raise ConfigError("resource_allocation.sca.solver must be a nonempty string.")

    num_clients = _get(config, "data.num_clients")
    clients_per_class = _get(config, "data.clients_per_class")
    per_domain = _get(config, "data.clients_per_class_per_domain")
    domain_sizes = _get(config, "data.clients_per_domain_group")
    class_range = _get(config, "data.classes_per_client_range")
    min_active_fraction = _get(config, "data.min_active_class_fraction")
    max_dominant_fraction = _get(config, "data.max_dominant_class_fraction")
    num_domains = _get(config, "data.num_domain_groups")
    if not isinstance(clients_per_class, int) or not 1 <= clients_per_class <= num_clients:
        raise ConfigError("data.clients_per_class must be in [1, data.num_clients].")
    if (
        not isinstance(per_domain, list)
        or len(per_domain) != num_domains
        or not all(isinstance(v, int) and v >= 0 for v in per_domain)
        or sum(per_domain) != clients_per_class
    ):
        raise ConfigError(
            "data.clients_per_class_per_domain must contain one nonnegative count "
            "per domain and sum to data.clients_per_class."
        )
    if (
        not isinstance(domain_sizes, list)
        or len(domain_sizes) != num_domains
        or not all(isinstance(v, int) and v > 0 for v in domain_sizes)
        or sum(domain_sizes) != num_clients
    ):
        raise ConfigError(
            "data.clients_per_domain_group must contain positive counts summing to "
            "data.num_clients."
        )
    if any(quota > size for quota, size in zip(per_domain, domain_sizes)):
        raise ConfigError("Per-domain class support exceeds the corresponding domain size.")
    if (
        not isinstance(class_range, list)
        or len(class_range) != 2
        or not all(isinstance(v, int) for v in class_range)
        or not 1 <= class_range[0] <= class_range[1] <= _get(config, "data.num_classes")
    ):
        raise ConfigError("data.classes_per_client_range must be a valid [min, max] pair.")
    if min_active_fraction > max_dominant_fraction:
        raise ConfigError(
            "data.min_active_class_fraction cannot exceed "
            "data.max_dominant_class_fraction."
        )


def validate_method_compatibility(config: Mapping[str, Any]) -> None:
    teacher_method = _get(config, "teacher_selection.method")
    if teacher_method not in TEACHER_METHODS:
        raise ConfigError(f"Unknown teacher_selection.method: {teacher_method}")
    if teacher_method == "fixed_oracle":
        if not _contains_path(config, "teacher_selection.oracle_assignment_path"):
            raise ConfigError(
                "fixed_oracle requires teacher_selection.oracle_assignment_path."
            )
        oracle_path = _get(config, "teacher_selection.oracle_assignment_path")
        if not isinstance(oracle_path, str) or not oracle_path.strip():
            raise ConfigError("oracle_assignment_path must be a nonempty string.")
        oracle_lambda = _get(config, "teacher_selection.oracle_lambda")
        if not isinstance(oracle_lambda, (int, float)) or oracle_lambda <= 0:
            raise ConfigError("teacher_selection.oracle_lambda must be positive.")

    tie_breaking = _get(config, "teacher_selection.tie_breaking")
    if tie_breaking != "lowest_client_id":
        raise ConfigError("M3 supports tie_breaking=lowest_client_id only.")
    prediction_source = _get(config, "teacher_selection.prediction_source")
    if prediction_source not in {"cached_logits", "classwise_predictions"}:
        raise ConfigError(
            "teacher_selection.prediction_source must be cached_logits or "
            "classwise_predictions."
        )

    if _get(config, "training.optimizer") != "sgd":
        raise ConfigError("M4 requires training.optimizer=sgd.")
    momentum = _get(config, "training.momentum")
    if not isinstance(momentum, (int, float)) or not 0 <= momentum < 1:
        raise ConfigError("training.momentum must be in [0, 1).")
    if _get(config, "training.weight_decay") != 0:
        raise ConfigError("M4 requires training.weight_decay=0.")
    if _get(config, "training.scheduler") != "constant":
        raise ConfigError("M4 requires training.scheduler=constant.")
    if _get(config, "distillation.supervised_loss") != "squared_error":
        raise ConfigError("M4 requires squared_error supervised loss.")
    if _get(config, "distillation.supervised_target") != "one_hot":
        raise ConfigError("M4 requires one_hot supervised targets.")
    if (
        _get(config, "distillation.squared_loss_reduction")
        != "sample_mean_squared_norm"
    ):
        raise ConfigError(
            "M4 requires squared_loss_reduction=sample_mean_squared_norm."
        )
    if _get(config, "distillation.kd_loss") != "logits_mse":
        raise ConfigError("M4 requires logits_mse KD loss.")
    if _get(config, "distillation.logits_representation") != "raw":
        raise ConfigError("M4 requires raw logits without temperature or softmax.")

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
