from __future__ import annotations

import copy

import pytest

from src.config.loader import ConfigError, load_yaml
from src.config.validation import validate_config


def _default_config():
    return load_yaml("configs/default.yaml")


def test_default_config_validates():
    validate_config(_default_config())


def test_missing_required_field_fails():
    config = _default_config()
    del config["training"]["rounds"]
    with pytest.raises(ConfigError, match="training.rounds"):
        validate_config(config)


def test_forbidden_temperature_fails():
    config = _default_config()
    config["distillation"]["temperature"] = 1.0
    with pytest.raises(ConfigError, match="distillation.temperature"):
        validate_config(config)


def test_unresolved_tbd_fails():
    config = _default_config()
    config["training"]["optimizer"] = "TBD"
    with pytest.raises(ConfigError, match="training.optimizer"):
        validate_config(config)


def test_invalid_null_fails():
    config = _default_config()
    config["training"]["optimizer"] = None
    with pytest.raises(ConfigError, match="training.optimizer"):
        validate_config(config)


def test_invalid_rounds_fails():
    config = _default_config()
    config["training"]["rounds"] = 0
    with pytest.raises(ConfigError, match="training.rounds"):
        validate_config(config)


def test_invalid_bandwidth_fails():
    config = _default_config()
    config["wireless"]["total_bandwidth_hz"] = 0
    with pytest.raises(ConfigError, match="wireless.total_bandwidth_hz"):
        validate_config(config)


def test_csi_method_mismatch_fails():
    config = _default_config()
    config["wireless"]["csi_mode"] = "statistical"
    config["resource_allocation"]["method"] = "proposed_instantaneous"
    with pytest.raises(ConfigError, match="incompatible"):
        validate_config(config)


def test_il_may_share_global_distillation_weight_config():
    config = _default_config()
    config["teacher_selection"]["method"] = "independent_local"
    config["distillation"]["weight"] = 0.5
    validate_config(config)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("bnb", "relative_gap", -1.0e-6),
        ("bnb", "max_nodes", 0),
        ("bnb", "timeout_s", 0),
        ("sca", "max_iterations", 0),
        ("sca", "tolerance", 0),
        ("sca", "beta_floor", -1.0e-8),
        ("sca", "initialization", "random"),
        ("sca", "solver", ""),
    ],
)
def test_invalid_m7_solver_config_fails(section, field, value):
    config = _default_config()
    config["resource_allocation"][section][field] = value
    with pytest.raises(ConfigError, match=f"resource_allocation.{section}.{field}"):
        validate_config(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [("checkpoint_interval", 0), ("save_checkpoints", "yes")],
)
def test_invalid_checkpoint_config_fails(field, value):
    config = _default_config()
    config["logging"][field] = value
    with pytest.raises(ConfigError, match=f"logging.{field}"):
        validate_config(config)


def test_invalid_class_fraction_interval_fails():
    config = _default_config()
    config["data"]["min_active_class_fraction"] = 0.8
    config["data"]["max_dominant_class_fraction"] = 0.7
    with pytest.raises(ConfigError, match="cannot exceed"):
        validate_config(config)
