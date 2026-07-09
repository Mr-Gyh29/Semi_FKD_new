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


def test_il_distillation_rule():
    config = _default_config()
    config["teacher_selection"]["method"] = "independent_local"
    config["distillation"]["weight"] = 0.5
    with pytest.raises(ConfigError, match="distillation.weight=0"):
        validate_config(config)

    valid = copy.deepcopy(config)
    valid["distillation"]["weight"] = 0
    validate_config(valid)
