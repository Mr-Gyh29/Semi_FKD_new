from __future__ import annotations

from argparse import Namespace

import pytest

from src.config.loader import (
    ConfigError,
    apply_set_overrides,
    compute_config_hash,
    compute_semantic_config_hash,
    compute_warmup_config_hash,
    deep_merge,
    load_resolved_config,
    load_yaml,
    parse_override_value,
)


def test_load_yaml_returns_plain_dict():
    config = load_yaml("configs/default.yaml")
    assert isinstance(config, dict)
    assert config["experiment"]["name"] == "default"


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}, "c": 2}
    override = {"a": {"d": 3}}
    merged = deep_merge(base, override)
    assert merged == {"a": {"b": 1, "d": 3}, "c": 2}
    assert base == {"a": {"b": 1}, "c": 2}
    assert override == {"a": {"d": 3}}


def test_parse_override_value_scalars():
    assert parse_override_value("true") is True
    assert parse_override_value("false") is False
    assert parse_override_value("32") == 32
    assert parse_override_value("0.5") == 0.5
    assert parse_override_value("hello") == "hello"
    assert parse_override_value("null") is None


def test_parse_override_value_lists():
    assert parse_override_value("[1,2]") == [1, 2]
    assert parse_override_value("[2026,2027,2028]") == [2026, 2027, 2028]


def test_apply_set_overrides_nested_key():
    config = {"training": {"rounds": 200}}
    resolved = apply_set_overrides(config, ["training.rounds=3"])
    assert resolved["training"]["rounds"] == 3
    assert config["training"]["rounds"] == 200


def test_apply_set_overrides_rejects_missing_equals():
    with pytest.raises(ConfigError):
        apply_set_overrides({}, ["training.rounds"])


def test_compute_config_hash_is_stable():
    config = load_yaml("configs/default.yaml")
    assert compute_config_hash(config) == compute_config_hash(config)


def test_compute_config_hash_ignores_output_dir():
    args_a = Namespace(
        seed=None,
        device=None,
        output_dir="/tmp/a",
        set=[],
    )
    args_b = Namespace(
        seed=None,
        device=None,
        output_dir="/tmp/b",
        set=[],
    )
    config_a = load_resolved_config("configs/default.yaml", args_a)
    config_b = load_resolved_config("configs/default.yaml", args_b)
    assert compute_config_hash(config_a) == compute_config_hash(config_b)


def test_semantic_hash_ignores_figure_metadata_but_not_training_values():
    config = load_yaml("configs/default.yaml")
    first = compute_semantic_config_hash(config)
    config["experiment"].update(
        {
            "name": "another_figure",
            "figure_id": "fig99",
            "method_id": "display_only",
            "method_label": "Display Only",
            "sweep_parameter": "metadata",
            "sweep_value": "metadata",
            "sweep_case": "metadata",
        }
    )
    assert compute_semantic_config_hash(config) == first
    config["wireless"]["total_bandwidth_hz"] *= 2
    assert compute_semantic_config_hash(config) != first


def test_warmup_hash_ignores_teacher_resource_and_training_rounds():
    config = load_yaml("configs/default.yaml")
    first = compute_warmup_config_hash(config)
    config["teacher_selection"]["method"] = "random_teacher"
    config["resource_allocation"]["method"] = "instantaneous_equal_bandwidth"
    config["wireless"]["total_bandwidth_hz"] *= 2
    config["training"]["rounds"] = 5
    assert compute_warmup_config_hash(config) == first

    config["training"]["warmup_rounds"] = 1
    assert compute_warmup_config_hash(config) != first
