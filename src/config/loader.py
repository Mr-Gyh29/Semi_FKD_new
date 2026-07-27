"""YAML config loading and CLI override utilities for M0 dry runs."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

try:
    import yaml
except ImportError as exc:  # pragma: no cover - environment issue
    raise RuntimeError("PyYAML is required for config loading.") from exc


class ConfigError(ValueError):
    """Raised when configuration loading, parsing, or validation fails."""


_HASH_EXCLUDED_PATHS = {
    ("logging", "output_root"),
    ("runtime", "device"),
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read one YAML file and return a plain dictionary."""

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config path does not exist: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config {config_path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Top-level config must be a mapping: {config_path}")
    return loaded


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input."""

    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value into a YAML-compatible Python value."""

    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid override value {raw!r}: {exc}") from exc


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    if not dotted_key:
        raise ConfigError("Override key cannot be empty.")
    parts = dotted_key.split(".")
    current: dict[str, Any] = config
    for part in parts[:-1]:
        if not part:
            raise ConfigError(f"Invalid override key: {dotted_key}")
        next_value = current.get(part)
        if next_value is None:
            next_value = {}
            current[part] = next_value
        if not isinstance(next_value, dict):
            raise ConfigError(
                f"Cannot set nested override {dotted_key!r}; {part!r} is not a mapping."
            )
        current = next_value
    leaf = parts[-1]
    if not leaf:
        raise ConfigError(f"Invalid override key: {dotted_key}")
    current[leaf] = value


def apply_set_overrides(config: Mapping[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply repeated dotted-key CLI overrides like training.rounds=3."""

    resolved = copy.deepcopy(dict(config))
    for override in overrides:
        if "=" not in override:
            raise ConfigError(f"Override must use key=value syntax: {override}")
        key, raw_value = override.split("=", 1)
        _set_dotted(resolved, key.strip(), parse_override_value(raw_value.strip()))
    return resolved


def apply_cli_overrides(config: Mapping[str, Any], args: Any) -> dict[str, Any]:
    """Apply CLI fields in a fixed M0 order."""

    resolved = copy.deepcopy(dict(config))
    if getattr(args, "seed", None) is not None:
        seed = int(args.seed)
        _set_dotted(resolved, "experiment.seeds", [seed])
        for field in (
            "seed_data",
            "seed_model",
            "seed_channel",
            "seed_teacher",
            "seed_bandwidth",
        ):
            _set_dotted(resolved, f"randomness.{field}", seed)
    if getattr(args, "device", None) is not None:
        _set_dotted(resolved, "runtime.device", args.device)
    if getattr(args, "output_dir", None):
        _set_dotted(resolved, "logging.output_root", args.output_dir)
    overrides = getattr(args, "set", None) or []
    return apply_set_overrides(resolved, overrides)


def canonicalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a stable config copy for hashing."""

    def walk(value: Any, path: tuple[str, ...]) -> Any:
        if path in _HASH_EXCLUDED_PATHS:
            return None
        if isinstance(value, Mapping):
            result = {}
            for key in sorted(value.keys()):
                child_path = path + (str(key),)
                if child_path in _HASH_EXCLUDED_PATHS:
                    continue
                result[str(key)] = walk(value[key], child_path)
            return result
        if isinstance(value, list):
            return [walk(item, path) for item in value]
        return value

    return walk(config, ())


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a short hash from the canonical resolved config."""

    canonical = canonicalize_config(config)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def compute_warmup_config_hash(config: Mapping[str, Any]) -> str:
    """Hash exactly the state that can affect the pre-KD warm-up snapshot."""

    training = copy.deepcopy(dict(config["training"]))
    training.pop("rounds", None)
    distillation = config["distillation"]
    payload = {
        "runtime_seed": list(config["experiment"]["seeds"]),
        "randomness": {
            "seed_data": config["randomness"]["seed_data"],
            "seed_model": config["randomness"]["seed_model"],
        },
        "data": copy.deepcopy(dict(config["data"])),
        "models": copy.deepcopy(dict(config["models"])),
        "training": training,
        "supervised_objective": {
            "loss": distillation["supervised_loss"],
            "target": distillation["supervised_target"],
            "reduction": distillation["squared_loss_reduction"],
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def compute_semantic_config_hash(config: Mapping[str, Any]) -> str:
    """Hash only fields that can affect raw training and evaluation records."""

    canonical = canonicalize_config(config)
    experiment = canonical.get("experiment", {})
    canonical["experiment"] = {
        "seeds": experiment.get("seeds", []),
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_resolved_config(config_path: str | Path, args: Any) -> dict[str, Any]:
    """Load one config file and apply CLI overrides."""

    source = load_yaml(config_path)
    return apply_cli_overrides(source, args)
