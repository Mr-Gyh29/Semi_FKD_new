"""Run artifact helpers for M0 dry runs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml


class ArtifactError(RuntimeError):
    """Raised when run artifact creation fails."""


def _seed_label(config: Mapping[str, Any]) -> str:
    seeds = config.get("experiment", {}).get("seeds", [])
    if len(seeds) == 1:
        return f"seed_{seeds[0]}"
    return "seeds_" + "_".join(str(seed) for seed in seeds)


def prepare_run_dir(
    config: Mapping[str, Any],
    config_hash: str,
    dry_run: bool,
    resume: bool,
    overwrite: bool,
) -> Path:
    """Create the run artifact directory using deterministic M0 layout."""

    output_root = Path(config["logging"]["output_root"])
    experiment = config["experiment"]
    experiment_name = str(experiment["name"])
    method = str(experiment.get("method_id", config["resource_allocation"]["method"]))
    sweep_case = experiment.get("sweep_case")
    prefix = "dry_run" if dry_run else "run"
    run_dir = output_root / prefix / experiment_name / method
    if sweep_case is not None:
        run_dir = run_dir / str(sweep_case)
    run_dir = run_dir / _seed_label(config) / config_hash

    if run_dir.exists():
        if overwrite:
            shutil.rmtree(run_dir)
        elif not resume:
            raise ArtifactError(
                f"Output directory already exists: {run_dir}. Use --resume or --overwrite."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_config_artifacts(
    run_dir: str | Path,
    source_config_path: str | Path,
    resolved_config: Mapping[str, Any],
) -> None:
    """Write source and resolved config artifacts."""

    run_path = Path(run_dir)
    source_path = Path(source_config_path)
    if source_path.exists():
        shutil.copyfile(source_path, run_path / "config_source.yaml")
    else:
        raise ArtifactError(f"Source config path does not exist: {source_path}")
    with (run_path / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(resolved_config), handle, sort_keys=True)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip()


def write_run_metadata(run_dir: str | Path, metadata: Mapping[str, Any]) -> None:
    """Write metadata as JSON."""

    payload = dict(metadata)
    payload.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    payload.setdefault("python", sys.version)
    payload.setdefault("git_commit", _git_commit())
    with (Path(run_dir) / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def build_run_summary(
    config: Mapping[str, Any],
    config_hash: str,
    run_dir: str | Path,
) -> dict[str, Any]:
    """Build the dry-run console summary."""

    return {
        "experiment": config["experiment"]["name"],
        "seeds": config["experiment"]["seeds"],
        "dataset": config["data"]["dataset"],
        "num_clients": config["data"]["num_clients"],
        "num_classes": config["data"]["num_classes"],
        "teacher_selection": config["teacher_selection"]["method"],
        "resource_allocation": config["resource_allocation"]["method"],
        "csi_mode": config["wireless"]["csi_mode"],
        "output_directory": str(run_dir),
        "config_hash": config_hash,
        "validation_status": "passed",
    }
