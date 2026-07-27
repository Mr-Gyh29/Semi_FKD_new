"""Seed a longer compatible sweep from completed shorter-run checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from src.config.loader import compute_warmup_config_hash, load_yaml


def seed_sweep_checkpoints(
    source_manifest: str | Path,
    target_manifest: str | Path,
) -> dict[str, Any]:
    source = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
    target = json.loads(Path(target_manifest).read_text(encoding="utf-8"))
    source_jobs = {
        (job["method_id"], job["case_id"], int(job["seed"])): job
        for job in source["jobs"]
    }
    records = []
    for target_job in target["jobs"]:
        key = (
            target_job["method_id"],
            target_job["case_id"],
            int(target_job["seed"]),
        )
        if key not in source_jobs:
            raise ValueError(f"No source checkpoint job matches {key!r}.")
        source_job = source_jobs[key]
        source_config = load_yaml(source_job["config_path"])
        target_config = load_yaml(target_job["config_path"])
        if compute_warmup_config_hash(source_config) != compute_warmup_config_hash(
            target_config
        ):
            raise ValueError(f"Warm-up state is incompatible for {key!r}.")

        source_checkpoint = Path(source_job["expected_run_dir"]) / "checkpoint_last.pt"
        if not source_checkpoint.exists():
            raise FileNotFoundError(f"Source checkpoint is missing: {source_checkpoint}")
        payload = torch.load(source_checkpoint, map_location="cpu")
        completed = int(payload["completed_rounds"])
        target_rounds = int(target_config["training"]["rounds"])
        if completed <= 0 or completed >= target_rounds:
            raise ValueError(
                f"Source completed_rounds={completed} must be below "
                f"target rounds={target_rounds} for {key!r}."
            )

        target_dir = Path(target_job["expected_run_dir"])
        target_checkpoint = target_dir / "checkpoint_last.pt"
        if target_checkpoint.exists():
            status = "already_seeded"
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_checkpoint, target_checkpoint)
            status = "seeded"
        records.append(
            {
                "method_id": key[0],
                "case_id": key[1],
                "seed": key[2],
                "completed_rounds": completed,
                "target_rounds": target_rounds,
                "target_checkpoint": str(target_checkpoint),
                "status": status,
            }
        )
    return {"seeded_jobs": len(records), "jobs": records}
