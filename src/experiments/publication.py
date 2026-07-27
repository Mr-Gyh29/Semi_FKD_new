"""Deduplicate figure-level jobs into shared semantic publication runs."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.config.loader import (
    compute_config_hash,
    compute_semantic_config_hash,
    load_yaml,
)
from src.config.validation import validate_config
from src.experiments.sweep import SweepJob, execute_jobs, expand_sweep, expected_run_dir


def _storage_method(config: dict[str, Any]) -> str:
    teacher = str(config["teacher_selection"]["method"])
    resource = str(config["resource_allocation"]["method"])
    return f"{teacher}__{resource}"


def build_publication_plan(
    figure_config_paths: Iterable[str | Path],
    *,
    output_root: str | Path,
    plan_root: str | Path,
) -> dict[str, Any]:
    figure_paths = [Path(path).resolve() for path in figure_config_paths]
    if not figure_paths:
        raise ValueError("At least one figure config is required.")
    output = Path(output_root).resolve()
    plan = Path(plan_root).resolve()
    config_dir = plan / "configs"
    figure_manifest_root = plan / "figure_manifests"
    config_dir.mkdir(parents=True, exist_ok=True)
    figure_manifest_root.mkdir(parents=True, exist_ok=True)

    consumers_by_semantic: dict[str, list[dict[str, Any]]] = {}
    source_config_by_semantic: dict[str, dict[str, Any]] = {}
    figure_templates: dict[str, dict[str, Any]] = {}
    total_figure_jobs = 0
    with tempfile.TemporaryDirectory(dir=plan) as temporary:
        temporary_root = Path(temporary)
        for figure_path in figure_paths:
            manifest, jobs = expand_sweep(
                figure_path,
                output_root=output,
                jobs_root=temporary_root / figure_path.stem,
            )
            figure_id = str(manifest["figure_id"])
            if figure_id in figure_templates:
                raise ValueError(f"Duplicate figure.id in publication plan: {figure_id}")
            figure_templates[figure_id] = manifest
            total_figure_jobs += len(jobs)
            for job in jobs:
                config = load_yaml(job.config_path)
                semantic_hash = compute_semantic_config_hash(config)
                source_config_by_semantic.setdefault(semantic_hash, config)
                consumers_by_semantic.setdefault(semantic_hash, []).append(
                    {
                        **asdict(job),
                        "semantic_hash": semantic_hash,
                    }
                )

    unique_jobs: list[SweepJob] = []
    shared_run_by_semantic: dict[str, dict[str, Any]] = {}
    for index, semantic_hash in enumerate(sorted(source_config_by_semantic)):
        config = source_config_by_semantic[semantic_hash]
        storage_method = _storage_method(config)
        seed = int(config["experiment"]["seeds"][0])
        config["experiment"].update(
            {
                "name": "publication_runs",
                "figure_id": "publication_runs",
                "method_id": storage_method,
                "method_label": storage_method,
                "sweep_parameter": "semantic_config",
                "sweep_value": semantic_hash,
                "sweep_case": semantic_hash,
                "repetitions": 1,
            }
        )
        config["logging"]["output_root"] = str(output)
        validate_config(config)
        config_hash = compute_config_hash(config)
        config_path = config_dir / f"{semantic_hash}.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=True)
        run_dir = expected_run_dir(config, config_hash)
        job = SweepJob(
            index=index,
            figure_id="publication_runs",
            method_id=storage_method,
            method_label=storage_method,
            seed=seed,
            sweep_parameter="semantic_config",
            sweep_value=semantic_hash,
            case_id=semantic_hash,
            config_hash=config_hash,
            config_path=str(config_path),
            expected_run_dir=str(run_dir),
        )
        unique_jobs.append(job)
        shared_run_by_semantic[semantic_hash] = asdict(job)

    figure_manifests = {}
    for figure_id, template in figure_templates.items():
        mapped_jobs = []
        for semantic_hash, consumers in consumers_by_semantic.items():
            shared = shared_run_by_semantic[semantic_hash]
            for consumer in consumers:
                if consumer["figure_id"] != figure_id:
                    continue
                mapped = dict(consumer)
                mapped["config_path"] = shared["config_path"]
                mapped["config_hash"] = shared["config_hash"]
                mapped["expected_run_dir"] = shared["expected_run_dir"]
                mapped_jobs.append(mapped)
        mapped_jobs.sort(key=lambda item: int(item["index"]))
        figure_manifest = {
            **{key: value for key, value in template.items() if key != "jobs"},
            "publication_plan": str(plan / "publication_plan.json"),
            "jobs": mapped_jobs,
        }
        manifest_dir = figure_manifest_root / figure_id
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(figure_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        figure_manifests[figure_id] = str(manifest_path)

    publication_plan = {
        "output_root": str(output),
        "plan_root": str(plan),
        "figure_configs": [str(path) for path in figure_paths],
        "total_figure_jobs": total_figure_jobs,
        "unique_training_jobs": len(unique_jobs),
        "saved_training_jobs": total_figure_jobs - len(unique_jobs),
        "unique_jobs": [
            {
                **asdict(job),
                "consumer_count": len(consumers_by_semantic[job.case_id]),
                "consumers": consumers_by_semantic[job.case_id],
            }
            for job in unique_jobs
        ],
        "figure_manifests": figure_manifests,
    }
    plan_path = plan / "publication_plan.json"
    plan_path.write_text(
        json.dumps(publication_plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return publication_plan


def execute_publication_plan(
    publication_plan: dict[str, Any],
    *,
    dry_run: bool,
    overwrite: bool,
    download: bool,
    max_runs: int | None = None,
) -> list[dict[str, Any]]:
    jobs = [
        SweepJob(
            **{
                key: value
                for key, value in item.items()
                if key in SweepJob.__dataclass_fields__
            }
        )
        for item in publication_plan["unique_jobs"]
    ]
    return execute_jobs(
        jobs,
        dry_run=dry_run,
        overwrite=overwrite,
        download=download,
        max_runs=max_runs,
    )
