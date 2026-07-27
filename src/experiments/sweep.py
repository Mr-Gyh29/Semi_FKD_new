"""Expand one figure specification into isolated experiment jobs."""

from __future__ import annotations

import copy
import json
import os
import queue
import re
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from src.config.loader import (
    ConfigError,
    compute_config_hash,
    compute_warmup_config_hash,
    load_yaml,
)
from src.config.validation import validate_config


@dataclass(frozen=True)
class SweepJob:
    index: int
    figure_id: str
    method_id: str
    method_label: str
    seed: int
    sweep_parameter: Optional[str]
    sweep_value: Any
    case_id: str
    config_hash: str
    config_path: str
    expected_run_dir: str


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if not parts or any(not part for part in parts):
        raise ConfigError(f"Invalid dotted override: {dotted_key!r}")
    current = config
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot descend through non-mapping field {part!r}.")
        current = child
    current[parts[-1]] = copy.deepcopy(value)


def _apply_dotted(config: dict[str, Any], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        _set_dotted(config, str(key), value)


def _slug(value: Any) -> str:
    text = "default" if value is None else str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-.")
    return text or "default"


def _cases(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    sweep = spec.get("sweep")
    if not sweep:
        return [{"id": "default", "value": None, "overrides": {}}]
    if not isinstance(sweep, Mapping) or not sweep.get("parameter"):
        raise ConfigError("sweep must define a dotted parameter.")
    if "cases" in sweep:
        cases = sweep["cases"]
        if not isinstance(cases, list) or not cases:
            raise ConfigError("sweep.cases must be a nonempty list.")
        normalized = []
        for index, case in enumerate(cases):
            if not isinstance(case, Mapping) or "value" not in case:
                raise ConfigError("Every sweep case must be a mapping with value.")
            normalized.append(
                {
                    "id": str(case.get("id", f"case_{index}")),
                    "value": case["value"],
                    "overrides": dict(case.get("overrides", {})),
                }
            )
        return normalized
    values = sweep.get("values")
    if not isinstance(values, list) or not values:
        raise ConfigError("sweep.values must be a nonempty list.")
    return [
        {"id": _slug(value), "value": value, "overrides": {}} for value in values
    ]


def expected_run_dir(config: Mapping[str, Any], config_hash: str) -> Path:
    experiment = config["experiment"]
    seed = int(experiment["seeds"][0])
    method_id = str(experiment["method_id"])
    case_id = str(experiment.get("sweep_case", "default"))
    return (
        Path(config["logging"]["output_root"])
        / "run"
        / str(experiment["figure_id"])
        / method_id
        / case_id
        / f"seed_{seed}"
        / config_hash
    )


def expand_sweep(
    figure_config_path: str | Path,
    *,
    output_root: str | Path | None = None,
    jobs_root: str | Path | None = None,
) -> tuple[dict[str, Any], list[SweepJob]]:
    figure_path = Path(figure_config_path).resolve()
    spec = load_yaml(figure_path)
    base_value = spec.get("base_config")
    if not base_value:
        raise ConfigError("Figure config must define base_config.")
    base_path = Path(str(base_value))
    if not base_path.is_absolute():
        candidate = (figure_path.parent / base_path).resolve()
        base_path = candidate if candidate.exists() else Path(str(base_value)).resolve()
    base = load_yaml(base_path)
    figure = spec.get("figure", {})
    figure_id = str(figure.get("id", "")).strip()
    if not figure_id:
        raise ConfigError("figure.id must be nonempty.")
    methods = spec.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ConfigError("methods must be a nonempty list.")
    seeds = spec.get("seeds", base["experiment"]["seeds"])
    if not isinstance(seeds, list) or not seeds or not all(
        isinstance(seed, int) for seed in seeds
    ):
        raise ConfigError("seeds must be a nonempty integer list.")
    fixed = spec.get("fixed", {})
    if not isinstance(fixed, Mapping):
        raise ConfigError("fixed must be a dotted-key mapping.")
    sweep = spec.get("sweep") or {}
    sweep_parameter = sweep.get("parameter")
    root = Path(output_root or base["logging"]["output_root"]).resolve()
    manifest_root = Path(jobs_root or root / "manifests" / figure_id).resolve()
    config_dir = manifest_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[SweepJob] = []
    index = 0
    for method in methods:
        if not isinstance(method, Mapping) or not method.get("id"):
            raise ConfigError("Every method must define id, label, and overrides.")
        method_id = str(method["id"])
        method_label = str(method.get("label", method_id))
        method_overrides = method.get("overrides", {})
        if not isinstance(method_overrides, Mapping):
            raise ConfigError(f"Method {method_id!r} overrides must be a mapping.")
        for case in _cases(spec):
            for seed in seeds:
                config = copy.deepcopy(base)
                _apply_dotted(config, fixed)
                _apply_dotted(config, method_overrides)
                if sweep_parameter is not None:
                    _set_dotted(config, str(sweep_parameter), case["value"])
                _apply_dotted(config, case["overrides"])
                config["experiment"].update(
                    {
                        "name": figure_id,
                        "figure_id": figure_id,
                        "method_id": method_id,
                        "method_label": method_label,
                        "sweep_parameter": sweep_parameter or "",
                        "sweep_value": (
                            case["value"] if case["value"] is not None else "default"
                        ),
                        "sweep_case": case["id"],
                        "seeds": [seed],
                        "repetitions": 1,
                    }
                )
                for field in config["randomness"]:
                    config["randomness"][field] = seed
                config["logging"]["output_root"] = str(root)
                validate_config(config)
                config_hash = compute_config_hash(config)
                config_path = config_dir / f"{index:04d}_{method_id}_{case['id']}_seed_{seed}.yaml"
                with config_path.open("w", encoding="utf-8") as handle:
                    yaml.safe_dump(config, handle, sort_keys=True)
                jobs.append(
                    SweepJob(
                        index=index,
                        figure_id=figure_id,
                        method_id=method_id,
                        method_label=method_label,
                        seed=seed,
                        sweep_parameter=str(sweep_parameter) if sweep_parameter else None,
                        sweep_value=(
                            case["value"] if case["value"] is not None else "default"
                        ),
                        case_id=str(case["id"]),
                        config_hash=config_hash,
                        config_path=str(config_path),
                        expected_run_dir=str(expected_run_dir(config, config_hash)),
                    )
                )
                index += 1
    manifest = {
        "figure_config": str(figure_path),
        "base_config": str(base_path),
        "figure_id": figure_id,
        "output_root": str(root),
        "jobs": [asdict(job) for job in jobs],
    }
    manifest_path = manifest_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest, jobs


def execute_jobs(
    jobs: list[SweepJob],
    *,
    dry_run: bool,
    overwrite: bool,
    download: bool,
    max_runs: int | None = None,
    warmup_cache_root: str | Path | None = None,
    gpu_ids: list[str] | None = None,
    max_parallel: int | None = None,
) -> list[dict[str, Any]]:
    selected = jobs if max_runs is None else jobs[:max_runs]
    if max_parallel is not None and max_parallel < 1:
        raise ValueError("max_parallel must be at least 1.")
    if gpu_ids is not None and not gpu_ids:
        raise ValueError("gpu_ids must not be empty when provided.")
    if gpu_ids is None and max_parallel not in (None, 1):
        raise ValueError("Parallel execution requires explicit gpu_ids.")

    workers = list(gpu_ids or [None])
    if max_parallel is not None:
        workers = workers[:max_parallel]
    if not workers:
        raise ValueError("No GPU workers are available after applying max_parallel.")

    if warmup_cache_root is not None and not dry_run:
        _prepare_warmup_checkpoints(
            selected,
            Path(warmup_cache_root).resolve(),
            download=download,
            gpu_id=workers[0],
        )

    if len(workers) == 1:
        outcomes = []
        for job in selected:
            outcome = _execute_job(
                job,
                dry_run=dry_run,
                overwrite=overwrite,
                download=download,
                warmup_cache_root=warmup_cache_root,
                gpu_id=workers[0],
            )
            outcomes.append(outcome)
            if outcome["status"] in {"failed", "locked"}:
                break
        return outcomes

    pending: queue.Queue[SweepJob] = queue.Queue()
    for job in selected:
        pending.put(job)
    outcomes = []
    outcomes_lock = threading.Lock()
    stop = threading.Event()

    def worker(gpu_id: str | None) -> None:
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            try:
                outcome = _execute_job(
                    job,
                    dry_run=dry_run,
                    overwrite=overwrite,
                    download=download,
                    warmup_cache_root=warmup_cache_root,
                    gpu_id=gpu_id,
                )
                with outcomes_lock:
                    outcomes.append(outcome)
                if outcome["status"] in {"failed", "locked"}:
                    stop.set()
            finally:
                pending.task_done()

    threads = [
        threading.Thread(target=worker, args=(gpu_id,), daemon=False)
        for gpu_id in workers
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sorted(outcomes, key=lambda item: item["index"])


def _warmup_checkpoint_for_job(
    job: SweepJob, warmup_cache_root: str | Path
) -> Path:
    job_config = load_yaml(job.config_path)
    warmup_hash = compute_warmup_config_hash(job_config)
    return Path(warmup_cache_root).resolve() / warmup_hash / "checkpoint_last.pt"


def _subprocess_environment(gpu_id: str | None) -> dict[str, str]:
    environment = os.environ.copy()
    if gpu_id is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return environment


def _run_command(command: list[str], gpu_id: str | None) -> subprocess.CompletedProcess:
    if gpu_id is None:
        return subprocess.run(command, check=False)
    return subprocess.run(
        command,
        check=False,
        env=_subprocess_environment(gpu_id),
    )


def _acquire_lock(lock_path: Path, gpu_id: str | None) -> int | None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(
        descriptor,
        f"pid={os.getpid()} gpu={gpu_id if gpu_id is not None else 'default'}\n".encode(),
    )
    return descriptor


def _prepare_warmup_checkpoints(
    jobs: list[SweepJob],
    warmup_cache_root: Path,
    *,
    download: bool,
    gpu_id: str | None,
) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "prepare_warmup.py"
    checkpoints: dict[Path, str] = {}
    for job in jobs:
        checkpoint = _warmup_checkpoint_for_job(job, warmup_cache_root)
        checkpoints.setdefault(checkpoint, job.config_path)
    for checkpoint, config_path in checkpoints.items():
        if checkpoint.exists():
            continue
        command = [
            sys.executable,
            str(script),
            "--config",
            config_path,
            "--checkpoint",
            str(checkpoint),
        ]
        if download:
            command.append("--download")
        completed = _run_command(command, gpu_id)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Warm-up preparation failed for {checkpoint} "
                f"with return code {completed.returncode}."
            )


def _execute_job(
    job: SweepJob,
    *,
    dry_run: bool,
    overwrite: bool,
    download: bool,
    warmup_cache_root: str | Path | None,
    gpu_id: str | None,
) -> dict[str, Any]:
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_experiment.py"
    run_dir = Path(job.expected_run_dir)
    lock_path = run_dir.parent / f".{run_dir.name}.lock"
    lock_descriptor = None
    if not dry_run:
        lock_descriptor = _acquire_lock(lock_path, gpu_id)
        if lock_descriptor is None:
            return {"index": job.index, "status": "locked", "gpu_id": gpu_id}
    try:
        resume = False
        restart_failed = False
        if not dry_run and run_dir.exists() and not overwrite:
            metadata_path = run_dir / "run_metadata.json"
            metadata = {}
            if metadata_path.exists():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    metadata = {}
            if (
                metadata.get("status") == "success"
                and (run_dir / "metrics_round.csv").exists()
            ):
                outcome = {"index": job.index, "status": "skipped_complete"}
                if gpu_id is not None:
                    outcome["gpu_id"] = gpu_id
                return outcome
            resume = (run_dir / "checkpoint_last.pt").exists()
            restart_failed = not resume
        command = [sys.executable, str(script), "--config", job.config_path]
        if warmup_cache_root is not None and not dry_run and not resume:
            warmup_checkpoint = _warmup_checkpoint_for_job(job, warmup_cache_root)
            command.extend(["--warmup-checkpoint", str(warmup_checkpoint)])
        if dry_run:
            command.append("--dry-run")
        if overwrite or restart_failed:
            command.append("--overwrite")
        elif resume:
            command.append("--resume")
        if download:
            command.append("--download")
        completed = _run_command(command, gpu_id)
        status = "success" if completed.returncode == 0 else "failed"
        return {
            "index": job.index,
            "status": status,
            "returncode": completed.returncode,
            "gpu_id": gpu_id,
        }
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
            lock_path.unlink(missing_ok=True)
