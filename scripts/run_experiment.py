#!/usr/bin/env python3
"""Entrypoint for validated, resumable synchronous PFKD experiments."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.loader import ConfigError, compute_config_hash, load_resolved_config
from src.config.validation import validate_config
from src.logging.artifacts import (
    ArtifactError,
    build_run_summary,
    prepare_run_dir,
    write_config_artifacts,
    write_run_metadata,
)
from src.federation.server import run_synchronous_experiment


def runtime_environment() -> dict[str, object]:
    try:
        cvxpy_version = version("cvxpy")
    except PackageNotFoundError:
        cvxpy_version = None
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": gpu_name,
        "cvxpy": cvxpy_version,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run synchronous PFKD experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output-dir")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--warmup-checkpoint",
        help="Create or reuse a teacher-independent checkpoint_last.pt.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    started_at = datetime.now(timezone.utc).isoformat()
    run_dir = None
    summary = None
    try:
        resolved_config = load_resolved_config(args.config, args)
        validate_config(resolved_config)
        config_hash = compute_config_hash(resolved_config)
        run_dir = prepare_run_dir(
            resolved_config,
            config_hash,
            dry_run=args.dry_run,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        write_config_artifacts(run_dir, args.config, resolved_config)
        summary = build_run_summary(resolved_config, config_hash, run_dir)
        if args.dry_run:
            metadata = {
                "argv": sys.argv[1:] if argv is None else argv,
                "dry_run": True,
                "status": "success",
                "summary": summary,
                "environment": runtime_environment(),
            }
        else:
            result = run_synchronous_experiment(
                resolved_config,
                run_dir=run_dir,
                download=args.download,
                resume=args.resume,
                warmup_checkpoint=args.warmup_checkpoint,
            )
            summary.update(
                {
                    "status": "success",
                    "completed_rounds": len(result.round_records),
                    "final_avg_local_acc": result.round_records[-1][
                        "avg_local_acc"
                    ],
                    "final_num_successful": result.round_records[-1][
                        "num_successful"
                    ],
                }
            )
            (run_dir / "stdout.log").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            metadata = {
                "argv": sys.argv[1:] if argv is None else argv,
                "dry_run": False,
                "status": "success",
                "summary": summary,
                "environment": runtime_environment(),
                "started_at_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        if args.dry_run:
            metadata["started_at_utc"] = started_at
            metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_run_metadata(run_dir, metadata)
    except (
        ConfigError,
        ArtifactError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
    ) as exc:
        if run_dir is not None:
            failure = {
                "argv": sys.argv[1:] if argv is None else argv,
                "dry_run": bool(args.dry_run),
                "status": "failed",
                "summary": summary,
                "environment": runtime_environment(),
                "started_at_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            write_run_metadata(run_dir, failure)
            (run_dir / "stderr.log").write_text(
                f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
            )
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
