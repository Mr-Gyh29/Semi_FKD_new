#!/usr/bin/env python3
"""Expand and execute one M8 figure sweep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.loader import ConfigError
from src.experiments.sweep import execute_jobs, expand_sweep


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a configuration-driven sweep.")
    parser.add_argument("--figure-config", required=True)
    parser.add_argument("--output-root")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument(
        "--gpus",
        help="Comma-separated physical GPU ids, for example 0,1.",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        help="Maximum concurrent workers; requires --gpus when greater than 1.",
    )
    parser.add_argument(
        "--warmup-cache-root",
        help="Share teacher-independent warm-up snapshots across compatible jobs.",
    )
    args = parser.parse_args(argv)
    try:
        manifest, jobs = expand_sweep(
            args.figure_config, output_root=args.output_root
        )
        outcomes = []
        if not args.manifest_only:
            gpu_ids = None
            if args.gpus is not None:
                gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
            outcomes = execute_jobs(
                jobs,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                download=args.download,
                max_runs=args.max_runs,
                warmup_cache_root=args.warmup_cache_root,
                gpu_ids=gpu_ids,
                max_parallel=args.max_parallel,
            )
            execution_path = (
                Path(manifest["output_root"])
                / "manifests"
                / manifest["figure_id"]
                / "execution.json"
            )
            execution_path.write_text(
                json.dumps(outcomes, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        summary = {
            "figure_id": manifest["figure_id"],
            "expanded_jobs": len(jobs),
            "executed_jobs": len(outcomes),
            "failed_jobs": sum(
                item["status"] in {"failed", "locked"} for item in outcomes
            ),
            "manifest": str(
                Path(manifest["output_root"])
                / "manifests"
                / manifest["figure_id"]
                / "manifest.json"
            ),
        }
    except (ConfigError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["failed_jobs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
