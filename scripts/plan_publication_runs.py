#!/usr/bin/env python3
"""Build and optionally execute the deduplicated Fig. 1-8 run plan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.publication import (
    build_publication_plan,
    execute_publication_plan,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plan deduplicated publication runs.")
    parser.add_argument("--figure-config", action="append")
    parser.add_argument("--output-root", default="results/raw")
    parser.add_argument("--plan-root", default="results/publication_plan")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-runs", type=int)
    args = parser.parse_args(argv)
    configs = args.figure_config or [
        str(path) for path in sorted((PROJECT_ROOT / "configs/figures").glob("*.yaml"))
    ]
    try:
        plan = build_publication_plan(
            configs,
            output_root=args.output_root,
            plan_root=args.plan_root,
        )
        outcomes = []
        if args.execute:
            outcomes = execute_publication_plan(
                plan,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                download=args.download,
                max_runs=args.max_runs,
            )
        summary = {
            "total_figure_jobs": plan["total_figure_jobs"],
            "unique_training_jobs": plan["unique_training_jobs"],
            "saved_training_jobs": plan["saved_training_jobs"],
            "executed_jobs": len(outcomes),
            "failed_jobs": sum(item["status"] == "failed" for item in outcomes),
            "plan": str(Path(args.plan_root).resolve() / "publication_plan.json"),
        }
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["failed_jobs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
