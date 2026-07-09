#!/usr/bin/env python3
"""Entrypoint for M0 dry-run execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("Only --dry-run is implemented in M0.", file=sys.stderr)
        return 2
    try:
        resolved_config = load_resolved_config(args.config, args)
        validate_config(resolved_config)
        config_hash = compute_config_hash(resolved_config)
        run_dir = prepare_run_dir(
            resolved_config,
            config_hash,
            dry_run=True,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        write_config_artifacts(run_dir, args.config, resolved_config)
        summary = build_run_summary(resolved_config, config_hash, run_dir)
        write_run_metadata(
            run_dir,
            {
                "argv": sys.argv[1:] if argv is None else argv,
                "dry_run": True,
                "status": "success",
                "summary": summary,
            },
        )
    except (ConfigError, ArtifactError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
