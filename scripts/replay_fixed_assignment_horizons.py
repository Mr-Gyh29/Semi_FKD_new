#!/usr/bin/env python3
"""Replay D004 assignments at multiple horizons on an independent probe split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.loader import load_yaml
from src.config.validation import validate_config
from src.experiments.fixed_assignment_horizon import (
    run_fixed_assignment_horizon_replay,
    write_fixed_assignment_horizon_replay,
)


def _comma_separated(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--assignment-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--student-indices")
    parser.add_argument("--probe-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=5041)
    parser.add_argument("--short-horizons", default="1,5")
    parser.add_argument("--tolerance", type=float, default=1.0e-12)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)

    config = load_yaml(args.config)
    validate_config(config)
    result = run_fixed_assignment_horizon_replay(
        config,
        args.warmup_checkpoint,
        args.assignment_replay,
        student_indices=(
            None
            if not args.student_indices
            else _comma_separated(args.student_indices, int)
        ),
        probe_fraction=args.probe_fraction,
        split_seed=args.split_seed,
        short_horizons=_comma_separated(args.short_horizons, int),
        tolerance=args.tolerance,
        download=args.download,
        progress=lambda message: print(message, flush=True),
    )
    outputs = write_fixed_assignment_horizon_replay(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
