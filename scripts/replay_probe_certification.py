#!/usr/bin/env python3
"""Replay probe-certified teacher assignments on frozen student states."""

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
from src.experiments.probe_certification import (
    run_probe_certification_replay,
    write_probe_certification_replay,
)


def _comma_separated_numbers(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lambdas", default="0.02,0.05,0.1,0.2")
    parser.add_argument("--max-students", type=int, default=4)
    parser.add_argument("--student-indices")
    parser.add_argument("--selection-batches", type=int, default=2)
    parser.add_argument("--certification-batches", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1.0e-12)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    validate_config(config)
    result = run_probe_certification_replay(
        config,
        args.warmup_checkpoint,
        lambdas=_comma_separated_numbers(args.lambdas, float),
        max_students=args.max_students,
        student_indices=(
            None
            if not args.student_indices
            else _comma_separated_numbers(args.student_indices, int)
        ),
        selection_batches=args.selection_batches,
        certification_batches=args.certification_batches,
        tolerance=args.tolerance,
        download=args.download,
        progress=lambda message: print(message, flush=True),
    )
    outputs = write_probe_certification_replay(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
