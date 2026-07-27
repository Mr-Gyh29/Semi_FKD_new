#!/usr/bin/env python3
"""Replay complete teacher assignments on frozen student states."""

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
from src.experiments.assignment_replay import (
    run_assignment_replay,
    write_assignment_replay,
)


def _comma_separated_numbers(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lambdas", default="0.05,0.1,0.2,0.5")
    parser.add_argument("--max-students", type=int, default=4)
    parser.add_argument("--student-indices")
    parser.add_argument("--max-gradient-batches", type=int, default=8)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    validate_config(config)
    lambdas = _comma_separated_numbers(args.lambdas, float)
    student_indices = (
        None
        if not args.student_indices
        else _comma_separated_numbers(args.student_indices, int)
    )
    result = run_assignment_replay(
        config,
        args.warmup_checkpoint,
        lambdas=lambdas,
        max_students=args.max_students,
        student_indices=student_indices,
        max_gradient_batches=args.max_gradient_batches,
        download=args.download,
        progress=lambda message: print(message, flush=True),
    )
    outputs = write_assignment_replay(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
