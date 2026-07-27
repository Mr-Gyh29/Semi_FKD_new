#!/usr/bin/env python3
"""Run five-step teacher selection with disjoint probe certification."""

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
from src.experiments.horizon_matched_selection import (
    run_horizon_matched_selection_replay,
    write_horizon_matched_selection_replay,
)


def _numbers(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--reference-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lambdas", default="0.02,0.05,0.1,0.2")
    parser.add_argument("--student-indices")
    parser.add_argument("--all-clients", action="store_true")
    parser.add_argument("--probe-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=6041)
    parser.add_argument("--local-steps", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1.0e-12)
    parser.add_argument(
        "--carrier",
        choices=(
            "c0_raw_logits",
            "c1_calibrated_probability",
            "c2_relational_prototype",
        ),
        default="c0_raw_logits",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--certification-gate",
        choices=("loss", "accuracy", "hybrid"),
        default="loss",
    )
    parser.add_argument(
        "--teacher-mix",
        choices=("single", "top2_uniform", "top2_weighted"),
        default="single",
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    validate_config(config)
    result = run_horizon_matched_selection_replay(
        config,
        args.warmup_checkpoint,
        args.reference_replay,
        lambdas=_numbers(args.lambdas, float),
        student_indices=(
            None
            if not args.student_indices
            else _numbers(args.student_indices, int)
        ),
        all_clients=args.all_clients,
        probe_fraction=args.probe_fraction,
        split_seed=args.split_seed,
        local_steps=args.local_steps,
        tolerance=args.tolerance,
        carrier=args.carrier,
        temperature=args.temperature,
        certification_gate=args.certification_gate,
        teacher_mix=args.teacher_mix,
        download=args.download,
        progress=lambda message: print(message, flush=True),
    )
    outputs = write_horizon_matched_selection_replay(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
