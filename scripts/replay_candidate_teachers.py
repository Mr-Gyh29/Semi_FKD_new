#!/usr/bin/env python3
"""Run frozen-state one-step updates for every candidate teacher."""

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
from src.experiments.candidate_replay import run_candidate_replay, write_candidate_replay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-pairs", type=int, default=4)
    parser.add_argument(
        "--pair-indices",
        help="Optional comma-separated indices from the deterministic max-pairs list.",
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    if args.max_pairs < 1:
        parser.error("--max-pairs must be positive")
    config = load_yaml(args.config)
    validate_config(config)
    pair_indices = None
    if args.pair_indices:
        pair_indices = [int(value) for value in args.pair_indices.split(",")]
    result = run_candidate_replay(
        config,
        args.warmup_checkpoint,
        max_pairs=args.max_pairs,
        pair_indices=pair_indices,
        download=args.download,
        progress=lambda message: print(message, flush=True),
    )
    outputs = write_candidate_replay(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
