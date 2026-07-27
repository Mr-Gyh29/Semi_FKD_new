#!/usr/bin/env python3
"""Replay I-CSI resource baselines on one shared trained trajectory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.resource_replay import replay_resource_schedulers


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Replay resource pilot schedulers.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--output")
    parser.add_argument("--target-low", type=float, default=0.5)
    parser.add_argument("--target-high", type=float, default=0.75)
    args = parser.parse_args(argv)
    try:
        result = replay_resource_schedulers(
            args.run_dir,
            args.config,
            args.method,
            output_path=args.output,
            proposed_success_target=(args.target_low, args.target_high),
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
