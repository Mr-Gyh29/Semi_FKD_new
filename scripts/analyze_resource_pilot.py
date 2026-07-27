#!/usr/bin/env python3
"""Analyze a completed K=20 resource scheduling pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.pilot_analysis import analyze_resource_pilot


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze resource pilot outputs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    parser.add_argument("--target-low", type=float, default=0.5)
    parser.add_argument("--target-high", type=float, default=0.75)
    args = parser.parse_args(argv)
    try:
        result = analyze_resource_pilot(
            args.manifest,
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
