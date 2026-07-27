#!/usr/bin/env python3
"""Merge disjoint fixed-assignment horizon replay shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.fixed_assignment_horizon import (
    merge_fixed_assignment_horizon_replays,
    write_fixed_assignment_horizon_replay,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    merged = merge_fixed_assignment_horizon_replays(args.inputs)
    outputs = write_fixed_assignment_horizon_replay(merged, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
