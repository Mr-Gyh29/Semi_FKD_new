#!/usr/bin/env python3
"""Aggregate one M8 manifest into processed CSV files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.aggregation import aggregate_manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate raw sweep results.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--processed-root")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args(argv)
    try:
        metadata = aggregate_manifest(
            args.manifest,
            processed_root=args.processed_root,
            allow_missing=args.allow_missing,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
