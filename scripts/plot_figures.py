#!/usr/bin/env python3
"""Render one or more M8 figures from processed results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.plotting import plot_figure


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plot processed M8 results.")
    parser.add_argument("--figure-config", action="append", required=True)
    parser.add_argument("--processed-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    outputs = {}
    try:
        for config in args.figure_config:
            rendered = plot_figure(
                config,
                processed_root=args.processed_root,
                output_root=args.output_root,
            )
            outputs[Path(config).stem] = rendered
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
