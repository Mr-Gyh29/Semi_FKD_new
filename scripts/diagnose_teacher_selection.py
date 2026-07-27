#!/usr/bin/env python3
"""Diagnose one completed five-method teacher pilot scenario."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.teacher_diagnostics import (
    analyze_teacher_scenario,
    write_teacher_diagnostics,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    result = analyze_teacher_scenario(args.scenario_root)
    outputs = write_teacher_diagnostics(result, args.output_dir)
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
