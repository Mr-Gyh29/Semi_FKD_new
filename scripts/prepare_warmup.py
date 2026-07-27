#!/usr/bin/env python3
"""Create one reusable zero-round warm-up checkpoint."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.loader import load_yaml
from src.config.validation import validate_config
from src.federation.server import run_synchronous_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).resolve()
    if checkpoint.name != "checkpoint_last.pt":
        parser.error("--checkpoint must end with checkpoint_last.pt")
    if checkpoint.exists():
        print(f"Warm-up checkpoint already exists: {checkpoint}")
        return 0

    config = load_yaml(args.config)
    validate_config(config)
    warmup_config = copy.deepcopy(config)
    warmup_config["training"]["rounds"] = 0
    run_synchronous_experiment(
        warmup_config,
        run_dir=None,
        download=args.download,
        warmup_checkpoint=checkpoint,
    )
    print(f"Created warm-up checkpoint: {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
