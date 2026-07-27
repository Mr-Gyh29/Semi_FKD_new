#!/usr/bin/env python3
"""Run one isolated Wang et al. 2023 reproduction condition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reproduction.wang2023.data import load_wang_dataset
from src.reproduction.wang2023.runner import (
    WANG_METHODS,
    WangRunConfig,
    run_wang2023,
    write_wang_result,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist"), required=True)
    parser.add_argument("--partition", choices=("iid", "non_iid"), required=True)
    parser.add_argument("--method", choices=WANG_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--warmup-local-epochs", type=int, default=0)
    parser.add_argument("--num-clients", type=int, default=50)
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument(
        "--output-space",
        choices=("probabilities", "raw_logits"),
        default="probabilities",
    )
    parser.add_argument(
        "--teacher-mode",
        choices=("leave_one_out", "common"),
        default="leave_one_out",
    )
    parser.add_argument(
        "--pls-min-selected-per-class",
        type=int,
        default=0,
        help=(
            "Minimum retained PLS uploads per class; 0 follows Algorithm 1, "
            "while 2 keeps Eq. (4) defined for selected students."
        ),
    )
    parser.add_argument(
        "--allow-cross-client-overlap",
        action="store_true",
        help="Sample each client's fixed local dataset independently.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Local mini-batch size; 0 uses one full local batch.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-official-test", action="store_true")
    args = parser.parse_args()

    bundle = load_wang_dataset(
        args.dataset, args.data_root, download=args.download
    )
    if args.smoke:
        num_clients = min(args.num_clients, 4)
        epochs = 1
        iid_samples = 20
        iid_train = 10
        non_iid_max_classes = 2
        non_iid_min_samples = 4
        non_iid_max_samples = 8
    else:
        num_clients = args.num_clients
        epochs = args.epochs
        iid_samples = 200
        iid_train = 100
        non_iid_max_classes = 10
        non_iid_min_samples = 10
        non_iid_max_samples = 100

    config = WangRunConfig(
        dataset_name=bundle.name,
        partition=args.partition,
        method=args.method,
        seed=args.seed,
        num_clients=num_clients,
        training_epochs=epochs,
        local_epochs_per_round=args.local_epochs,
        warmup_local_epochs=args.warmup_local_epochs,
        optimizer=args.optimizer,
        local_batch_size=args.batch_size or None,
        output_space=args.output_space,
        teacher_mode=args.teacher_mode,
        pls_min_selected_per_class=args.pls_min_selected_per_class,
        iid_samples_per_client=iid_samples,
        iid_train_samples_per_client=iid_train,
        non_iid_max_classes=non_iid_max_classes,
        non_iid_min_samples_per_class=non_iid_min_samples,
        non_iid_max_samples_per_class=non_iid_max_samples,
        disjoint_across_clients=not args.allow_cross_client_overlap,
    )
    result = run_wang2023(
        bundle.train,
        bundle.train_targets,
        config,
        test_dataset=None if args.skip_official_test else bundle.test,
        device=args.device,
        progress=lambda message: print(message, flush=True),
    )
    paths = write_wang_result(result, args.output_dir)
    print(paths)


if __name__ == "__main__":
    main()
