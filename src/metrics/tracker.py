"""M6 raw metric collection and reproducible artifact serialization."""

from __future__ import annotations

import csv
import copy
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError(f"Cannot write empty metric file: {path.name}")
    fieldnames = list(records[0])
    if any(list(record) != fieldnames for record in records):
        raise ValueError("Metric records must use a stable field order.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


class MetricsTracker:
    def __init__(self) -> None:
        self.round_records: list[dict[str, Any]] = []
        self.client_records: list[dict[str, Any]] = []
        self.teacher_records: list[dict[str, np.ndarray]] = []
        self.resource_records: list[dict[str, np.ndarray]] = []

    def state_dict(self) -> dict[str, Any]:
        return {
            "round_records": copy.deepcopy(self.round_records),
            "client_records": copy.deepcopy(self.client_records),
            "teacher_records": copy.deepcopy(self.teacher_records),
            "resource_records": copy.deepcopy(self.resource_records),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        required = {
            "round_records",
            "client_records",
            "teacher_records",
            "resource_records",
        }
        if set(state) != required:
            raise ValueError("Tracker checkpoint fields are incomplete or unexpected.")
        self.round_records = copy.deepcopy(list(state["round_records"]))
        self.client_records = copy.deepcopy(list(state["client_records"]))
        self.teacher_records = copy.deepcopy(list(state["teacher_records"]))
        self.resource_records = copy.deepcopy(list(state["resource_records"]))
        if not (
            len(self.round_records)
            == len(self.teacher_records)
            == len(self.resource_records)
        ):
            raise ValueError("Tracker checkpoint round histories have unequal lengths.")

    def record_round(
        self,
        round_metrics: Mapping[str, Any],
        client_metrics: list[Mapping[str, Any]],
        teacher_record: Mapping[str, Any],
        resource_record: Mapping[str, Any],
    ) -> None:
        self.round_records.append(dict(round_metrics))
        self.client_records.extend(dict(record) for record in client_metrics)
        self.teacher_records.append(
            {key: np.asarray(value) for key, value in teacher_record.items()}
        )
        self.resource_records.append(
            {key: np.asarray(value) for key, value in resource_record.items()}
        )

    @staticmethod
    def _stack_records(records: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        if not records:
            raise ValueError("Cannot serialize empty array records.")
        keys = list(records[0])
        if any(list(record) != keys for record in records):
            raise ValueError("Array records must use a stable field order.")
        return {key: np.stack([record[key] for record in records]) for key in keys}

    def write(self, run_dir: str | Path) -> None:
        output = Path(run_dir)
        output.mkdir(parents=True, exist_ok=True)
        _write_csv(output / "metrics_round.csv", self.round_records)
        _write_csv(output / "metrics_client_round.csv", self.client_records)
        np.savez_compressed(
            output / "teacher_assignments.npz",
            **self._stack_records(self.teacher_records),
        )
        np.savez_compressed(
            output / "resource_decisions.npz",
            **self._stack_records(self.resource_records),
        )
