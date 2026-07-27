"""Aggregate M8 raw records across variants and independent seeds."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.config.loader import ConfigError, load_yaml


def _metric_names(figure_spec: Mapping[str, Any]) -> list[str]:
    names = []
    for panel in figure_spec.get("figure", {}).get("panels", []):
        if panel.get("metric"):
            names.append(str(panel["metric"]))
        names.extend(str(value) for value in panel.get("metric_by_csi", {}).values())
    if not names:
        raise ConfigError("Figure panels must declare metric or metric_by_csi.")
    return list(dict.fromkeys(names))


def _read_metrics(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "round_idx" not in reader.fieldnames:
            raise ValueError(f"Invalid metrics file: {path}")
        return [
            {key: float(value) for key, value in row.items()} for row in reader
        ]


def _critical_value(confidence_level: float, sample_count: int) -> float:
    if sample_count <= 1:
        return 0.0
    try:
        from scipy.stats import t

        return float(t.ppf((1.0 + confidence_level) / 2.0, sample_count - 1))
    except ImportError:
        if abs(confidence_level - 0.95) > 1.0e-12:
            raise RuntimeError("SciPy is required for non-95% confidence intervals.")
        table = {
            1: 12.7062047364,
            2: 4.3026527297,
            3: 3.1824463053,
            4: 2.7764451052,
            5: 2.5705818356,
            6: 2.4469118511,
            7: 2.3646242510,
            8: 2.3060041350,
            9: 2.2621571629,
            10: 2.2281388520,
        }
        return table.get(sample_count - 1, 1.9599639845)


def _summary(values: Iterable[float], confidence_level: float) -> dict[str, float]:
    samples = [float(value) for value in values]
    if not samples:
        raise ValueError("Cannot summarize an empty sample group.")
    count = len(samples)
    mean = sum(samples) / count
    if count == 1:
        std = 0.0
        half_width = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in samples) / (count - 1)
        std = math.sqrt(variance)
        half_width = _critical_value(confidence_level, count) * std / math.sqrt(count)
    return {
        "n_seeds": count,
        "mean": mean,
        "std": std,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No aggregate rows available for {path.name}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_manifest(
    manifest_path: str | Path,
    *,
    processed_root: str | Path | None = None,
    allow_missing: bool = False,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    figure_spec = load_yaml(manifest["figure_config"])
    metrics = _metric_names(figure_spec)
    base = load_yaml(manifest["base_config"])
    confidence = float(base["evaluation"]["confidence_level"])
    final_window = int(base["evaluation"]["final_round_window"])
    figure_id = str(manifest["figure_id"])
    output = Path(
        processed_root or Path(manifest["output_root"]) / "processed"
    ).resolve() / figure_id

    run_rows: list[dict[str, Any]] = []
    missing = []
    for job in manifest["jobs"]:
        metrics_path = Path(job["expected_run_dir"]) / "metrics_round.csv"
        if not metrics_path.exists():
            missing.append(job["index"])
            continue
        config = load_yaml(job["config_path"])
        records = _read_metrics(metrics_path)
        for metric in metrics:
            if metric not in records[0]:
                raise ValueError(f"Metric {metric!r} missing from {metrics_path}.")
            for record in records:
                run_rows.append(
                    {
                        "figure_id": figure_id,
                        "method_id": job["method_id"],
                        "method_label": job["method_label"],
                        "csi_mode": config["wireless"]["csi_mode"],
                        "sweep_parameter": job["sweep_parameter"] or "",
                        "sweep_value": job["sweep_value"],
                        "case_id": job["case_id"],
                        "seed": int(job["seed"]),
                        "round_idx": int(record["round_idx"]),
                        "metric": metric,
                        "value": float(record[metric]),
                    }
                )
    if missing and not allow_missing:
        raise FileNotFoundError(
            f"Missing raw metrics for {len(missing)} jobs; first indices: {missing[:10]}"
        )
    if not run_rows:
        raise ValueError("No completed raw runs were found for aggregation.")

    # Multiple cases at the same x-value, such as the two N_arch=1 variants,
    # are averaged within each seed before treating seeds as independent samples.
    within_seed: dict[tuple, list[float]] = defaultdict(list)
    labels: dict[tuple, tuple[str, str, str]] = {}
    for row in run_rows:
        key = (
            row["method_id"],
            str(row["sweep_value"]),
            row["seed"],
            row["round_idx"],
            row["metric"],
        )
        within_seed[key].append(row["value"])
        labels[key] = (
            row["method_label"],
            row["csi_mode"],
            row["sweep_parameter"],
        )
    seed_means = {key: sum(values) / len(values) for key, values in within_seed.items()}
    across_seed: dict[tuple, list[float]] = defaultdict(list)
    aggregate_labels = {}
    for key, value in seed_means.items():
        method_id, sweep_value, _, round_idx, metric = key
        aggregate_key = (method_id, sweep_value, round_idx, metric)
        across_seed[aggregate_key].append(value)
        aggregate_labels[aggregate_key] = labels[key]

    curve_rows = []
    for key, values in sorted(
        across_seed.items(), key=lambda item: (item[0][0], item[0][1], item[0][3], item[0][2])
    ):
        method_id, sweep_value, round_idx, metric = key
        method_label, csi_mode, sweep_parameter = aggregate_labels[key]
        curve_rows.append(
            {
                "figure_id": figure_id,
                "method_id": method_id,
                "method_label": method_label,
                "csi_mode": csi_mode,
                "sweep_parameter": sweep_parameter,
                "sweep_value": sweep_value,
                "round_idx": round_idx,
                "metric": metric,
                **_summary(values, confidence),
            }
        )

    by_run_metric: dict[tuple, list[tuple[int, float]]] = defaultdict(list)
    run_labels = {}
    for row in run_rows:
        key = (
            row["method_id"],
            str(row["sweep_value"]),
            row["case_id"],
            row["seed"],
            row["metric"],
        )
        by_run_metric[key].append((row["round_idx"], row["value"]))
        run_labels[key] = (
            row["method_label"],
            row["csi_mode"],
            row["sweep_parameter"],
        )
    final_per_case = {}
    for key, values in by_run_metric.items():
        ordered = [value for _, value in sorted(values)]
        window = ordered[-min(final_window, len(ordered)) :]
        final_per_case[key] = sum(window) / len(window)
    final_within_seed: dict[tuple, list[float]] = defaultdict(list)
    final_labels = {}
    for key, value in final_per_case.items():
        method_id, sweep_value, _, seed, metric = key
        group = (method_id, sweep_value, seed, metric)
        final_within_seed[group].append(value)
        final_labels[group] = run_labels[key]
    final_across_seed: dict[tuple, list[float]] = defaultdict(list)
    final_aggregate_labels = {}
    for key, values in final_within_seed.items():
        method_id, sweep_value, _, metric = key
        group = (method_id, sweep_value, metric)
        final_across_seed[group].append(sum(values) / len(values))
        final_aggregate_labels[group] = final_labels[key]
    final_rows = []
    for key, values in sorted(final_across_seed.items()):
        method_id, sweep_value, metric = key
        method_label, csi_mode, sweep_parameter = final_aggregate_labels[key]
        final_rows.append(
            {
                "figure_id": figure_id,
                "method_id": method_id,
                "method_label": method_label,
                "csi_mode": csi_mode,
                "sweep_parameter": sweep_parameter,
                "sweep_value": sweep_value,
                "metric": metric,
                "final_round_window": final_window,
                **_summary(values, confidence),
            }
        )

    curves_path = output / "curves.csv"
    finals_path = output / "finals.csv"
    _write_csv(curves_path, curve_rows)
    _write_csv(finals_path, final_rows)
    metadata = {
        "figure_id": figure_id,
        "manifest": str(manifest_file),
        "confidence_level": confidence,
        "final_round_window": final_window,
        "completed_jobs": len(manifest["jobs"]) - len(missing),
        "missing_jobs": missing,
        "curves_csv": str(curves_path),
        "finals_csv": str(finals_path),
    }
    (output / "aggregation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata
