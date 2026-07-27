"""Regenerate publication figures from processed M8 CSV files only."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from src.config.loader import ConfigError, load_yaml


METHOD_COLORS = {
    "independent_local": "#4D4D4D",
    "random_teacher": "#E69F00",
    "average_logits": "#56B4E9",
    "shared_teacher_per_class": "#009E73",
    "proposed_teacher": "#D55E00",
    "proposed_instantaneous": "#D55E00",
    "instantaneous_channel_greedy": "#0072B2",
    "instantaneous_random_bandwidth": "#CC79A7",
    "instantaneous_equal_bandwidth": "#009E73",
    "proposed_statistical": "#D55E00",
    "statistical_random_bandwidth": "#CC79A7",
    "statistical_equal_bandwidth": "#009E73",
}

METHOD_MARKERS = {
    "independent_local": "o",
    "random_teacher": "s",
    "average_logits": "^",
    "shared_teacher_per_class": "D",
    "proposed_teacher": "*",
    "proposed_instantaneous": "*",
    "instantaneous_channel_greedy": "v",
    "instantaneous_random_bandwidth": "s",
    "instantaneous_equal_bandwidth": "D",
    "proposed_statistical": "P",
    "statistical_random_bandwidth": "X",
    "statistical_equal_bandwidth": "h",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _numeric(value: str) -> float:
    if value in {"", "None", "null"}:
        return 0.0
    return float(value)


def _metric_for(panel: Mapping[str, Any], csi_mode: str) -> str:
    if panel.get("metric"):
        return str(panel["metric"])
    mapping = panel.get("metric_by_csi", {})
    if csi_mode not in mapping:
        raise ConfigError(f"Panel has no metric for CSI mode {csi_mode!r}.")
    return str(mapping[csi_mode])


def plot_figure(
    figure_config_path: str | Path,
    *,
    processed_root: str | Path,
    output_root: str | Path,
) -> dict[str, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError as exc:  # pragma: no cover - environment issue
        raise RuntimeError("Matplotlib is required for M8 plotting.") from exc

    spec = load_yaml(figure_config_path)
    figure = spec.get("figure", {})
    figure_id = str(figure.get("id", ""))
    panels = figure.get("panels")
    if not figure_id or not isinstance(panels, list) or not panels:
        raise ConfigError("Figure config must define figure.id and panels.")
    processed = Path(processed_root) / figure_id
    curves = _read_csv(processed / "curves.csv")
    finals = _read_csv(processed / "finals.csv")
    methods = {str(item["id"]): item for item in spec["methods"]}

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.0 * len(panels), 3.7),
        squeeze=False,
        constrained_layout=True,
    )
    for panel_index, panel in enumerate(panels):
        axis = axes[0][panel_index]
        aggregation = str(panel.get("aggregation", "curve"))
        source = curves if aggregation == "curve" else finals
        selected_methods = panel.get("method_ids", list(methods))
        for method_id in selected_methods:
            method = methods[str(method_id)]
            matching = [row for row in source if row["method_id"] == method_id]
            if not matching:
                continue
            csi_mode = matching[0]["csi_mode"]
            metric = _metric_for(panel, csi_mode)
            matching = [row for row in matching if row["metric"] == metric]
            if aggregation == "curve":
                matching.sort(key=lambda row: int(row["round_idx"]))
                x_values = [int(row["round_idx"]) + 1 for row in matching]
            else:
                matching.sort(key=lambda row: _numeric(row["sweep_value"]))
                scale = float(panel.get("x_scale_factor", 1.0))
                x_values = [_numeric(row["sweep_value"]) * scale for row in matching]
            factor = 100.0 if panel.get("percent", False) else 1.0
            means = [float(row["mean"]) * factor for row in matching]
            lows = [float(row["ci_low"]) * factor for row in matching]
            highs = [float(row["ci_high"]) * factor for row in matching]
            color = METHOD_COLORS.get(method_id, "#333333")
            marker = METHOD_MARKERS.get(method_id, "o")
            linestyle = "--" if csi_mode == "statistical" else "-"
            axis.plot(
                x_values,
                means,
                label=str(method.get("label", method_id)),
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.8,
                markersize=5,
                markevery=max(1, len(x_values) // 8) if aggregation == "curve" else 1,
            )
            if aggregation == "curve":
                axis.fill_between(x_values, lows, highs, color=color, alpha=0.16)
            else:
                lower = [mean - low for mean, low in zip(means, lows)]
                upper = [high - mean for mean, high in zip(means, highs)]
                axis.errorbar(
                    x_values,
                    means,
                    yerr=[lower, upper],
                    fmt="none",
                    ecolor=color,
                    capsize=3,
                    linewidth=1.0,
                )
        axis.set_xlabel(str(panel["xlabel"]))
        axis.set_ylabel(str(panel["ylabel"]))
        axis.set_title(str(panel.get("title", "")))
        if panel.get("xscale"):
            axis.set_xscale(str(panel["xscale"]))
        if aggregation == "curve" or panel.get("integer_x", False):
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8)

    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    pdf_path = output / f"{figure_id}.pdf"
    png_path = output / f"{figure_id}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_path), "png": str(png_path)}
