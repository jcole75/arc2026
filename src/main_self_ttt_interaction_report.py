from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_OUTPUT_DIR = "test_reports"
METRIC_ORDER = ("top2", "top1", "pixel2", "pixel1")
METRIC_LABELS = {
    "top2": "Top-2",
    "top1": "Top-1",
    "pixel2": "Best Pixel Acc @2",
    "pixel1": "Best Pixel Acc @1",
}
FUNCTIONAL_CONFIG_ORDER = (
    ("off", "off"),
    ("after_strict", "after / strict"),
    ("after_allow", "after / allow"),
    ("before_strict", "before / strict"),
    ("before_allow", "before / allow"),
)
AFTER_COMPARISON_ORDER = (
    ("off_after", "off / after"),
    ("after_strict", "after / strict"),
    ("after_allow", "after / allow"),
)
POSITION_ORDER = ("before", "after")
ALLOW_ORDER = (False, True)
ALLOW_LABELS = {False: "strict", True: "allow"}
AMOUNT_CONFIG_ORDER = (
    ("before_strict", "before / strict"),
    ("before_allow", "before / allow"),
    ("after_strict", "after / strict"),
    ("after_allow", "after / allow"),
)


@dataclass(frozen=True)
class SweepData:
    label: str
    path: str
    title: str
    generated: str | None
    records: list[dict[str, Any]]


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"1", "true", "yes", "on"}:
            return True
        if lower in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _safe_mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _format_metric(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.4f}"


def _parse_report_spec(spec: str) -> tuple[str, str]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        label = label.strip()
        path = path.strip()
        if label and path:
            return label, path
    path = spec.strip()
    return Path(path).stem, path


def _infer_items_per_task_from_label(label: str | None) -> int | None:
    if not label:
        return None
    match = re.search(r"(\d+)\s*items?\s*/?\s*task", label, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _functional_key(record: dict[str, Any]) -> str:
    if not record["enabled"]:
        return "off"
    suffix = "allow" if record["allow_incorrect"] else "strict"
    return f"{record['position']}_{suffix}"


def _after_comparison_key(record: dict[str, Any]) -> str | None:
    if not record["enabled"]:
        return "off_after" if record["position"] == "after" else None
    if record["position"] != "after":
        return None
    suffix = "allow" if record["allow_incorrect"] else "strict"
    return f"after_{suffix}"


def _amount_config_key(record: dict[str, Any]) -> str | None:
    if not record["enabled"]:
        return None
    suffix = "allow" if record["allow_incorrect"] else "strict"
    return f"{record['position']}_{suffix}"


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {"n": len(records)}
    for metric in METRIC_ORDER:
        metric_values = [float(record[metric]) for record in records if record.get(metric) is not None]
        summary[metric] = _safe_mean(metric_values)
    return summary


def _aggregate_by_key(
    records: list[dict[str, Any]],
    key_fn,
    ordered_keys: tuple[tuple[str, str], ...],
) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        key = key_fn(record)
        if key is None:
            continue
        grouped.setdefault(key, []).append(record)

    summary: dict[str, dict[str, float | int | None]] = {}
    for key, _label in ordered_keys:
        if key in grouped:
            summary[key] = _summarize_records(grouped[key])
    return summary


def _interaction_matrix(
    records: list[dict[str, Any]],
    metric: str,
) -> tuple[list[list[float | None]], list[list[int]]]:
    matrix: list[list[float | None]] = []
    counts: list[list[int]] = []
    for position in POSITION_ORDER:
        metric_row: list[float | None] = []
        count_row: list[int] = []
        for allow_incorrect in ALLOW_ORDER:
            subset = [
                record
                for record in records
                if record["enabled"]
                and record["position"] == position
                and record["allow_incorrect"] == allow_incorrect
            ]
            metric_row.append(_safe_mean([float(record[metric]) for record in subset if record.get(metric) is not None]))
            count_row.append(len(subset))
        matrix.append(metric_row)
        counts.append(count_row)
    return matrix, counts


def _best_record(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    return max(
        records,
        key=lambda record: (
            float(record.get("top2") or 0.0),
            float(record.get("top1") or 0.0),
            float(record.get("pixel2") or 0.0),
            float(record.get("pixel1") or 0.0),
        ),
    )


def load_sweep_data(path: str, label: str | None = None) -> SweepData:
    report_path = Path(path)
    report_obj = json.loads(report_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    resolved_label = label or report_path.stem
    default_items_per_task = _infer_items_per_task_from_label(resolved_label)

    for combination in report_obj.get("combinations", []):
        if combination.get("status") != "success":
            continue
        params = combination.get("parameters_used") or {}
        score = combination.get("score") or {}
        self_ttt_params = {k: v for k, v in params.items() if k.startswith("training.self_ttt.")}
        if not self_ttt_params:
            continue

        enabled_value = params.get("training.self_ttt.enabled")
        enabled = True if enabled_value is None else _coerce_bool(enabled_value)
        items_per_task = params.get("training.self_ttt.items_per_task", default_items_per_task)
        try:
            items_per_task = int(items_per_task) if items_per_task is not None else None
        except (TypeError, ValueError):
            items_per_task = None

        record = {
            "combination_id": combination.get("combination_id"),
            "run_id": combination.get("run_id"),
            "enabled": enabled,
            "position": str(params.get("training.self_ttt.position")),
            "allow_incorrect": _coerce_bool(params.get("training.self_ttt.allow_incorrect_answers")),
            "items_per_task": items_per_task,
            "top2": score.get("top2_score"),
            "top1": score.get("top1_score"),
            "pixel2": score.get("pixel_acc_top2"),
            "pixel1": score.get("pixel_acc_top1"),
            "attempted": score.get("attempted_tasks"),
            "total": score.get("total_tasks"),
        }
        records.append(record)

    return SweepData(
        label=resolved_label,
        path=str(report_path),
        title=str(report_obj.get("title") or report_path.stem),
        generated=report_obj.get("generated"),
        records=records,
    )


def build_sweep_summary(sweep: SweepData) -> dict[str, Any]:
    functional = _aggregate_by_key(sweep.records, _functional_key, FUNCTIONAL_CONFIG_ORDER)
    after_compare = _aggregate_by_key(sweep.records, _after_comparison_key, AFTER_COMPARISON_ORDER)
    best_overall = _best_record(sweep.records)
    best_enabled = _best_record([record for record in sweep.records if record["enabled"]])

    interactions = {}
    for metric in METRIC_ORDER:
        matrix, counts = _interaction_matrix(sweep.records, metric)
        interactions[metric] = {"matrix": matrix, "counts": counts}

    return {
        "label": sweep.label,
        "path": sweep.path,
        "title": sweep.title,
        "generated": sweep.generated,
        "successful_runs": len(sweep.records),
        "functional": functional,
        "after_compare": after_compare,
        "best_overall": best_overall,
        "best_enabled": best_enabled,
        "interactions": interactions,
        "records": sweep.records,
    }


def _figure_to_base64(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot_grouped_metric_chart(
    summaries: list[dict[str, Any]],
    section_key: str,
    ordered_keys: tuple[tuple[str, str], ...],
    metric: str,
    title: str,
) -> str:
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    labels = [label for _key, label in ordered_keys]
    x_positions = list(range(len(labels)))
    width = 0.8 / max(len(summaries), 1)
    colors = ["#2f6bff", "#e07a1f", "#138a5d", "#b63a3a"]

    for sweep_index, summary in enumerate(summaries):
        offset = (sweep_index - (len(summaries) - 1) / 2.0) * width
        heights = []
        for config_key, _config_label in ordered_keys:
            metric_value = summary[section_key].get(config_key, {}).get(metric)
            heights.append(metric_value if isinstance(metric_value, (int, float)) else 0.0)
        bars = ax.bar(
            [x + offset for x in x_positions],
            heights,
            width=width,
            label=summary["label"],
            color=colors[sweep_index % len(colors)],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, value in zip(bars, heights, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.004,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    ax.set_title(title)
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(1.0, ax.get_ylim()[1] * 1.12))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _figure_to_base64(fig)


def _plot_interaction_heatmaps(
    summaries: list[dict[str, Any]],
    metric: str,
    title: str,
) -> str:
    fig, axes = plt.subplots(
        1,
        len(summaries),
        figsize=(5.1 * len(summaries), 4.3),
        squeeze=False,
        constrained_layout=True,
    )
    axes_list = axes[0]

    all_values = [
        value
        for summary in summaries
        for row in summary["interactions"][metric]["matrix"]
        for value in row
        if isinstance(value, (int, float))
    ]
    vmin = min(all_values) if all_values else 0.0
    vmax = max(all_values) if all_values else 1.0
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1e-6

    image = None
    for axis, summary in zip(axes_list, summaries, strict=True):
        matrix = summary["interactions"][metric]["matrix"]
        counts = summary["interactions"][metric]["counts"]
        numeric_matrix = [[value if value is not None else 0.0 for value in row] for row in matrix]
        image = axis.imshow(numeric_matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        axis.set_title(summary["label"])
        axis.set_xticks(range(len(ALLOW_ORDER)))
        axis.set_xticklabels([ALLOW_LABELS[value] for value in ALLOW_ORDER])
        axis.set_yticks(range(len(POSITION_ORDER)))
        axis.set_yticklabels(list(POSITION_ORDER))
        axis.set_xlabel("allow_incorrect_answers")
        axis.set_ylabel("position")

        for row_index, row in enumerate(matrix):
            for col_index, value in enumerate(row):
                count = counts[row_index][col_index]
                text_value = "—" if value is None else f"{value:.3f}"
                axis.text(
                    col_index,
                    row_index,
                    f"{text_value}\n(n={count})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#102030",
                    fontweight="semibold",
                )

    if image is not None:
        fig.colorbar(image, ax=axes_list.tolist(), fraction=0.03, pad=0.03)
    fig.suptitle(title, y=1.03)
    return _figure_to_base64(fig)


def _plot_delta_heatmap(
    baseline_summary: dict[str, Any],
    comparison_summary: dict[str, Any],
    metric: str,
) -> str:
    baseline_matrix = baseline_summary["interactions"][metric]["matrix"]
    comparison_matrix = comparison_summary["interactions"][metric]["matrix"]
    delta_matrix: list[list[float]] = []
    for row_index in range(len(POSITION_ORDER)):
        delta_row: list[float] = []
        for col_index in range(len(ALLOW_ORDER)):
            baseline_value = baseline_matrix[row_index][col_index]
            comparison_value = comparison_matrix[row_index][col_index]
            if baseline_value is None or comparison_value is None:
                delta_row.append(0.0)
            else:
                delta_row.append(float(comparison_value) - float(baseline_value))
        delta_matrix.append(delta_row)

    max_abs = max((abs(value) for row in delta_matrix for value in row), default=0.01)
    max_abs = max(max_abs, 0.01)

    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    image = ax.imshow(delta_matrix, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, aspect="auto")
    ax.set_title(f"{comparison_summary['label']} minus {baseline_summary['label']}")
    ax.set_xticks(range(len(ALLOW_ORDER)))
    ax.set_xticklabels([ALLOW_LABELS[value] for value in ALLOW_ORDER])
    ax.set_yticks(range(len(POSITION_ORDER)))
    ax.set_yticklabels(list(POSITION_ORDER))
    ax.set_xlabel("allow_incorrect_answers")
    ax.set_ylabel("position")

    for row_index, row in enumerate(delta_matrix):
        for col_index, value in enumerate(row):
            ax.text(
                col_index,
                row_index,
                f"{value:+.3f}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="semibold",
                color="#111111",
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _figure_to_base64(fig)


def _combined_records(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for summary in summaries:
        for record in summary.get("records", []):
            merged = dict(record)
            merged["sweep_label"] = summary["label"]
            records.append(merged)
    return records


def _amount_interaction_summary(
    summaries: list[dict[str, Any]],
) -> dict[int, dict[str, dict[str, float | int | None]]]:
    grouped: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for record in _combined_records(summaries):
        items_per_task = record.get("items_per_task")
        config_key = _amount_config_key(record)
        if items_per_task is None or config_key is None:
            continue
        grouped.setdefault(int(items_per_task), {}).setdefault(config_key, []).append(record)

    output: dict[int, dict[str, dict[str, float | int | None]]] = {}
    for items_per_task in sorted(grouped):
        output[items_per_task] = {}
        for config_key, _config_label in AMOUNT_CONFIG_ORDER:
            records = grouped[items_per_task].get(config_key, [])
            if records:
                output[items_per_task][config_key] = _summarize_records(records)
    return output


def _plot_amount_heatmap(
    summaries: list[dict[str, Any]],
    metric: str,
    title: str,
) -> str:
    amount_summary = _amount_interaction_summary(summaries)
    item_values = sorted(amount_summary)
    config_keys = [key for key, _label in AMOUNT_CONFIG_ORDER]
    config_labels = [label for _key, label in AMOUNT_CONFIG_ORDER]

    matrix: list[list[float | None]] = []
    counts: list[list[int]] = []
    for items_per_task in item_values:
        metric_row: list[float | None] = []
        count_row: list[int] = []
        for config_key in config_keys:
            values = amount_summary.get(items_per_task, {}).get(config_key, {})
            value = values.get(metric)
            metric_row.append(value if isinstance(value, (int, float)) else None)
            count_row.append(int(values.get("n", 0) or 0))
        matrix.append(metric_row)
        counts.append(count_row)

    values = [value for row in matrix for value in row if isinstance(value, (int, float))]
    vmin = min(values) if values else 0.0
    vmax = max(values) if values else 1.0
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1e-6

    fig, ax = plt.subplots(figsize=(8.4, max(3.6, 0.72 * max(len(item_values), 1) + 2.1)))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#eef2f7")
    numeric_matrix = [[value if value is not None else math.nan for value in row] for row in matrix]
    image = ax.imshow(numeric_matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(config_labels)))
    ax.set_xticklabels(config_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(item_values)))
    ax.set_yticklabels([str(value) for value in item_values])
    ax.set_xlabel("position / allow_incorrect_answers")
    ax.set_ylabel("items_per_task")

    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            count = counts[row_index][col_index]
            text_value = "—" if value is None else f"{value:.3f}"
            ax.text(
                col_index,
                row_index,
                f"{text_value}\n(n={count})",
                ha="center",
                va="center",
                fontsize=9,
                color="#102030",
                fontweight="semibold",
            )

    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    return _figure_to_base64(fig)


def _build_metric_rows(
    ordered_keys: tuple[tuple[str, str], ...],
    summary_section: dict[str, dict[str, float | int | None]],
) -> str:
    rows: list[str] = []
    for key, label in ordered_keys:
        values = summary_section.get(key, {})
        rows.append(
            "<tr>"
            f"<td>{label}</td>"
            f"<td>{int(values.get('n', 0) or 0)}</td>"
            f"<td>{_format_metric(values.get('top2'))}</td>"
            f"<td>{_format_metric(values.get('top1'))}</td>"
            f"<td>{_format_metric(values.get('pixel2'))}</td>"
            f"<td>{_format_metric(values.get('pixel1'))}</td>"
            "</tr>"
        )
    return "".join(rows)


def _build_amount_metric_rows(summaries: list[dict[str, Any]]) -> str:
    amount_summary = _amount_interaction_summary(summaries)
    rows: list[str] = []
    for items_per_task in sorted(amount_summary):
        for config_key, config_label in AMOUNT_CONFIG_ORDER:
            values = amount_summary[items_per_task].get(config_key)
            if not values:
                continue
            rows.append(
                "<tr>"
                f"<td>{items_per_task}</td>"
                f"<td>{config_label}</td>"
                f"<td>{int(values.get('n', 0) or 0)}</td>"
                f"<td>{_format_metric(values.get('top2'))}</td>"
                f"<td>{_format_metric(values.get('top1'))}</td>"
                f"<td>{_format_metric(values.get('pixel2'))}</td>"
                f"<td>{_format_metric(values.get('pixel1'))}</td>"
                "</tr>"
            )
    return "".join(rows)


def _best_row_html(best_record: dict[str, Any] | None, title: str) -> str:
    if not best_record:
        return f"<div class='note'>{title}: no successful runs</div>"
    return (
        "<div class='best-box'>"
        f"<div class='best-title'>{title}</div>"
        f"<div><strong>Run:</strong> <code>{best_record.get('run_id') or '—'}</code></div>"
        f"<div><strong>Combo:</strong> {best_record.get('combination_id')}</div>"
        f"<div><strong>Top-2:</strong> {_format_metric(best_record.get('top2'))}</div>"
        f"<div><strong>Top-1:</strong> {_format_metric(best_record.get('top1'))}</div>"
        f"<div><strong>Best Pixel Acc @2:</strong> {_format_metric(best_record.get('pixel2'))}</div>"
        f"<div><strong>Best Pixel Acc @1:</strong> {_format_metric(best_record.get('pixel1'))}</div>"
        "</div>"
    )


def build_html_report(
    title: str,
    summaries: list[dict[str, Any]],
    chart_images: dict[str, str],
) -> str:
    generated = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    sweep_sections: list[str] = []
    for summary in summaries:
        interaction_rows = []
        top2_matrix = summary["interactions"]["top2"]["matrix"]
        top1_matrix = summary["interactions"]["top1"]["matrix"]
        counts = summary["interactions"]["top2"]["counts"]
        for row_index, position in enumerate(POSITION_ORDER):
            for col_index, allow_incorrect in enumerate(ALLOW_ORDER):
                interaction_rows.append(
                    "<tr>"
                    f"<td>{position}</td>"
                    f"<td>{ALLOW_LABELS[allow_incorrect]}</td>"
                    f"<td>{counts[row_index][col_index]}</td>"
                    f"<td>{_format_metric(top2_matrix[row_index][col_index])}</td>"
                    f"<td>{_format_metric(top1_matrix[row_index][col_index])}</td>"
                    "</tr>"
                )

        sweep_sections.append(
            "<section class='sweep-card'>"
            f"<h2>{summary['label']}</h2>"
            f"<div class='meta-line'><strong>Source:</strong> <code>{summary['path']}</code></div>"
            f"<div class='meta-line'><strong>Title:</strong> {summary['title']}</div>"
            f"<div class='meta-line'><strong>Generated:</strong> {summary['generated'] or '—'}</div>"
            f"<div class='meta-line'><strong>Successful runs:</strong> {summary['successful_runs']}</div>"
            "<div class='best-grid'>"
            f"{_best_row_html(summary['best_overall'], 'Best overall')}"
            f"{_best_row_html(summary['best_enabled'], 'Best self-TTT enabled')}"
            "</div>"
            "<h3>Functional Config Averages</h3>"
            "<table><thead><tr><th>Config</th><th>N</th><th>Top-2</th><th>Top-1</th><th>BestPix@2</th><th>BestPix@1</th></tr></thead><tbody>"
            f"{_build_metric_rows(FUNCTIONAL_CONFIG_ORDER, summary['functional'])}"
            "</tbody></table>"
            "<h3>Matched After Comparison</h3>"
            "<table><thead><tr><th>Config</th><th>N</th><th>Top-2</th><th>Top-1</th><th>BestPix@2</th><th>BestPix@1</th></tr></thead><tbody>"
            f"{_build_metric_rows(AFTER_COMPARISON_ORDER, summary['after_compare'])}"
            "</tbody></table>"
            "<h3>Enabled-Only Interaction Means</h3>"
            "<table><thead><tr><th>Position</th><th>Allow Incorrect</th><th>N</th><th>Top-2</th><th>Top-1</th></tr></thead><tbody>"
            f"{''.join(interaction_rows)}"
            "</tbody></table>"
            "</section>"
        )

    chart_sections = []
    for key, heading in (
        ("functional_top2", "Functional Config Means · Top-2"),
        ("functional_top1", "Functional Config Means · Top-1"),
        ("after_top2", "Matched After Comparison · Top-2"),
        ("after_top1", "Matched After Comparison · Top-1"),
        ("amount_top2", "Items/Task Interaction Heatmap · Top-2"),
        ("amount_top1", "Items/Task Interaction Heatmap · Top-1"),
        ("amount_pixel2", "Items/Task Interaction Heatmap · Best Pixel Acc @2"),
        ("interaction_top2", "Enabled-Only Interaction Heatmaps · Top-2"),
        ("interaction_top1", "Enabled-Only Interaction Heatmaps · Top-1"),
    ):
        if key not in chart_images:
            continue
        chart_sections.append(
            "<section class='chart-card'>"
            f"<h2>{heading}</h2>"
            f"<img src='data:image/png;base64,{chart_images[key]}' alt='{heading}'/>"
            "</section>"
        )

    for key, image_data in chart_images.items():
        if not key.startswith("delta_"):
            continue
        metric_label = "Top-2" if key.endswith("top2") else "Top-1"
        chart_sections.append(
            "<section class='chart-card'>"
            f"<h2>Delta Interaction Heatmap · {metric_label}</h2>"
            f"<img src='data:image/png;base64,{image_data}' alt='{metric_label} delta heatmap'/>"
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{title}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f4f6f8; color: #1b1f24; }}
    .page {{ max-width: 1400px; margin: 0 auto; padding: 24px; }}
    h1 {{ margin: 0 0 8px; }}
    h2 {{ margin: 0 0 10px; font-size: 1.1rem; }}
    h3 {{ margin: 18px 0 10px; font-size: 1rem; }}
    .subtitle {{ color: #54606c; margin-bottom: 18px; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
    .chart-card, .sweep-card {{ background: white; border: 1px solid #d8dee4; border-radius: 12px; padding: 16px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05); }}
    .chart-card img {{ width: 100%; height: auto; display: block; }}
    .sweep-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; margin-top: 18px; }}
    .best-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 14px 0; }}
    .best-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }}
    .best-title {{ font-weight: 700; margin-bottom: 8px; }}
    .meta-line {{ margin: 4px 0; color: #3f4954; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; font-size: 0.92rem; }}
    th {{ background: #111827; color: white; }}
    tr:nth-child(even) {{ background: #f8fafc; }}
    code {{ background: #eef2f7; padding: 1px 4px; border-radius: 4px; }}
    .note {{ color: #6b7280; }}
  </style>
</head>
<body>
  <div class="page">
    <h1>{title}</h1>
    <div class="subtitle">Generated {generated}. Charts are annotated directly with the metric values used in the comparison.</div>
    <div class="chart-grid">
      {''.join(chart_sections)}
    </div>
    <section class="sweep-card amount-table">
      <h2>Pooled Items/Task Interaction Averages</h2>
      <table><thead><tr><th>Items/Task</th><th>Config</th><th>N</th><th>Top-2</th><th>Top-1</th><th>BestPix@2</th><th>BestPix@1</th></tr></thead><tbody>
        {_build_amount_metric_rows(summaries)}
      </tbody></table>
    </section>
    <div class="sweep-grid">
      {''.join(sweep_sections)}
    </div>
  </div>
</body>
</html>"""


def build_json_summary(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "generated": dt.datetime.now(dt.UTC).isoformat(),
        "sweeps": summaries,
    }


def write_report_files(
    title: str,
    summaries: list[dict[str, Any]],
    output_dir: str,
    output_prefix: str,
) -> dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    chart_images = {
        "functional_top2": _plot_grouped_metric_chart(
            summaries,
            "functional",
            FUNCTIONAL_CONFIG_ORDER,
            "top2",
            "Functional config means across sweeps",
        ),
        "functional_top1": _plot_grouped_metric_chart(
            summaries,
            "functional",
            FUNCTIONAL_CONFIG_ORDER,
            "top1",
            "Functional config means across sweeps",
        ),
        "after_top2": _plot_grouped_metric_chart(
            summaries,
            "after_compare",
            AFTER_COMPARISON_ORDER,
            "top2",
            "Matched after comparison across sweeps",
        ),
        "after_top1": _plot_grouped_metric_chart(
            summaries,
            "after_compare",
            AFTER_COMPARISON_ORDER,
            "top1",
            "Matched after comparison across sweeps",
        ),
        "interaction_top2": _plot_interaction_heatmaps(
            summaries,
            "top2",
            "Enabled-only interaction heatmaps",
        ),
        "interaction_top1": _plot_interaction_heatmaps(
            summaries,
            "top1",
            "Enabled-only interaction heatmaps",
        ),
        "amount_top2": _plot_amount_heatmap(
            summaries,
            "top2",
            "Items/task by position and allow setting",
        ),
        "amount_top1": _plot_amount_heatmap(
            summaries,
            "top1",
            "Items/task by position and allow setting",
        ),
        "amount_pixel2": _plot_amount_heatmap(
            summaries,
            "pixel2",
            "Items/task by position and allow setting",
        ),
    }

    if len(summaries) >= 2:
        baseline_summary = summaries[0]
        for comparison_summary in summaries[1:]:
            slug = comparison_summary["label"].lower().replace(" ", "_").replace("/", "_")
            chart_images[f"delta_{slug}_top2"] = _plot_delta_heatmap(baseline_summary, comparison_summary, "top2")
            chart_images[f"delta_{slug}_top1"] = _plot_delta_heatmap(baseline_summary, comparison_summary, "top1")

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
    html_path = os.path.join(output_dir, f"{output_prefix}_{timestamp}.html")
    json_path = os.path.join(output_dir, f"{output_prefix}_{timestamp}.json")

    html_text = build_html_report(title, summaries, chart_images)
    with open(html_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(html_text)
    with open(json_path, "w", encoding="utf-8") as file_obj:
        json.dump(build_json_summary(summaries), file_obj, indent=2)

    return {"html": html_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labeled self-TTT interaction comparison charts.")
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        help="Report spec in the form LABEL=path/to/report.json or just path/to/report.json.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Self-TTT Interaction Comparison",
        help="Title shown in the generated HTML report.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated report files.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="self_ttt_interaction_report",
        help="Filename prefix for generated report files.",
    )
    args = parser.parse_args()

    sweeps = []
    for report_spec in args.report:
        label, path = _parse_report_spec(report_spec)
        sweeps.append(load_sweep_data(path, label=label))

    summaries = [build_sweep_summary(sweep) for sweep in sweeps]
    output_paths = write_report_files(args.title, summaries, args.output_dir, args.output_prefix)
    print(f"📝 Charts written: {output_paths['html']} | {output_paths['json']}")


if __name__ == "__main__":
    main()
