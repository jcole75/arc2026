#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from html import unescape
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PLANNED_PROFILES = [
    {"name": "local_r32_lr5e-6", "learning_rate": 5e-6, "lora_r": 32, "lora_alpha": 64.0, "enable_embed_lora": False},
    {"name": "local_r32_lr1e-5", "learning_rate": 1e-5, "lora_r": 32, "lora_alpha": 64.0, "enable_embed_lora": False},
    {"name": "local_r64_lr5e-6", "learning_rate": 5e-6, "lora_r": 64, "lora_alpha": 128.0, "enable_embed_lora": False},
    {"name": "local_r64_lr1e-5", "learning_rate": 1e-5, "lora_r": 64, "lora_alpha": 128.0, "enable_embed_lora": False},
    {"name": "bridge_r128_lr8e-6", "learning_rate": 8e-6, "lora_r": 128, "lora_alpha": 64.0, "enable_embed_lora": False},
    {"name": "bridge_r128_lr1e-5", "learning_rate": 1e-5, "lora_r": 128, "lora_alpha": 64.0, "enable_embed_lora": False},
    {"name": "kaggle_r256_gc_lr1e-5", "learning_rate": 1e-5, "lora_r": 256, "lora_alpha": 32.0, "enable_embed_lora": True},
    {"name": "kaggle_r256_gc_lr2e-5", "learning_rate": 2e-5, "lora_r": 256, "lora_alpha": 32.0, "enable_embed_lora": True},
    {"name": "kaggle_r256_gc_lr5e-5", "learning_rate": 5e-5, "lora_r": 256, "lora_alpha": 32.0, "enable_embed_lora": True},
    {"name": "kaggle_r128_lr2e-5", "learning_rate": 2e-5, "lora_r": 128, "lora_alpha": 64.0, "enable_embed_lora": True},
    {"name": "kaggle_r128_lr5e-5", "learning_rate": 5e-5, "lora_r": 128, "lora_alpha": 64.0, "enable_embed_lora": True},
]

DEFAULT_TASKS = [
    "task_18",
    "task_31",
    "task_32",
    "task_35",
    "task_37",
    "task_38",
    "task_41",
    "task_53",
    "task_54",
    "task_57",
    "task_62",
]

SUCCESS_ROW_RE = re.compile(r"<tr class='status-success'>(.*?)</tr>", re.S)
PARAM_ITEM_RE = re.compile(r"<strong>([^<]+)</strong>=<code>([^<]*)</code>")
TAG_RE = re.compile(r"<[^>]+>")


def _norm_float(value: object) -> str:
    return format(float(value), ".12g")


def _boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _profile_key(*, learning_rate: object, lora_r: object, lora_alpha: object, enable_embed_lora: object) -> tuple[str, int, str, bool]:
    return (
        _norm_float(learning_rate),
        int(lora_r),
        _norm_float(lora_alpha),
        _boolish(enable_embed_lora),
    )


def _profile_key_from_profile(profile: dict[str, object]) -> tuple[str, int, str, bool]:
    return _profile_key(
        learning_rate=profile["learning_rate"],
        lora_r=profile["lora_r"],
        lora_alpha=profile["lora_alpha"],
        enable_embed_lora=profile["enable_embed_lora"],
    )


def _normalize_param_key(key: str) -> str:
    key = str(key).strip()
    if key == "lora.r":
        return "training.lora.r"
    if key == "lora.alpha":
        return "training.lora.alpha"
    return key


def _strip_tags(html_text: str) -> str:
    return unescape(TAG_RE.sub("", html_text)).strip()


def _extract_metric(score_html: str, label: str) -> float | None:
    match = re.search(rf"<div>{re.escape(label)}: ([^<]+)</div>", score_html)
    if not match:
        return None
    raw = match.group(1).strip().replace("% of file", "")
    try:
        return float(raw)
    except Exception:
        return None


def _extract_task_list(row_html: str, summary_label: str) -> list[str]:
    match = re.search(
        rf"<summary>{re.escape(summary_label)}</summary><div[^>]*><code>(.*?)</code></div>",
        row_html,
        re.S,
    )
    if not match:
        return []
    raw = unescape(match.group(1)).strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _compact_profile_label(row: dict[str, object]) -> str:
    lr = _norm_float(row["learning_rate"])
    alpha = _norm_float(row["lora_alpha"])
    embed = "e1" if row["enable_embed_lora"] else "e0"
    return f"#{row['combination_id']} lr={lr}\nr={row['lora_r']} a={alpha} {embed}"


def _pair_label(profile: dict[str, object]) -> str:
    alpha = _norm_float(profile["lora_alpha"])
    embed = "e1" if profile["enable_embed_lora"] else "e0"
    return f"r{profile['lora_r']}/a{alpha}\n{embed}"


def _locate_html_report(report_path: Path) -> Path:
    if report_path.suffix.lower() == ".html":
        return report_path
    sibling = report_path.with_suffix(".html")
    if sibling.exists():
        return sibling
    raise FileNotFoundError(f"Could not locate HTML report next to {report_path}")


def parse_completed_rows(report_path: Path) -> list[dict[str, object]]:
    html_path = _locate_html_report(report_path)
    text = html_path.read_text()
    rows: list[dict[str, object]] = []
    for row_match in SUCCESS_ROW_RE.finditer(text):
        row_html = row_match.group(1)
        cells = re.findall(r"<td>(.*?)</td>", row_html, re.S)
        if len(cells) < 5:
            continue
        id_match = re.match(r"\s*(\d+)", _strip_tags(cells[0]))
        if not id_match:
            continue
        params: dict[str, str] = {}
        for raw_key, raw_value in PARAM_ITEM_RE.findall(cells[4]):
            params[_normalize_param_key(unescape(raw_key))] = unescape(raw_value)
        learning_rate = params.get("training.learning_rate")
        lora_r = params.get("training.lora.r")
        lora_alpha = params.get("training.lora.alpha")
        enable_embed_lora = params.get("general.enable_embed_lora", "False")
        if learning_rate is None or lora_r is None or lora_alpha is None:
            continue
        rows.append(
            {
                "combination_id": int(id_match.group(1)),
                "top1": _extract_metric(cells[1], "Top1") or 0.0,
                "top2": _extract_metric(cells[1], "Top2") or 0.0,
                "topmax": _extract_metric(cells[1], "TopMax") or 0.0,
                "pixel1": _extract_metric(cells[1], "Pixel1") or 0.0,
                "pixel2": _extract_metric(cells[1], "Pixel2") or 0.0,
                "loaded": int(_extract_metric(cells[1], "Loaded") or 0),
                "attempted": int(_extract_metric(cells[1], "Attempted") or 0),
                "unattempted": int(_extract_metric(cells[1], "Unattempted") or 0),
                "top1_solved_count": int(_extract_metric(cells[1], "Top-1 Solved") or 0),
                "top2_solved_count": int(_extract_metric(cells[1], "Top-2 Solved") or 0),
                "topmax_solved_count": int(_extract_metric(cells[1], "Top-Max Solved") or 0),
                "duration_s": float(_strip_tags(cells[2]).removesuffix("s") or 0.0),
                "learning_rate": float(learning_rate),
                "lora_r": int(float(lora_r)),
                "lora_alpha": float(lora_alpha),
                "enable_embed_lora": _boolish(enable_embed_lora),
                "incorrect_ids_top2": _extract_task_list(row_html, "Incorrect IDs (Top-2)"),
                "unattempted_ids": _extract_task_list(row_html, "Unattempted IDs"),
            }
        )
    return sorted(rows, key=lambda row: int(row["combination_id"]))


def _plot_combo_ranking(rows: list[dict[str, object]], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"])), reverse=True)
    labels = [_compact_profile_label(row) for row in ordered]
    x = np.arange(len(ordered))
    top1 = [float(row["top1"]) for row in ordered]
    top2 = [float(row["top2"]) for row in ordered]

    fig, ax = plt.subplots(figsize=(max(8.5, len(ordered) * 1.6), 5.6), dpi=200)
    width = 0.36
    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1", color="#2f6b3b")
    bars2 = ax.bar(x + width / 2, top2, width, label="Top-2", color="#d4882a")
    ax.set_ylim(0.0, max(top2 + [0.5]) + 0.08)
    ax.set_ylabel("Score")
    ax.set_title("Completed Follow-Up Profiles Ranked by Top-2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.01,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_heatmap(
    rows: list[dict[str, object]],
    *,
    value_key: str,
    title: str,
    out_path: Path,
) -> None:
    planned_lrs = [label for _, label in sorted({(float(profile["learning_rate"]), _norm_float(profile["learning_rate"])) for profile in PLANNED_PROFILES})]
    pair_entries = sorted(
        {
            (
                int(profile["lora_r"]),
                float(profile["lora_alpha"]),
                1 if bool(profile["enable_embed_lora"]) else 0,
                _pair_label(profile),
            )
            for profile in PLANNED_PROFILES
        }
    )
    planned_pairs = [label for _, _, _, label in pair_entries]
    matrix = np.full((len(planned_lrs), len(planned_pairs)), np.nan)
    for row in rows:
        lr_label = _norm_float(row["learning_rate"])
        pair = _pair_label(row)
        matrix[planned_lrs.index(lr_label), planned_pairs.index(pair)] = float(row[value_key])

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(max(8.0, len(planned_pairs) * 1.5), max(4.2, len(planned_lrs) * 0.9)), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0.0, vmax=0.5, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(planned_pairs)))
    ax.set_xticklabels(planned_pairs, fontsize=9)
    ax.set_yticks(np.arange(len(planned_lrs)))
    ax.set_yticklabels(planned_lrs, fontsize=9)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            text = "N/A" if math.isnan(value) else f"{value:.3f}"
            ax.text(c, r, text, ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Score")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_task_summary(rows: list[dict[str, object]], out_path: Path) -> None:
    completed = len(rows)
    success_counts = []
    unattempted_counts = []
    for task_id in DEFAULT_TASKS:
        failure_count = sum(1 for row in rows if task_id in row["incorrect_ids_top2"])
        success_counts.append(completed - failure_count)
        unattempted_counts.append(sum(1 for row in rows if task_id in row["unattempted_ids"]))

    y = np.arange(len(DEFAULT_TASKS))
    fig, ax = plt.subplots(figsize=(8.8, max(4.8, len(DEFAULT_TASKS) * 0.45)), dpi=200)
    height = 0.36
    bars1 = ax.barh(y - height / 2, success_counts, height, color="#3c8d40", label="Top-2 successes")
    bars2 = ax.barh(y + height / 2, unattempted_counts, height, color="#c86f31", label="Unattempted")
    ax.set_xlim(0, max(completed, max(success_counts + unattempted_counts)) + 0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(DEFAULT_TASKS, fontsize=9)
    ax.set_xlabel("Completed runs")
    ax.set_title("Task Outcomes Across Completed Profiles")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    for bars in (bars1, bars2):
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.06, bar.get_y() + bar.get_height() / 2, f"{int(width)}", va="center", fontsize=8)

    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_completion_status(rows: list[dict[str, object]], out_path: Path) -> list[dict[str, object]]:
    completed_keys = {_profile_key_from_profile(row) for row in rows}
    planned = []
    for combo_id, profile in enumerate(PLANNED_PROFILES):
        item = dict(profile)
        item["combination_id"] = combo_id
        item["completed"] = _profile_key_from_profile(profile) in completed_keys
        planned.append(item)

    y = np.arange(len(planned))
    values = [1 for _ in planned]
    colors = ["#3c8d40" if item["completed"] else "#d4882a" for item in planned]
    labels = [f"#{item['combination_id']} {item['name']}" for item in planned]

    fig, ax = plt.subplots(figsize=(10.4, max(5.6, len(planned) * 0.42)), dpi=200)
    bars = ax.barh(y, values, color=colors)
    ax.set_xlim(0, 1.35)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xticks([])
    ax.set_title("Follow-Up Sweep Completion Status")
    ax.grid(False)

    for bar, item in zip(bars, planned, strict=False):
        status = "done" if item["completed"] else "remaining"
        ax.text(1.03, bar.get_y() + bar.get_height() / 2, status, va="center", fontsize=9)

    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return planned


def _write_combo_metrics(rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = [
        "combination_id",
        "learning_rate",
        "lora_r",
        "lora_alpha",
        "enable_embed_lora",
        "top1",
        "top2",
        "topmax",
        "pixel1",
        "pixel2",
        "attempted",
        "unattempted",
        "duration_s",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _write_remaining_profiles(planned: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = ["combination_id", "name", "learning_rate", "lora_r", "lora_alpha", "enable_embed_lora", "completed"]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in planned:
            writer.writerow({key: item[key] for key in fieldnames})


def _write_summary(
    report_path: Path,
    rows: list[dict[str, object]],
    planned: list[dict[str, object]],
    out_path: Path,
) -> None:
    completed = len(rows)
    remaining = [item for item in planned if not item["completed"]]
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"])), reverse=True)
    best = ordered[0]
    mean_top2 = sum(float(row["top2"]) for row in rows) / completed
    task_35_unattempted = sum(1 for row in rows if "task_35" in row["unattempted_ids"])
    hard_failures = []
    for task_id in DEFAULT_TASKS:
        fail_count = sum(1 for row in rows if task_id in row["incorrect_ids_top2"])
        if fail_count == completed:
            hard_failures.append(task_id)

    lines = [
        f"# NVARC Qwen Single-Task Follow-Up Partial Report Analysis",
        "",
        f"Source report: `{report_path}`",
        "",
        f"- Completed profiles recovered: {completed} / {len(PLANNED_PROFILES)}",
        f"- Remaining profiles: {len(remaining)}",
        f"- The JSON report was truncated; recovery used the intact HTML report to analyze the finished rows.",
        f"- Best completed profile: combo {best['combination_id']} (`lr={_norm_float(best['learning_rate'])}, r={best['lora_r']}, alpha={_norm_float(best['lora_alpha'])}, embed={int(bool(best['enable_embed_lora']))}`) with top-1 `{best['top1']:.3f}` and top-2 `{best['top2']:.3f}`.",
        f"- Mean top-2 across completed profiles: `{mean_top2:.3f}`.",
        f"- `task_35` was unattempted in `{task_35_unattempted}/{completed}` completed runs.",
        f"- Top-2 failures in every completed run: `{', '.join(hard_failures) if hard_failures else 'none'}`.",
        "",
        "## Remaining Profiles",
        "",
    ]
    for item in remaining:
        lines.append(
            f"- combo {item['combination_id']}: `{item['name']}` "
            f"(lr={_norm_float(item['learning_rate'])}, r={item['lora_r']}, "
            f"alpha={_norm_float(item['lora_alpha'])}, embed={int(bool(item['enable_embed_lora']))})"
        )
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a partial NVARC Qwen single-task follow-up report")
    parser.add_argument("report_path", type=Path, help="Path to the JSON or HTML report artifact")
    args = parser.parse_args()

    report_path = args.report_path
    if not report_path.is_absolute():
        report_path = Path.cwd() / report_path
    rows = parse_completed_rows(report_path)
    if not rows:
        raise SystemExit(f"No completed rows recovered from {report_path}")

    stem = report_path.with_suffix("")
    plot_dir = stem.parent / f"{stem.name}_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    _plot_combo_ranking(rows, plot_dir / "combo_ranking_top1_top2.png")
    _plot_heatmap(rows, value_key="top1", title="Top-1 Score Heatmap (Completed Rows Only)", out_path=plot_dir / "top1_heatmap_lr_pair.png")
    _plot_heatmap(rows, value_key="top2", title="Top-2 Score Heatmap (Completed Rows Only)", out_path=plot_dir / "top2_heatmap_lr_pair.png")
    _plot_task_summary(rows, plot_dir / "task_top2_success_unattempted.png")
    planned = _plot_completion_status(rows, plot_dir / "profile_completion_status.png")
    _write_combo_metrics(rows, plot_dir / "completed_combo_metrics.csv")
    _write_remaining_profiles(planned, plot_dir / "planned_profile_status.csv")

    summary_path = stem.parent / f"{stem.name}_analysis.md"
    _write_summary(report_path, rows, planned, summary_path)

    print(f"Wrote summary: {summary_path}")
    print(f"Wrote plots to: {plot_dir}")


if __name__ == "__main__":
    main()
