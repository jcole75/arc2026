#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SELECTION_LABELS = {
    "score_kgmon": "kgmon",
    "score_full_probmul_3": "full-prob",
    "score_beam_only_probmul_3": "beam-only",
}

SELECTION_ORDER = ["score_kgmon", "score_full_probmul_3", "score_beam_only_probmul_3"]

PARAM_KEY_FIELDS = [
    "training.learning_rate",
    "training.gradient_accumulation_steps",
    "training.nvarc_notebook_train_augs",
    "inference.nvarc_notebook_selection_algorithm",
    "inference.dfs_min_prob",
    "inference.nvarc_notebook_num_guesses",
    "inference.nvarc_notebook_rerank_enabled",
    "training.lora.r",
    "training.lora.alpha",
]


def _boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _selection_label(selection: str) -> str:
    return SELECTION_LABELS.get(selection, selection)


def _profile_label(row: dict[str, object]) -> str:
    return (
        f"lr={float(row['lr']):.0e} "
        f"ga={int(row['ga'])} "
        f"aug={int(row['train_augs'])}\n"
        f"{_selection_label(str(row['selection']))} "
        f"p={float(row['dfs_min_prob']):.2f} "
        f"g={int(row['num_guesses'])}"
    )


def _param_key(params: dict[str, object]) -> tuple[object, ...]:
    normalized = dict(params)
    normalized.setdefault("training.gradient_accumulation_steps", 1)
    return tuple(normalized.get(field) for field in PARAM_KEY_FIELDS)


def load_rows(report_paths: list[Path]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    unique_rows: dict[tuple[object, ...], dict[str, object]] = {}
    raw_rows: list[dict[str, object]] = []

    for report_path in report_paths:
        data = json.loads(report_path.read_text())
        for combo in data.get("combinations", []):
            params = combo.get("parameters_used") or {}
            score = combo.get("score") or {}
            row = {
                "source_report": report_path.name,
                "combination_id": int(combo.get("combination_id") or 0),
                "status": str(combo.get("status") or ""),
                "duration_sec": float(combo.get("duration_sec") or 0.0),
                "error": str(combo.get("error") or ""),
                "lr": float(params.get("training.learning_rate") or 0.0),
                "ga": int(params.get("training.gradient_accumulation_steps") or 1),
                "train_augs": int(params.get("training.nvarc_notebook_train_augs") or 0),
                "selection": str(params.get("inference.nvarc_notebook_selection_algorithm") or ""),
                "dfs_min_prob": float(params.get("inference.dfs_min_prob") or 0.0),
                "num_guesses": int(params.get("inference.nvarc_notebook_num_guesses") or 0),
                "rerank_enabled": _boolish(params.get("inference.nvarc_notebook_rerank_enabled")),
                "lora_r": int(params.get("training.lora.r") or 0),
                "lora_alpha": float(params.get("training.lora.alpha") or 0.0),
                "top1": float(score.get("top1_score") or 0.0) if isinstance(score, dict) else None,
                "top2": float(score.get("top2_score") or 0.0) if isinstance(score, dict) else None,
                "topmax": float(score.get("top_max_score") or 0.0) if isinstance(score, dict) else None,
                "pixel1": float(score.get("pixel_acc_top1") or 0.0) if isinstance(score, dict) else None,
                "pixel2": float(score.get("pixel_acc_top2") or 0.0) if isinstance(score, dict) else None,
                "attempted": int(score.get("attempted_tasks") or 0) if isinstance(score, dict) else None,
                "loaded": int(score.get("loaded_tasks") or 0) if isinstance(score, dict) else None,
                "unattempted": int(score.get("unattempted_tasks") or 0) if isinstance(score, dict) else None,
                "top2_solved_count": int(score.get("top2_solved_tasks") or 0) if isinstance(score, dict) else None,
            }
            raw_rows.append(row)
            unique_rows[_param_key(params)] = row

    deduped_rows = list(unique_rows.values())
    deduped_rows.sort(
        key=lambda row: (
            row["lr"],
            row["ga"],
            row["train_augs"],
            row["selection"],
            row["dfs_min_prob"],
            row["num_guesses"],
            row["source_report"],
            row["combination_id"],
        )
    )
    return raw_rows, deduped_rows


def _success_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if row["status"] == "success"]


def _full_coverage_success_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        row
        for row in _success_rows(rows)
        if row["attempted"] is not None
        and row["loaded"] is not None
        and int(row["attempted"]) == int(row["loaded"])
        and int(row["unattempted"] or 0) == 0
    ]


def _partial_success_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        row
        for row in _success_rows(rows)
        if row["attempted"] is not None
        and row["loaded"] is not None
        and int(row["attempted"]) < int(row["loaded"])
    ]


def _failed_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if row["status"] == "failed"]


def _plot_combo_ranking(rows: list[dict[str, object]], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"]), float(row["pixel2"])), reverse=True)
    labels = [_profile_label(row) for row in ordered]
    x = np.arange(len(ordered))
    top1 = [float(row["top1"]) for row in ordered]
    top2 = [float(row["top2"]) for row in ordered]

    fig, ax = plt.subplots(figsize=(max(12.0, len(ordered) * 0.7), 6.2), dpi=200)
    width = 0.36
    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1", color="#2f6b3b")
    bars2 = ax.bar(x + width / 2, top2, width, label="Top-2", color="#d4882a")
    ax.set_ylim(0.0, max(top2 + [0.35]) + 0.08)
    ax.set_ylabel("Score")
    ax.set_title("Full-Coverage Joint Configs Ranked by Top-2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.008,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_lr_aug_heatmap(rows: list[dict[str, object]], out_path: Path) -> None:
    lrs = sorted({float(row["lr"]) for row in rows})
    train_augs = sorted({int(row["train_augs"]) for row in rows})
    matrix = np.full((len(lrs), len(train_augs)), np.nan)
    counts = np.zeros((len(lrs), len(train_augs)), dtype=int)

    grouped: dict[tuple[float, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(float(row["lr"]), int(row["train_augs"]))].append(row)

    for i, lr in enumerate(lrs):
        for j, aug in enumerate(train_augs):
            items = grouped.get((lr, aug), [])
            if not items:
                continue
            matrix[i, j] = mean(float(item["top2"]) for item in items)
            counts[i, j] = len(items)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(max(6.8, len(train_augs) * 1.3), max(4.6, len(lrs) * 0.9)), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0.0, vmax=max(np.nanmax(matrix), 0.35), aspect="auto")
    ax.set_title("Mean Top-2 by LR and Train Augs (Full Coverage)")
    ax.set_xticks(np.arange(len(train_augs)))
    ax.set_xticklabels([str(value) for value in train_augs], fontsize=9)
    ax.set_yticks(np.arange(len(lrs)))
    ax.set_yticklabels([format(value, ".0e") for value in lrs], fontsize=9)
    ax.set_xlabel("Train augs")
    ax.set_ylabel("Learning rate")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = "N/A" if np.isnan(value) else f"{value:.3f}\n(n={counts[i, j]})"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Top-2")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_selection_ga_heatmap(rows: list[dict[str, object]], out_path: Path) -> None:
    selections = [selection for selection in SELECTION_ORDER if any(row["selection"] == selection for row in rows)]
    gas = sorted({int(row["ga"]) for row in rows})
    matrix = np.full((len(selections), len(gas)), np.nan)
    counts = np.zeros((len(selections), len(gas)), dtype=int)

    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["selection"]), int(row["ga"]))].append(row)

    for i, selection in enumerate(selections):
        for j, ga in enumerate(gas):
            items = grouped.get((selection, ga), [])
            if not items:
                continue
            matrix[i, j] = mean(float(item["top2"]) for item in items)
            counts[i, j] = len(items)

    cmap = plt.cm.YlOrBr.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(max(6.4, len(gas) * 1.6), max(4.2, len(selections) * 1.0)), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0.0, vmax=max(np.nanmax(matrix), 0.35), aspect="auto")
    ax.set_title("Mean Top-2 by Selection Family and Grad Acc (Full Coverage)")
    ax.set_xticks(np.arange(len(gas)))
    ax.set_xticklabels([str(value) for value in gas], fontsize=9)
    ax.set_yticks(np.arange(len(selections)))
    ax.set_yticklabels([_selection_label(selection) for selection in selections], fontsize=9)
    ax.set_xlabel("Gradient accumulation")
    ax.set_ylabel("Selection family")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = "N/A" if np.isnan(value) else f"{value:.3f}\n(n={counts[i, j]})"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Top-2")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_top2_per_hour_lr_aug_heatmap(rows: list[dict[str, object]], out_path: Path) -> None:
    lrs = sorted({float(row["lr"]) for row in rows})
    train_augs = sorted({int(row["train_augs"]) for row in rows})
    matrix = np.full((len(lrs), len(train_augs)), np.nan)
    counts = np.zeros((len(lrs), len(train_augs)), dtype=int)

    grouped: dict[tuple[float, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(float(row["lr"]), int(row["train_augs"]))].append(row)

    for i, lr in enumerate(lrs):
        for j, aug in enumerate(train_augs):
            items = grouped.get((lr, aug), [])
            if not items:
                continue
            matrix[i, j] = mean((float(item["top2"]) / float(item["duration_sec"])) * 3600.0 for item in items)
            counts[i, j] = len(items)

    cmap = plt.cm.YlGn.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(max(6.8, len(train_augs) * 1.3), max(4.6, len(lrs) * 0.9)), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0.0, vmax=max(np.nanmax(matrix), 0.2), aspect="auto")
    ax.set_title("Mean Top-2 per Hour by LR and Train Augs (Full Coverage)")
    ax.set_xticks(np.arange(len(train_augs)))
    ax.set_xticklabels([str(value) for value in train_augs], fontsize=9)
    ax.set_yticks(np.arange(len(lrs)))
    ax.set_yticklabels([format(value, ".0e") for value in lrs], fontsize=9)
    ax.set_xlabel("Train augs")
    ax.set_ylabel("Learning rate")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = "N/A" if np.isnan(value) else f"{value:.3f}\n(n={counts[i, j]})"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Top-2 per hour")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_top2_vs_runtime(rows: list[dict[str, object]], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["duration_sec"]), -float(row["top2"])))
    x = [float(row["duration_sec"]) / 60.0 for row in ordered]
    y = [float(row["top2"]) for row in ordered]

    pareto_rows: list[dict[str, object]] = []
    for i, row in enumerate(ordered):
        dominated = False
        for j, other in enumerate(ordered):
            if i == j:
                continue
            if (
                float(other["top2"]) >= float(row["top2"])
                and float(other["duration_sec"]) <= float(row["duration_sec"])
                and (
                    float(other["top2"]) > float(row["top2"])
                    or float(other["duration_sec"]) < float(row["duration_sec"])
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto_rows.append(row)

    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=200)
    ax.scatter(x, y, s=45, color="#6c8ebf", alpha=0.8, label="Full-coverage configs")

    pareto_x = [float(row["duration_sec"]) / 60.0 for row in pareto_rows]
    pareto_y = [float(row["top2"]) for row in pareto_rows]
    ax.scatter(pareto_x, pareto_y, s=70, color="#c65f2c", label="Pareto front")

    for row in pareto_rows:
        ax.text(
            float(row["duration_sec"]) / 60.0 + 0.6,
            float(row["top2"]) + 0.01,
            f"#{row['combination_id']} {_selection_label(str(row['selection']))}\n"
            f"lr={float(row['lr']):.0e}, aug={int(row['train_augs'])}",
            fontsize=8,
            va="bottom",
        )

    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Top-2")
    ax.set_title("Top-2 vs Runtime (Full Coverage)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_failure_breakdown(rows: list[dict[str, object]], out_path: Path) -> None:
    selections = [selection for selection in SELECTION_ORDER if any(row["selection"] == selection for row in rows)]
    train_augs = sorted({int(row["train_augs"]) for row in rows})
    matrix = np.zeros((len(selections), len(train_augs)), dtype=int)

    counts: Counter[tuple[str, int]] = Counter((str(row["selection"]), int(row["train_augs"])) for row in rows)
    for i, selection in enumerate(selections):
        for j, aug in enumerate(train_augs):
            matrix[i, j] = counts.get((selection, aug), 0)

    fig, ax = plt.subplots(figsize=(max(7.0, len(train_augs) * 1.2), max(4.2, len(selections) * 1.0)), dpi=200)
    im = ax.imshow(matrix, cmap=plt.cm.Reds, vmin=0, vmax=max(int(matrix.max()), 1), aspect="auto")
    ax.set_title("Failure Counts by Selection Family and Train Augs")
    ax.set_xticks(np.arange(len(train_augs)))
    ax.set_xticklabels([str(value) for value in train_augs], fontsize=9)
    ax.set_yticks(np.arange(len(selections)))
    ax.set_yticklabels([_selection_label(selection) for selection in selections], fontsize=9)
    ax.set_xlabel("Train augs")
    ax.set_ylabel("Selection family")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=9, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Failures")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_rows_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = [
        "source_report",
        "combination_id",
        "status",
        "lr",
        "ga",
        "train_augs",
        "selection",
        "dfs_min_prob",
        "num_guesses",
        "rerank_enabled",
        "lora_r",
        "lora_alpha",
        "top1",
        "top2",
        "topmax",
        "pixel1",
        "pixel2",
        "attempted",
        "loaded",
        "unattempted",
        "top2_solved_count",
        "duration_sec",
        "error",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def _write_ranked_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"]), float(row["pixel2"])), reverse=True)
    _write_rows_csv(ordered, out_path)


def _write_summary(
    report_paths: list[Path],
    raw_rows: list[dict[str, object]],
    rows: list[dict[str, object]],
    full_rows: list[dict[str, object]],
    partial_rows: list[dict[str, object]],
    failed_rows: list[dict[str, object]],
    out_path: Path,
) -> None:
    best_full = max(full_rows, key=lambda row: (float(row["top2"]), float(row["top1"]), float(row["pixel2"])))
    best_partial = max(partial_rows, key=lambda row: (float(row["top2"]), float(row["top1"]), -int(row["unattempted"]), float(row["pixel2"])))

    def _mean_by(rows_in: list[dict[str, object]], key: str) -> list[str]:
        grouped: dict[object, list[dict[str, object]]] = defaultdict(list)
        for row in rows_in:
            grouped[row[key]].append(row)
        lines: list[str] = []
        for value in sorted(grouped, key=lambda item: (str(type(item)), item)):
            items = grouped[value]
            lines.append(
                f"- `{value}`: n={len(items)}, mean top1={mean(float(item['top1']) for item in items):.3f}, "
                f"mean top2={mean(float(item['top2']) for item in items):.3f}"
            )
        return lines

    failure_counter = Counter(row["selection"] for row in failed_rows)
    fail_aug_counter = Counter(int(row["train_augs"]) for row in failed_rows)
    fail_ga_counter = Counter(int(row["ga"]) for row in failed_rows)
    fail_lr_counter = Counter(float(row["lr"]) for row in failed_rows)

    ordered_full = sorted(full_rows, key=lambda row: (float(row["top2"]), float(row["top1"]), float(row["pixel2"])), reverse=True)
    ordered_partial = sorted(partial_rows, key=lambda row: (float(row["top2"]), float(row["top1"]), -int(row["unattempted"]), float(row["pixel2"])), reverse=True)

    lines = [
        "# NVARC joint sweep combined analysis",
        "",
        "## Inputs",
        "",
    ]
    for report_path in report_paths:
        lines.append(f"- `{report_path}`")

    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- raw rows across reports: {len(raw_rows)}",
            f"- unique parameter sets: {len(rows)}",
            f"- successes: {len(_success_rows(rows))}",
            f"- failures: {len(failed_rows)}",
            f"- full-coverage successes: {len(full_rows)}",
            f"- partial successes: {len(partial_rows)}",
            "",
            "## Best Configs",
            "",
            (
                f"- Best full-coverage config: top1={best_full['top1']:.3f}, top2={best_full['top2']:.3f}, "
                f"lr={best_full['lr']:.0e}, ga={best_full['ga']}, train_augs={best_full['train_augs']}, "
                f"selection={best_full['selection']}, dfs_min_prob={best_full['dfs_min_prob']:.2f}, "
                f"num_guesses={best_full['num_guesses']}, rerank={int(bool(best_full['rerank_enabled']))}, "
                f"source={best_full['source_report']} combo={best_full['combination_id']}"
            ),
            (
                f"- Best partial config: top1={best_partial['top1']:.3f}, top2={best_partial['top2']:.3f}, "
                f"attempted={best_partial['attempted']}, unattempted={best_partial['unattempted']}, "
                f"lr={best_partial['lr']:.0e}, ga={best_partial['ga']}, train_augs={best_partial['train_augs']}, "
                f"selection={best_partial['selection']}, dfs_min_prob={best_partial['dfs_min_prob']:.2f}, "
                f"num_guesses={best_partial['num_guesses']}, source={best_partial['source_report']} "
                f"combo={best_partial['combination_id']}"
            ),
            "",
            "## Full-Coverage Means",
            "",
            "### By learning rate",
            "",
        ]
    )
    lines.extend(_mean_by(full_rows, "lr"))
    lines.extend(["", "### By gradient accumulation", ""])
    lines.extend(_mean_by(full_rows, "ga"))
    lines.extend(["", "### By train augs", ""])
    lines.extend(_mean_by(full_rows, "train_augs"))
    lines.extend(["", "### By selection family", ""])
    lines.extend(_mean_by(full_rows, "selection"))

    lines.extend(
        [
            "",
            "## Failure Breakdown",
            "",
            f"- by selection: {dict(failure_counter)}",
            f"- by train_augs: {dict(sorted(fail_aug_counter.items()))}",
            f"- by grad_acc: {dict(sorted(fail_ga_counter.items()))}",
            f"- by lr: {dict(sorted(fail_lr_counter.items()))}",
            "",
            "## Top 12 Full-Coverage Configs",
            "",
        ]
    )
    for row in ordered_full[:12]:
        lines.append(
            f"- top2={row['top2']:.3f}, top1={row['top1']:.3f}, lr={row['lr']:.0e}, ga={row['ga']}, "
            f"aug={row['train_augs']}, selection={row['selection']}, p={row['dfs_min_prob']:.2f}, "
            f"g={row['num_guesses']}, rerank={int(bool(row['rerank_enabled']))}, "
            f"source={row['source_report']} combo={row['combination_id']}"
        )

    lines.extend(["", "## Top 8 Partial Configs", ""])
    for row in ordered_partial[:8]:
        lines.append(
            f"- top2={row['top2']:.3f}, top1={row['top1']:.3f}, attempted={row['attempted']}, "
            f"unattempted={row['unattempted']}, lr={row['lr']:.0e}, ga={row['ga']}, aug={row['train_augs']}, "
            f"selection={row['selection']}, p={row['dfs_min_prob']:.2f}, g={row['num_guesses']}, "
            f"source={row['source_report']} combo={row['combination_id']}"
        )

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze combined NVARC single-task joint sweep reports")
    parser.add_argument("report_paths", nargs="+", type=Path, help="Joint-sweep JSON reports to combine")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for combined summary, CSVs, and plots",
    )
    args = parser.parse_args()

    report_paths = [path if path.is_absolute() else Path.cwd() / path for path in args.report_paths]
    output_dir = args.output_dir if args.output_dir.is_absolute() else Path.cwd() / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, rows = load_rows(report_paths)
    full_rows = _full_coverage_success_rows(rows)
    partial_rows = _partial_success_rows(rows)
    failed_rows = _failed_rows(rows)

    if not full_rows:
        raise SystemExit("No full-coverage successes found.")

    _plot_combo_ranking(full_rows, output_dir / "combo_ranking_top1_top2_full_coverage.png")
    _plot_lr_aug_heatmap(full_rows, output_dir / "mean_top2_by_lr_and_train_augs_full_coverage.png")
    _plot_selection_ga_heatmap(full_rows, output_dir / "mean_top2_by_selection_and_gradacc_full_coverage.png")
    _plot_top2_per_hour_lr_aug_heatmap(full_rows, output_dir / "mean_top2_per_hour_by_lr_and_train_augs_full_coverage.png")
    _plot_top2_vs_runtime(full_rows, output_dir / "top2_vs_runtime_full_coverage.png")
    _plot_failure_breakdown(failed_rows, output_dir / "failure_counts_by_selection_and_train_augs.png")

    _write_rows_csv(rows, output_dir / "rows_unique.csv")
    _write_ranked_csv(full_rows, output_dir / "ranked_full_coverage.csv")
    _write_ranked_csv(partial_rows, output_dir / "ranked_partial.csv")
    _write_summary(report_paths, raw_rows, rows, full_rows, partial_rows, failed_rows, output_dir / "summary.md")

    print(f"Wrote combined analysis to {output_dir}")


if __name__ == "__main__":
    main()
