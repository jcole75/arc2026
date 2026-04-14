#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILY_ORDER = ["kgmon", "full-prob", "beam-only"]
FAMILY_LABELS = {
    "kgmon": "kgmon rerank",
    "full-prob": "full-prob rerank",
    "beam-only": "beam-only raw",
}
SELECTION_LABELS = {
    "score_kgmon": "kgmon",
    "score_full_probmul_3": "full-prob",
    "score_beam_only_probmul_3": "beam-only",
}


def _norm_float(value: object) -> str:
    return format(float(value), ".12g")


def _boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _family(row: dict[str, object]) -> str:
    if not bool(row["rerank_enabled"]):
        return "beam-only"
    selection = str(row["selection_algorithm"])
    if selection == "score_full_probmul_3":
        return "full-prob"
    return "kgmon"


def _family_label(family: str) -> str:
    return FAMILY_LABELS.get(family, family)


def _compact_label(row: dict[str, object]) -> str:
    return (
        f"#{row['combination_id']} {_family_label(_family(row))}\n"
        f"p={float(row['dfs_min_prob']):.2f} g={int(row['num_guesses'])}"
    )


def _slot_label(prob: float, guesses: int) -> str:
    return f"p={prob:.2f}\ng={guesses}"


def load_rows(report_path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    data = json.loads(report_path.read_text())
    rows: list[dict[str, object]] = []
    for combo in data.get("combinations", []):
        params = combo.get("parameters_used") or {}
        score = combo.get("score") or {}
        if combo.get("status") != "success" or not isinstance(score, dict):
            continue
        rows.append(
            {
                "combination_id": int(combo.get("combination_id") or 0),
                "status": str(combo.get("status") or ""),
                "duration_sec": float(combo.get("duration_sec") or 0.0),
                "run_title": combo.get("run_title"),
                "dfs_min_prob": float(params.get("inference.dfs_min_prob") or 0.0),
                "num_guesses": int(params.get("inference.nvarc_notebook_num_guesses") or 0),
                "selection_algorithm": str(params.get("inference.nvarc_notebook_selection_algorithm") or ""),
                "rerank_enabled": _boolish(params.get("inference.nvarc_notebook_rerank_enabled")),
                "top1": float(score.get("top1_score") or 0.0),
                "top2": float(score.get("top2_score") or 0.0),
                "topmax": float(score.get("top_max_score") or 0.0),
                "pixel1": float(score.get("pixel_acc_top1") or 0.0),
                "pixel2": float(score.get("pixel_acc_top2") or 0.0),
                "attempted": int(score.get("attempted_tasks") or 0),
                "loaded": int(score.get("loaded_tasks") or 0),
                "unattempted": int(score.get("unattempted_tasks") or 0),
                "top1_solved_count": int(score.get("top1_solved_tasks") or 0),
                "top2_solved_count": int(score.get("top2_solved_tasks") or 0),
                "topmax_solved_count": int(score.get("top_max_solved_tasks") or 0),
                "attempted_task_ids": list(score.get("attempted_task_ids") or []),
                "top1_solved_task_ids": list(score.get("top1_solved_task_ids") or []),
                "top2_solved_task_ids": list(score.get("top2_solved_task_ids") or []),
                "top2_incorrect_task_ids": list(score.get("top2_incorrect_task_ids") or []),
                "unattempted_task_ids": list(score.get("unattempted_task_ids") or []),
                "loaded_challenge_ids": list(score.get("loaded_challenge_ids") or []),
            }
        )
    rows.sort(key=lambda row: int(row["combination_id"]))
    return data, rows


def _task_order(rows: list[dict[str, object]]) -> list[str]:
    for row in rows:
        loaded = row.get("loaded_challenge_ids") or []
        if loaded:
            return [str(task_id) for task_id in loaded]
    task_ids = sorted({task_id for row in rows for task_id in row.get("top2_incorrect_task_ids", [])})
    return task_ids


def _plot_combo_ranking(rows: list[dict[str, object]], out_path: Path) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"])), reverse=True)
    labels = [_compact_label(row) for row in ordered]
    x = np.arange(len(ordered))
    top1 = [float(row["top1"]) for row in ordered]
    top2 = [float(row["top2"]) for row in ordered]

    fig, ax = plt.subplots(figsize=(max(9.0, len(ordered) * 1.4), 5.8), dpi=200)
    width = 0.36
    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1", color="#2f6b3b")
    bars2 = ax.bar(x + width / 2, top2, width, label="Top-2", color="#d4882a")
    ax.set_ylim(0.0, max(top2 + [0.35]) + 0.08)
    ax.set_ylabel("Score")
    ax.set_title("Inference Profiles Ranked by Top-2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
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
    formatter: str,
    vmax: float,
    cbar_label: str,
) -> None:
    slots = sorted({(float(row["dfs_min_prob"]), int(row["num_guesses"])) for row in rows})
    families = [family for family in FAMILY_ORDER if any(_family(row) == family for row in rows)]
    matrix = np.full((len(families), len(slots)), np.nan)
    for row in rows:
        family = _family(row)
        slot = (float(row["dfs_min_prob"]), int(row["num_guesses"]))
        matrix[families.index(family), slots.index(slot)] = float(row[value_key])

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#efefef")

    fig, ax = plt.subplots(figsize=(max(8.4, len(slots) * 1.45), max(3.8, len(families) * 0.9)), dpi=200)
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(slots)))
    ax.set_xticklabels([_slot_label(prob, guesses) for prob, guesses in slots], fontsize=9)
    ax.set_yticks(np.arange(len(families)))
    ax.set_yticklabels([_family_label(family) for family in families], fontsize=9)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            text = "N/A" if math.isnan(value) else format(value, formatter)
            ax.text(c, r, text, ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_task_summary(rows: list[dict[str, object]], out_path: Path) -> None:
    task_ids = _task_order(rows)
    completed = len(rows)
    success_counts: list[int] = []
    unattempted_counts: list[int] = []
    for task_id in task_ids:
        success_counts.append(sum(1 for row in rows if task_id in row["top2_solved_task_ids"]))
        unattempted_counts.append(sum(1 for row in rows if task_id in row["unattempted_task_ids"]))

    y = np.arange(len(task_ids))
    fig, ax = plt.subplots(figsize=(8.8, max(4.8, len(task_ids) * 0.45)), dpi=200)
    height = 0.36
    bars1 = ax.barh(y - height / 2, success_counts, height, color="#3c8d40", label="Top-2 successes")
    bars2 = ax.barh(y + height / 2, unattempted_counts, height, color="#c86f31", label="Unattempted")
    ax.set_xlim(0, max(completed, max(success_counts + unattempted_counts + [0])) + 0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(task_ids, fontsize=9)
    ax.set_xlabel("Runs")
    ax.set_title("Task Outcomes Across Inference Profiles")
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


def _plot_family_means(rows: list[dict[str, object]], out_path: Path) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[_family(row)].append(row)

    families = [family for family in FAMILY_ORDER if family in grouped]
    summary_rows: list[dict[str, object]] = []
    for family in families:
        items = grouped[family]
        summary_rows.append(
            {
                "family": family,
                "label": _family_label(family),
                "n": len(items),
                "mean_top1": mean(float(item["top1"]) for item in items),
                "mean_top2": mean(float(item["top2"]) for item in items),
                "mean_attempted": mean(float(item["attempted"]) for item in items),
            }
        )

    x = np.arange(len(summary_rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8.2, len(summary_rows) * 2.4), 5.2), dpi=200)
    bars1 = ax.bar(x - width / 2, [row["mean_top1"] for row in summary_rows], width, label="Mean Top-1", color="#2f6b3b")
    bars2 = ax.bar(x + width / 2, [row["mean_top2"] for row in summary_rows], width, label="Mean Top-2", color="#d4882a")
    ax.set_ylim(0.0, max([row["mean_top2"] for row in summary_rows] + [0.35]) + 0.08)
    ax.set_ylabel("Mean score")
    ax.set_title("Selection-Family Means on the Curated Inference Sweep")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{row['label']}\n(n={row['n']}, mean attempted={row['mean_attempted']:.1f})" for row in summary_rows],
        fontsize=9,
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.008, f"{height:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary_rows


def _write_combo_metrics(rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = [
        "combination_id",
        "dfs_min_prob",
        "num_guesses",
        "selection_algorithm",
        "rerank_enabled",
        "top1",
        "top2",
        "topmax",
        "pixel1",
        "pixel2",
        "attempted",
        "loaded",
        "unattempted",
        "duration_sec",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _write_family_means(summary_rows: list[dict[str, object]], out_path: Path) -> None:
    fieldnames = ["family", "label", "n", "mean_top1", "mean_top2", "mean_attempted"]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def _write_summary(report_path: Path, meta: dict[str, object], rows: list[dict[str, object]], summary_rows: list[dict[str, object]], out_path: Path) -> None:
    total_combos = len(meta.get("combinations") or [])
    successful = len(rows)
    failures = total_combos - successful
    ordered = sorted(rows, key=lambda row: (float(row["top2"]), float(row["top1"])), reverse=True)
    best = ordered[0]

    fully_attempted = [row for row in rows if int(row["attempted"]) == int(row["loaded"])]
    best_full_coverage = None
    if fully_attempted:
        best_full_coverage = max(fully_attempted, key=lambda row: (float(row["top2"]), float(row["top1"])))

    top2_rescue = [row for row in rows if float(row["top2"]) - float(row["top1"]) > 1e-9]
    task_ids = _task_order(rows)
    success_counts = Counter(task_id for row in rows for task_id in row["top2_solved_task_ids"])
    unattempted_counts = Counter(task_id for row in rows for task_id in row["unattempted_task_ids"])

    plateau = [
        row for row in rows if abs(float(row["top2"]) - 0.3) < 1e-9 and int(row["attempted"]) == 10
    ]

    lines = [
        "# NVARC Qwen Single-Task Inference Sweep Analysis",
        "",
        f"Source report: `{report_path}`",
        "",
        f"- Successful profiles: {successful} / {total_combos}",
        f"- Failed profiles: {failures}",
        (
            f"- Best overall profile: combo {best['combination_id']} "
            f"(`{_family_label(_family(best))}`, dfs_min_prob={float(best['dfs_min_prob']):.2f}, num_guesses={int(best['num_guesses'])}) "
            f"with top-1/top-2 `{best['top1']:.3f}/{best['top2']:.3f}` and attempted `{best['attempted']}/{best['loaded']}` tasks."
        ),
    ]
    if plateau:
        combos = ", ".join(str(int(row["combination_id"])) for row in plateau)
        lines.append(
            f"- Near-best 10/11-attempted plateau: combo(s) {combos} each reached top-1/top-2 `0.300/0.300`."
        )
    if best_full_coverage is not None:
        lines.append(
            (
                f"- Best full-coverage profile: combo {best_full_coverage['combination_id']} "
                f"(`{_family_label(_family(best_full_coverage))}`, dfs_min_prob={float(best_full_coverage['dfs_min_prob']):.2f}, "
                f"num_guesses={int(best_full_coverage['num_guesses'])}) with top-1/top-2 "
                f"`{best_full_coverage['top1']:.3f}/{best_full_coverage['top2']:.3f}` on all 11 tasks."
            )
        )
    if top2_rescue:
        rescue_text = ", ".join(
            f"combo {int(row['combination_id'])} (+{float(row['top2']) - float(row['top1']):.3f})" for row in top2_rescue
        )
        lines.append(f"- Top-2 rescue only appeared in the beam-only profiles: {rescue_text}.")
    else:
        lines.append("- No profile gained anything from the second guess; top-1 equaled top-2 everywhere.")

    lines.extend([
        "",
        "## Family Means",
        "",
    ])
    for row in summary_rows:
        lines.append(
            f"- `{row['label']}`: mean top-1 `{row['mean_top1']:.3f}`, mean top-2 `{row['mean_top2']:.3f}`, mean attempted `{row['mean_attempted']:.1f}` across {row['n']} profile(s)."
        )

    lines.extend([
        "",
        "## Task Signal",
        "",
    ])
    for task_id in task_ids:
        lines.append(
            f"- `{task_id}`: top-2 solved in `{success_counts.get(task_id, 0)}/{successful}` runs; unattempted in `{unattempted_counts.get(task_id, 0)}/{successful}` runs."
        )

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an NVARC Qwen single-task inference sweep report")
    parser.add_argument("report_path", type=Path, help="Path to the JSON report artifact")
    args = parser.parse_args()

    report_path = args.report_path
    if not report_path.is_absolute():
        report_path = Path.cwd() / report_path

    meta, rows = load_rows(report_path)
    if not rows:
        raise SystemExit(f"No successful combinations found in {report_path}")

    stem = report_path.with_suffix("")
    plot_dir = stem.parent / f"{stem.name}_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    _plot_combo_ranking(rows, plot_dir / "combo_ranking_top1_top2.png")
    _plot_heatmap(
        rows,
        value_key="top2",
        title="Top-2 Score by Family / DFS Floor / Guess Count",
        out_path=plot_dir / "profile_top2_heatmap.png",
        formatter=".3f",
        vmax=max(max(float(row["top2"]) for row in rows), 0.35),
        cbar_label="Top-2 score",
    )
    _plot_heatmap(
        rows,
        value_key="attempted",
        title="Attempted Tasks by Family / DFS Floor / Guess Count",
        out_path=plot_dir / "profile_attempted_tasks_heatmap.png",
        formatter=".0f",
        vmax=max(max(float(row["attempted"]) for row in rows), 11.0),
        cbar_label="Attempted tasks",
    )
    _plot_task_summary(rows, plot_dir / "task_top2_success_unattempted.png")
    summary_rows = _plot_family_means(rows, plot_dir / "family_means_top1_top2.png")

    _write_combo_metrics(rows, plot_dir / "combo_metrics.csv")
    _write_family_means(summary_rows, plot_dir / "family_means.csv")

    summary_path = stem.parent / f"{stem.name}_analysis.md"
    _write_summary(report_path, meta, rows, summary_rows, summary_path)

    print(f"Wrote summary: {summary_path}")
    print(f"Wrote plots to: {plot_dir}")


if __name__ == "__main__":
    main()
