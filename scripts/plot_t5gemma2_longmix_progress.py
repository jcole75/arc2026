#!/usr/bin/env python3
"""Refresh the T5Gemma2 long-mix checkpoint progress charts."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMAGES = DOCS / "images"
OLD_CSV = DOCS / "t5gemma2_longmix_arc2_holdout30_checkpoint_evals_20260708.csv"
OUT_CSV = DOCS / "t5gemma2_longmix_arc2_holdout30_checkpoint_evals_20260716.csv"
WATCH_STATE = ROOT / "work/lambda/t5gemma2_longmix_arc2_watch_state.json"
REPORTS = ROOT / "test_reports"
CHANGES_DB = DOCS / "training_changes.sqlite"
SCORES_PNG = IMAGES / "t5gemma2_longmix_arc2_holdout30_scores_20260716.png"
PIXEL_PNG = IMAGES / "t5gemma2_longmix_arc2_holdout30_loss_pixel_20260716.png"
REPORT_RE = re.compile(r"step(\d+)_")


def documented_rows() -> list[dict[str, str]]:
    text = (DOCS / "RESULTS_2026_WRITEUP.md").read_text(encoding="utf-8")
    start = text.index("| Pretrain step | Eval path |")
    end = text.index("\n#### ", start)
    rows: list[dict[str, str]] = []
    for line in text[start:end].splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) < 7 or not re.fullmatch(r"[0-9,]+", cells[0]):
            continue
        rows.append(
            {
                "step": cells[0].replace(",", ""),
                "eval_path": cells[1],
                "top1": cells[2],
                "top2": cells[3],
                "topmax": cells[4],
                "pixel1": cells[5],
                "pixel2": cells[6],
                "source": "documented table",
            }
        )
    return rows


def late_live_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(REPORTS.glob("t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step*.json")):
        match = REPORT_RE.search(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step <= 1487500:
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        successful = [
            item for item in report.get("combinations", [])
            if item.get("status") == "success" and isinstance(item.get("score"), dict)
        ]
        if not successful:
            continue
        best = max(
            successful,
            key=lambda item: (
                float(item["score"].get("top2_score") or 0),
                float(item["score"].get("top1_score") or 0),
                float(item["score"].get("pixel_acc_top2") or 0),
            ),
        )
        score = best["score"]
        rows.append(
            {
                "step": str(step),
                "eval_path": "support-pack + safe crop, TTT256/AIRV50",
                "top1": str(score["top1_score"]),
                "top2": str(score["top2_score"]),
                "topmax": str(score["top_max_score"]),
                "pixel1": str(score["pixel_acc_top1"]),
                "pixel2": str(score["pixel_acc_top2"]),
                "source": "live watcher",
            }
        )
    return sorted(rows, key=lambda row: int(row["step"]))


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with OLD_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "step": row["step"],
                    "eval_path": row["eval_path"],
                    "top1": row["top1"],
                    "top2": row["top2"],
                    "topmax": row["topmax"],
                    "pixel1": row["pixel1"],
                    "pixel2": row["pixel2"],
                    "source": "20260708 CSV",
                    "train_loss_final": row.get("train_loss_final", ""),
                }
            )
    max_old_step = max(int(row["step"]) for row in rows)
    for row in documented_rows():
        if int(row["step"]) > max_old_step:
            rows.append(row)
    max_existing_step = max(int(row["step"]) for row in rows)
    rows.extend(row for row in late_live_rows() if int(row["step"]) > max_existing_step)
    return rows


def change_markers() -> list[tuple[int, str]]:
    labels_by_step: dict[int, list[str]] = {}
    with sqlite3.connect(CHANGES_DB) as conn:
        changes = conn.execute(
            "SELECT effective_step, parameter, old_value, new_value "
            "FROM training_changes WHERE model LIKE '%T5Gemma%' "
            "AND effective_step IS NOT NULL ORDER BY effective_step, "
            "CASE parameter WHEN 'swp' THEN 1 WHEN 'snake_fraction' THEN 2 "
            "WHEN 'lora_rank' THEN 1 WHEN 'lora_alpha' THEN 2 "
            "WHEN 'optimizer_state' THEN 3 ELSE 0 END, change_id"
        )
        for step, parameter, old_value, new_value in changes:
            label = None
            if parameter == "learning_rate":
                label = f"LR → {new_value}"
            elif parameter == "support_pack_policy":
                label = "Support-pack + cohort"
            elif parameter == "swp":
                label = "SWP off" if "disabled" in new_value else "SWP start-only"
            elif parameter == "snake_fraction":
                label = f"{float(new_value):.0%} snake"
            elif parameter == "lora_rank":
                label = f"LoRA R{old_value}→R{new_value}"
            elif parameter == "lora_alpha":
                label = f"α{old_value}→{new_value}"
            elif parameter == "optimizer_state":
                label = "optimizer reset"
            if label:
                labels_by_step.setdefault(int(step), []).append(label)
    markers = []
    for step, labels in sorted(labels_by_step.items()):
        separator = "\n" if step == 1625000 else " + "
        markers.append((step, separator.join(labels)))
    return markers


def add_change_markers(ax: plt.Axes) -> None:
    for index, (step, label) in enumerate(change_markers()):
        x = step / 1_000_000
        is_r64 = step == 1625000
        color = "#b91c1c" if is_r64 else "#475569"
        ax.axvline(x, color=color, linewidth=1.2 if is_r64 else 0.9, alpha=0.75, zorder=0)
        ax.text(
            x + 0.006,
            0.98 if index % 2 == 0 else 0.79,
            label,
            transform=ax.get_xaxis_transform(),
            rotation=90,
            va="top",
            ha="left",
            fontsize=7.5,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        )


def write_csv(rows: list[dict[str, str]]) -> None:
    fields = ["step", "eval_path", "top1", "top2", "topmax", "pixel1", "pixel2", "source", "train_loss_final"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def plot(rows: list[dict[str, str]]) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    x = [int(row["step"]) / 1_000_000 for row in rows]
    labels = {"top1": "Top-1", "top2": "Top-2", "topmax": "Top-max"}
    colors = {"top1": "#2563eb", "top2": "#ea580c", "topmax": "#16a34a"}

    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=160)
    for key in labels:
        y = [float(row[key]) for row in rows]
        ax.plot(x, y, marker="o", markersize=3.5, linewidth=1.5, label=labels[key], color=colors[key])
    ax.set_title("T5Gemma2 1B/1B long-mix ARC2 holdout30 exact scores")
    ax.set_xlabel("Cumulative pretraining steps (millions)")
    ax.set_ylabel("Challenge score")
    ax.set_ylim(-0.01, 0.27)
    ax.grid(True, alpha=0.25)
    add_change_markers(ax)
    ax.legend(ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(SCORES_PNG)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=160)
    ax.plot(x, [float(row["pixel1"]) for row in rows], marker="o", markersize=3, linewidth=1.3, label="Pixel @1", color="#7c3aed")
    ax.plot(x, [float(row["pixel2"]) for row in rows], marker="o", markersize=3, linewidth=1.3, label="Pixel @2", color="#0891b2")
    ax.set_title("T5Gemma2 1B/1B long-mix ARC2 pixel accuracy")
    ax.set_xlabel("Cumulative pretraining steps (millions)")
    ax.set_ylabel("Pixel accuracy")
    ax.set_ylim(0.78, 0.90)
    ax.grid(True, alpha=0.25)
    add_change_markers(ax)
    ax.legend(loc="lower right")
    train_rows = [(xx, float(row["train_loss_final"])) for xx, row in zip(x, rows) if row.get("train_loss_final")]
    if train_rows:
        loss_ax = ax.twinx()
        loss_ax.plot([xx for xx, _ in train_rows], [yy for _, yy in train_rows], color="#6b7280", linewidth=1.0, alpha=0.75, label="Final train loss")
        loss_ax.set_ylabel("Final train loss (available historical rows)", color="#6b7280")
        loss_ax.tick_params(axis="y", labelcolor="#6b7280")
    fig.tight_layout()
    fig.savefig(PIXEL_PNG)
    plt.close(fig)


def main() -> None:
    rows = build_rows()
    write_csv(rows)
    plot(rows)
    print(f"wrote {len(rows)} rows to {OUT_CSV}")
    print(f"wrote {SCORES_PNG}")
    print(f"wrote {PIXEL_PNG}")


if __name__ == "__main__":
    main()
