#!/usr/bin/env python3
"""Plot all completed W1280 step-1.6M TTT group/horizon screens.

The historical hard20/hard50 and holdout30 screens are frozen below.  The
small-group holdout30 frontier is refreshed from its live ledger when mounted,
with a committed fallback so the documented figures remain reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
OUT_ALL = FIGURES / "w1280_ttt_group_horizon_all.png"
OUT_SMALL = FIGURES / "w1280_ttt_small_group_frontier.png"
OUT_EXAMPLES = FIGURES / "w1280_holdout30_top2_ttt_examples.png"
OUT_G15_CONTROLS = FIGURES / "w1280_g15_3500_repeats_checkpoints.png"
OUT_SCHEDULE = FIGURES / "w1280_g1_g3_schedule_frontier.png"
FRONTIER_LEDGER = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "drm_w1280_step1600k_nested_group_ttt_frontier_20260821/frontier_ledger.json"
)

# Official task-macro scores. Holdout30 is points/30; hard20 /20; hard50 /50.
HOLDOUT30 = {
    "two 15s, no extras": [(1750, 3.500), (3500, 4.167), (5500, 2.833)],
    "joint 30, no extras": [(3000, 3.333), (3500, 3.833), (4000, 2.833)],
    "40 = 30 + 10 extras": [(2500, 2.667), (3000, 2.833), (3500, 2.333), (4667, 2.000)],
}
HARD20 = {
    "two 10s, no extras": [(1750, 13.0), (3500, 12.0)],
    "joint 20, no extras": [(3000, 12.0), (3500, 13.0), (4000, 13.0)],
}
HARD50 = {
    "two 25s, no extras": [(1750, 26.0), (2500, 28.0), (3500, 28.0)],
    "joint 50, no extras": [(2000, 21.0), (2500, 23.0), (3000, 25.0), (3500, 23.0)],
}

# Used only when the mounted live ledger is unavailable.
FALLBACK_FRONTIER = [
    (5, 1167, 7002, 3.833, 3.833, 6, 6),
    (5, 1500, 9000, 3.333, 4.167, 6, 8),
    (5, 1750, 10500, 3.167, 3.167, 6, 6),
    (5, 2333, 13998, 3.667, 5.000, 7, 9),
    (5, 2750, 16500, 3.167, 3.667, 6, 7),
]
BASELINE = (15, 3500, 7000, 4.167, 4.167, 8, 8)
LOGICAL_BATCH_SIZE = 12

# Same two-g15, 3,500-step geometry.  The first three observations predate the
# strict deterministic CUDA contract; the fourth is the valid g5 comparator.
G15_3500_REPEATS = [
    ("historical\nwinner", 4.167, "stochastic"),
    ("rebuilt-data\nrepeat", 2.667, "stochastic"),
    ("frozen\nreplay", 2.000, "stochastic"),
    ("deterministic\ncontrol", 3.167, "deterministic"),
]
DETERMINISTIC_G15_CHECKPOINTS = [
    ("W1280\n1.6M", 3.167, "W1280"),
    ("W1280\n1.8M", 4.333, "W1280"),
    ("W1280 elastic+edit\n1.9M", 3.500, "W1280"),
    ("LongT5+DRM\n1.65M", 3.333, "LongT5"),
]

# AIRV-32 schedule/horizon results completed on 2026-08-22.  The interrupted
# g1x1000 cosine arm is intentionally omitted because it was scored on only the
# first 15 parents.
SCHEDULE_FRONTIER = {
    "g1 constant, no warmup": [
        (467, 4.000, 6), (600, 5.000, 7), (800, 16 / 3, 8), (1000, 23 / 6, 6)
    ],
    "g1 cosine, no warmup": [
        (467, 4.500, 6), (600, 13 / 3, 6), (800, 5.000, 7)
    ],
    "g1 cosine, 1/7 warmup": [(600, 23 / 6, 6)],
    "g3 constant, no warmup": [(1400, 4.500, 8)],
    "g3 cosine, no warmup": [(1400, 14 / 3, 8)],
}

SPLIT = "#2ca02c"
JOINT = "#1f77b4"
EXTRAS = "#d62728"
OTHER = "#7f7f7f"
TOP1 = "#8c8c8c"
TOP2 = "#7b3294"
GROUP_COLORS = {1: "#e66101", 3: "#018571", 5: "#7b3294", 15: "#2ca02c", 30: "#1f77b4"}


def _task_macro(report: dict, field: str) -> float:
    """Return official ARC task-macro points from per-query booleans."""
    points = 0.0
    for task in report["task_results"].values():
        hits = task[field]
        points += sum(bool(hit) for hit in hits) / len(hits)
    return points


def _load_frontier() -> tuple[list[tuple], str]:
    if not FRONTIER_LEDGER.exists():
        return FALLBACK_FRONTIER, "committed fallback"

    ledger = json.loads(FRONTIER_LEDGER.read_text())
    rows = []
    for result in ledger.get("results", []):
        report_path = Path(result["path"]) / "score_report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        rows.append(
            (
                int(result["group_size"]),
                int(result["steps_per_cohort"]),
                int(result["total_updates"]),
                _task_macro(report, "attempt_1_query_hits"),
                _task_macro(report, "top_2_query_hits"),
                int(report["attempt_1_query_hits"]),
                int(report["top_2_query_hits"]),
            )
        )
    return sorted(rows, key=lambda row: (row[0], row[1])), str(FRONTIER_LEDGER)


def _line(ax, series, color, marker="o", linestyle="-"):
    xs = [p[0] for p in series]
    ys = [p[1] for p in series]
    ax.plot(xs, ys, color=color, marker=marker, linestyle=linestyle, linewidth=2.0, markersize=7)
    for x, y in series:
        label = f"{y:.3f}".rstrip("0").rstrip(".")
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)


def _style(ax, title, ylabel, ylim):
    ax.set_title(title, fontsize=12, weight="semibold")
    ax.set_xlabel("TTT steps / cohort")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_small_official(ax, rows):
    groups = sorted({row[0] for row in rows})
    for group in groups:
        group_rows = [row for row in rows if row[0] == group]
        color = GROUP_COLORS.get(group, "#333333")
        ax.plot(
            [row[1] for row in group_rows],
            [row[4] for row in group_rows],
            color=color,
            marker="o",
            linewidth=2.4,
            label=f"g{group} top-2",
        )
        ax.plot(
            [row[1] for row in group_rows],
            [row[3] for row in group_rows],
            color=color,
            marker="o",
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=f"g{group} top-1",
        )
        for _, steps, _, top1, top2, _, _ in group_rows:
            ax.annotate(f"{top2:.3f}", (steps, top2), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=color)
            if abs(top1 - top2) > 0.01:
                ax.annotate(f"{top1:.3f}", (steps, top1), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7, color=color)
    ax.axhline(BASELINE[4], color=SPLIT, linestyle=":", linewidth=2, label="g15×3500 top-1/top-2")
    ax.annotate("g15×3500 = 4.167", (max(row[1] for row in rows), BASELINE[4]), xytext=(-3, 5), textcoords="offset points", ha="right", fontsize=8, color=SPLIT)
    _style(ax, "ARC-2 holdout30: small clean groups", "Official task-macro points / 30", (2.7, 5.35))
    ax.legend(fontsize=7.3, loc="lower right", ncol=2)


def _plot_combined(rows):
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0), constrained_layout=True)

    ax = axes[0, 0]
    _line(ax, HOLDOUT30["two 15s, no extras"], SPLIT)
    _line(ax, HOLDOUT30["joint 30, no extras"], JOINT)
    _line(ax, HOLDOUT30["40 = 30 + 10 extras"], EXTRAS)
    g5_top2 = [(row[1], row[4]) for row in rows if row[0] == 5]
    _line(ax, g5_top2, TOP2, marker="^", linestyle="--")
    ax.scatter([1750], [2.833], color=OTHER, marker="D", s=36, zorder=3)
    ax.annotate("2.833\n(g20→15+15)", (1750, 2.833), textcoords="offset points", xytext=(18, -16), fontsize=7, color=OTHER)
    ax.scatter([3500], [1.833], color="#8c564b", marker="s", s=40, zorder=3)
    ax.annotate("1.833\n(+90 extras)", (3500, 1.833), textcoords="offset points", xytext=(16, -14), fontsize=7, color="#8c564b")
    ax.scatter([3500], [3.167], facecolors="white", edgecolors="#111111", marker="*", s=120, linewidth=1.3, zorder=5)
    ax.annotate("det g15 3.167", (3500, 3.167), textcoords="offset points", xytext=(12, -12), fontsize=7.5, color="#111111")
    ax.plot([1900, 3350], [4.58, 4.58], color=SPLIT, linestyle=":", linewidth=1.3, alpha=0.8)
    ax.text(2625, 4.64, "no clean g15 horizons tested", ha="center", va="bottom", fontsize=7.5, color=SPLIT)
    _style(ax, "ARC-2 holdout30: all completed top-2", "Official top-2 points / 30", (1.4, 5.35))
    ax.plot([], [], color=SPLIT, marker="o", label="two g15, historical CUDA")
    ax.plot([], [], color=JOINT, marker="o", label="joint 30, no extras")
    ax.plot([], [], color=EXTRAS, marker="o", label="40 = 30 + 10 extras")
    ax.plot([], [], color=TOP2, marker="^", linestyle="--", label="six g5 cohorts, top-2")
    ax.plot([], [], color=OTHER, marker="D", linestyle="None", label="intended g20, ran 15+15")
    ax.plot([], [], color="#8c564b", marker="s", linestyle="None", label="120 = 30 + 90 extras")
    ax.plot([], [], color="#111111", marker="*", markerfacecolor="white", linestyle="None", label="g15×3500 deterministic control")
    ax.legend(fontsize=7.5, loc="upper right")

    _plot_small_official(axes[0, 1], rows)

    ax = axes[1, 0]
    _line(ax, HARD20["two 10s, no extras"], SPLIT)
    _line(ax, HARD20["joint 20, no extras"], JOINT)
    ax.scatter([3500], [11.0], color=EXTRAS, marker="o", s=50, zorder=3)
    ax.annotate("11", (3500, 11.0), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    _style(ax, "ARC-1.5 hard20", "Official points / 20", (9.5, 14.8))
    ax.plot([], [], color=SPLIT, marker="o", label="two 10s, no extras")
    ax.plot([], [], color=JOINT, marker="o", label="joint 20, no extras")
    ax.plot([], [], color=EXTRAS, marker="o", linestyle="None", label="30 = 20 + 10 extras")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1, 1]
    _line(ax, HARD50["two 25s, no extras"], SPLIT)
    _line(ax, HARD50["joint 50, no extras"], JOINT)
    ax.scatter([3500], [20.0], color=EXTRAS, marker="o", s=50, zorder=3)
    ax.annotate("20", (3500, 20.0), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    _style(ax, "ARC-1.5 hard50 · seed 20260818", "Official points / 50", (18.5, 30.5))
    ax.plot([], [], color=SPLIT, marker="o", label="two 25s, no extras")
    ax.plot([], [], color=JOINT, marker="o", label="joint 50, no extras")
    ax.plot([], [], color=EXTRAS, marker="o", linestyle="None", label="60 = 50 + 10 extras")
    ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("W1280 step-1.6M TTT group size and horizon · official task-macro · AIRV-8 · batch 12", fontsize=14, weight="semibold")
    fig.savefig(OUT_ALL, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _holdout_compute_rows(rows):
    """Return labeled holdout30 points as (family, label, score, examples)."""
    points = []
    for steps, score in HOLDOUT30["two 15s, no extras"]:
        points.append(("g15×2", f"g15×2\n{steps}", score, 2 * steps * LOGICAL_BATCH_SIZE))
    for steps, score in HOLDOUT30["joint 30, no extras"]:
        points.append(("g30", f"g30\n{steps}", score, steps * LOGICAL_BATCH_SIZE))
    for steps, score in HOLDOUT30["40 = 30 + 10 extras"]:
        points.append(("g40+", f"g40+\n{steps}", score, steps * LOGICAL_BATCH_SIZE))
    points.append(("g15×2 alt", "g15×2 alt\n1750", 2.833, 2 * 1750 * LOGICAL_BATCH_SIZE))
    points.append(("g120+", "g120+\n3500", 1.833, 3500 * LOGICAL_BATCH_SIZE))
    for group, steps, total_updates, _, top2, _, _ in rows:
        points.append((f"g{group}", f"g{group}×{total_updates // steps}\n{steps}", top2, total_updates * LOGICAL_BATCH_SIZE))
    return points


def _plot_example_compute(rows):
    points = _holdout_compute_rows(rows)
    family_style = {
        "g5": (TOP2, "^"),
        "g15×2": (SPLIT, "o"),
        "g15×2 alt": (OTHER, "D"),
        "g30": (JOINT, "o"),
        "g40+": (EXTRAS, "o"),
        "g120+": ("#8c564b", "s"),
    }
    fig, ax = plt.subplots(figsize=(10.8, 7.0), constrained_layout=True)
    for family in dict.fromkeys(point[0] for point in points):
        family_points = [point for point in points if point[0] == family]
        color, marker = family_style.get(family, ("#333333", "o"))
        ax.scatter(
            [point[3] / 1000 for point in family_points],
            [point[2] for point in family_points],
            color=color,
            marker=marker,
            s=70,
            alpha=0.9,
            label=family,
            zorder=3,
        )
        if len(family_points) > 1:
            ordered = sorted(family_points, key=lambda point: point[3])
            ax.plot(
                [point[3] / 1000 for point in ordered],
                [point[2] for point in ordered],
                color=color,
                linewidth=1.4,
                alpha=0.55,
                zorder=2,
            )
        for index, (_, label, score, examples) in enumerate(family_points):
            dx = 7 if index % 2 == 0 else -7
            ha = "left" if dx > 0 else "right"
            ax.annotate(label, (examples / 1000, score), xytext=(dx, 5), textcoords="offset points", ha=ha, fontsize=7.5, color=color)

    deterministic_g15_examples = 2 * 3500 * LOGICAL_BATCH_SIZE / 1000
    ax.scatter([deterministic_g15_examples], [3.167], facecolors="white", edgecolors="#111111", marker="*", s=150, linewidth=1.4, zorder=5, label="g15×2 deterministic")
    ax.annotate("g15×2 deterministic\n3500", (deterministic_g15_examples, 3.167), xytext=(-8, -29), textcoords="offset points", ha="right", fontsize=8, color="#111111")

    ax.set_title("W1280 step-1.6M holdout30: cumulative TTT exposure versus top-2 score", fontsize=14, weight="semibold")
    ax.set_xlabel("TTT examples processed across all cohorts (thousands)")
    ax.set_ylabel("Official top-2 task-macro points / 30")
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="TTT geometry", fontsize=8, title_fontsize=8.5, loc="upper left", ncol=2)
    ax.text(
        0.99,
        0.02,
        "examples = steps/cohort × cohort count × logical batch 12",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(OUT_EXAMPLES, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_g15_controls():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)

    ax = axes[0]
    xs = list(range(len(G15_3500_REPEATS)))
    for index, (label, score, contract) in enumerate(G15_3500_REPEATS):
        deterministic = contract == "deterministic"
        ax.scatter(
            [index],
            [score],
            s=105 if deterministic else 75,
            marker="*" if deterministic else "o",
            facecolors=TOP2 if deterministic else "white",
            edgecolors=TOP2 if deterministic else OTHER,
            linewidth=1.6,
            zorder=3,
        )
        ax.annotate(f"{score:.3f}", (index, score), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=TOP2 if deterministic else OTHER)
    ax.plot(xs[:3], [row[1] for row in G15_3500_REPEATS[:3]], color=OTHER, linestyle=":", linewidth=1.2, alpha=0.65)
    ax.set_xticks(xs, [row[0] for row in G15_3500_REPEATS])
    ax.set_title("Step-1.6M g15×3500 repeat history", weight="semibold")
    ax.set_ylabel("Official top-2 task-macro points / 30")
    ax.set_ylim(1.65, 4.65)
    ax.text(0.03, 0.04, "First three: default CUDA\nStar: strict deterministic Flash SDPA", transform=ax.transAxes, fontsize=8, color="#555555")
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    xs = list(range(len(DETERMINISTIC_G15_CHECKPOINTS)))
    w1280 = [(index, row) for index, row in enumerate(DETERMINISTIC_G15_CHECKPOINTS) if row[2] == "W1280"]
    ax.plot([item[0] for item in w1280], [item[1][1] for item in w1280], color=TOP2, marker="o", linewidth=2.2, label="W1280")
    for index, (label, score, family) in enumerate(DETERMINISTIC_G15_CHECKPOINTS):
        color = TOP2 if family == "W1280" else "#e66101"
        marker = "o" if family == "W1280" else "D"
        if family != "W1280":
            ax.scatter([index], [score], color=color, marker=marker, s=65, label="LongT5+DRM", zorder=3)
        ax.annotate(f"{score:.3f}", (index, score), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=color)
    ax.set_xticks(xs, [row[0] for row in DETERMINISTIC_G15_CHECKPOINTS])
    ax.set_title("Matched deterministic g15×3500 checkpoints", weight="semibold")
    ax.set_ylabel("Official top-2 task-macro points / 30")
    ax.set_ylim(2.8, 4.65)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("W1280 holdout30 g15 controls · two cohorts · batch 12 · AIRV-8", fontsize=14, weight="semibold")
    fig.savefig(OUT_G15_CONTROLS, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_small_frontier(rows):
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.3), constrained_layout=True)
    _plot_small_official(axes[0], rows)

    ax = axes[1]
    for group in sorted({row[0] for row in rows}):
        group_rows = [row for row in rows if row[0] == group]
        color = GROUP_COLORS.get(group, "#333333")
        ax.plot([row[2] for row in group_rows], [row[4] for row in group_rows], color=color, marker="o", linewidth=2.4, label=f"g{group} top-2")
        ax.plot([row[2] for row in group_rows], [row[3] for row in group_rows], color=color, marker="o", linestyle="--", linewidth=1.5, alpha=0.7, label=f"g{group} top-1")
    ax.scatter([BASELINE[2]], [BASELINE[4]], color=SPLIT, marker="D", s=65, zorder=4, label="g15×3500 control")
    ax.annotate("g15×3500\n7,000 updates", (BASELINE[2], BASELINE[4]), xytext=(7, 8), textcoords="offset points", fontsize=8, color=SPLIT)
    ax.set_title("Compute view", fontsize=12, weight="semibold")
    ax.set_xlabel("Total optimizer updates across cohorts")
    ax.set_ylabel("Official task-macro points / 30")
    ax.set_ylim(2.7, 5.35)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.3, loc="lower right", ncol=2)

    ax = axes[2]
    for group in sorted({row[0] for row in rows}):
        group_rows = [row for row in rows if row[0] == group]
        color = GROUP_COLORS.get(group, "#333333")
        ax.plot([row[2] for row in group_rows], [row[6] for row in group_rows], color=color, marker="o", linewidth=2.4, label=f"g{group} top-2")
        ax.plot([row[2] for row in group_rows], [row[5] for row in group_rows], color=color, marker="o", linestyle="--", linewidth=1.5, alpha=0.7, label=f"g{group} top-1")
        for row in group_rows:
            ax.annotate(str(row[6]), (row[2], row[6]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.scatter([BASELINE[2]], [BASELINE[6]], color=SPLIT, marker="D", s=65, zorder=4, label="g15×3500 control")
    ax.set_title("Exact-query view", fontsize=12, weight="semibold")
    ax.set_xlabel("Total optimizer updates across cohorts")
    ax.set_ylabel("Exact test-query hits / 50")
    ax.set_ylim(4.5, 10.0)
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.3, loc="lower right", ncol=2)

    fig.suptitle("W1280 step-1.6M frozen small-group TTT frontier · holdout30 · AIRV-8", fontsize=14, weight="semibold")
    fig.savefig(OUT_SMALL, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_schedule_frontier():
    styles = {
        "g1 constant, no warmup": ("#d95f02", "o", "-"),
        "g1 cosine, no warmup": ("#1b9e77", "o", "-"),
        "g1 cosine, 1/7 warmup": ("#7570b3", "s", "None"),
        "g3 constant, no warmup": ("#e7298a", "D", "None"),
        "g3 cosine, no warmup": ("#66a61e", "D", "None"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)
    for label, values in SCHEDULE_FRONTIER.items():
        color, marker, linestyle = styles[label]
        xs = [value[0] for value in values]
        axes[0].plot(xs, [value[1] for value in values], color=color, marker=marker,
                     linestyle=linestyle, linewidth=2.2, markersize=7, label=label)
        axes[1].plot(xs, [value[2] for value in values], color=color, marker=marker,
                     linestyle=linestyle, linewidth=2.2, markersize=7, label=label)
        for steps, official, query_hits in values:
            axes[0].annotate(f"{official:.3f}", (steps, official), xytext=(0, 7),
                             textcoords="offset points", ha="center", fontsize=7.5, color=color)
            axes[1].annotate(str(query_hits), (steps, query_hits), xytext=(0, 7),
                             textcoords="offset points", ha="center", fontsize=8, color=color)
    axes[0].set_ylabel("Official task-macro points / 30")
    axes[1].set_ylabel("Solved test outputs / 50")
    for ax in axes:
        ax.set_xlabel("TTT optimizer steps / cohort")
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Official ARC score", weight="semibold")
    axes[1].set_title("Output-level exact hits", weight="semibold")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(
        "W1280 step-1.6M g1/g3 schedule frontier · holdout30 · AIRV-32 · batch 12",
        fontsize=14,
        weight="semibold",
    )
    fig.savefig(OUT_SCHEDULE, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.facecolor": "white", "axes.facecolor": "white"})
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows, source = _load_frontier()
    if not rows:
        raise RuntimeError(f"No completed small-group results found in {source}")
    _plot_combined(rows)
    _plot_small_frontier(rows)
    _plot_example_compute(rows)
    _plot_g15_controls()
    _plot_schedule_frontier()
    print(f"Loaded {len(rows)} completed small-group arms from {source}")
    print(f"Wrote {OUT_ALL}")
    print(f"Wrote {OUT_SMALL}")
    print(f"Wrote {OUT_EXAMPLES}")
    print(f"Wrote {OUT_G15_CONTROLS}")
    print(f"Wrote {OUT_SCHEDULE}")


if __name__ == "__main__":
    main()
