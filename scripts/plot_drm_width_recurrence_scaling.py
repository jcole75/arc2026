#!/usr/bin/env python3
"""Render the validated DRM 20k-pretrain/20k-TTT width/recurrence results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "images"

PASS_KS = (1, 2, 5, 10, 100, 1000)

# Percent scores from the validated AIRV-1000 metrics artifacts. Every arm uses
# the same seed-42 model/data and 20k pretraining + 20k full-weight TTT protocol.
ROWS = [
    {"width": 512, "cycles": 2, "combined": (0.77, 0.77, 2.31, 2.31, 3.08, 3.08), "arc15": (1, 1, 3, 3, 4, 4), "arc2": (0, 0, 0, 0, 0, 0), "hours": 1.60},
    {"width": 512, "cycles": 4, "combined": (2.56, 2.56, 4.10, 5.64, 6.67, 6.92), "arc15": (3, 3, 5, 7, 8, 8), "arc2": (1.11, 1.11, 1.11, 1.11, 2.22, 3.33), "hours": 2.60},
    {"width": 512, "cycles": 6, "combined": (1.79, 3.33, 4.10, 4.10, 7.18, 7.95), "arc15": (2, 4, 5, 5, 9, 10), "arc2": (1.11, 1.11, 1.11, 1.11, 1.11, 1.11), "hours": 3.59},
    {"width": 768, "cycles": 2, "combined": (3.08, 3.08, 4.10, 4.10, 5.64, 7.18), "arc15": (4, 4, 5, 5, 7, 9), "arc2": (0, 0, 1.11, 1.11, 1.11, 1.11), "hours": 2.63},
    {"width": 768, "cycles": 4, "combined": (7.69, 10.77, 12.56, 13.33, 16.41, 18.72), "arc15": (10, 14, 16, 17, 21, 24), "arc2": (0, 0, 1.11, 1.11, 1.11, 1.11), "hours": 4.30},
    {"width": 768, "cycles": 6, "combined": (6.92, 8.72, 10.26, 11.79, 16.41, 16.41), "arc15": (9, 11, 13, 15, 21, 21), "arc2": (0, 1.11, 1.11, 1.11, 1.11, 1.11), "hours": 6.05},
    {"width": 1024, "cycles": 2, "combined": (8.46, 11.03, 11.03, 11.79, 15.64, 17.95), "arc15": (11, 14, 14, 15, 20, 23), "arc2": (0, 1.11, 1.11, 1.11, 1.11, 1.11), "hours": 4.00},
    {"width": 1024, "cycles": 4, "combined": (9.23, 14.10, 14.87, 17.18, 19.49, 20.26), "arc15": (12, 18, 19, 21, 24, 25), "arc2": (0, 1.11, 1.11, 4.44, 4.44, 4.44), "hours": 6.57},
    {"width": 1280, "cycles": 4, "combined": (15.38, 16.92, 19.49, 21.79, 23.21, 23.21), "arc15": (19, 21, 24, 27, 28, 28), "arc2": (3.33, 3.33, 4.44, 4.44, 7.22, 7.22), "hours": 9.53},
    {"width": 1536, "cycles": 2, "combined": (9.23, 11.54, 12.56, 12.56, 14.10, 14.87), "arc15": (12, 15, 16, 16, 18, 19), "arc2": (0, 0, 1.11, 1.11, 1.11, 1.11), "hours": 7.59},
    {"width": 1536, "cycles": 4, "combined": (15.38, 16.92, 17.18, 18.72, 21.03, 21.79), "arc15": (19, 21, 21, 23, 26, 27), "arc2": (3.33, 3.33, 4.44, 4.44, 4.44, 4.44), "hours": 12.45},
]

COLORS = {2: "#4C78A8", 4: "#E45756", 6: "#54A24B"}
MARKERS = {2: "o", 4: "s", 6: "^"}


def _style_axis(ax: plt.Axes, ylabel: str, ymax: float) -> None:
    ax.set_xlabel("Hidden width")
    ax.set_ylabel(ylabel)
    ax.set_xticks([512, 768, 1024, 1280, 1536])
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color="#D9DEE7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_suite(suite: str, title: str, ymax: float, output_name: str) -> None:
    metric_indices = (0, 1, 5)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=True)
    for ax, metric_index in zip(axes, metric_indices):
        for cycles in (2, 4, 6):
            rows = sorted((r for r in ROWS if r["cycles"] == cycles), key=lambda r: r["width"])
            ax.plot(
                [r["width"] for r in rows],
                [r[suite][metric_index] for r in rows],
                color=COLORS[cycles],
                marker=MARKERS[cycles],
                linewidth=2.2,
                markersize=6.5,
                label=f"{cycles} recurrences",
            )
        _style_axis(ax, f"pass@{PASS_KS[metric_index]} (%)", ymax)
        ax.set_title(f"pass@{PASS_KS[metric_index]}", fontweight="bold")

        # Directly mark the 1,280-to-1,536 four-cycle comparison that motivated
        # this refresh, without cluttering every point in the sweep.
        for width in (1280, 1536):
            row = next(r for r in ROWS if r["width"] == width and r["cycles"] == 4)
            value = row[suite][metric_index]
            ax.annotate(
                f"{value:g}%",
                (width, value),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=COLORS[4],
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.12)
    fig.text(
        0.5,
        -0.02,
        "Matched protocol: 20k pretraining, 20k full-weight TTT, AIRV-1000; ARC2 is a low-count holdout.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    fig.savefig(OUTPUT_DIR / output_name, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_efficiency() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), constrained_layout=True)
    for ax, metric_index in zip(axes, (0, 5)):
        for cycles in (2, 4, 6):
            rows = sorted((r for r in ROWS if r["cycles"] == cycles), key=lambda r: r["hours"])
            ax.plot(
                [r["hours"] for r in rows],
                [r["combined"][metric_index] for r in rows],
                color=COLORS[cycles],
                marker=MARKERS[cycles],
                linewidth=1.8,
                markersize=6.5,
                label=f"{cycles} recurrences",
            )
            for row in rows:
                ax.annotate(
                    str(row["width"]),
                    (row["hours"], row["combined"][metric_index]),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=7.7,
                    color="#374151",
                )
        ax.set_xlabel("End-to-end runtime (hours)")
        ax.set_ylabel(f"Combined pass@{PASS_KS[metric_index]} (%)")
        ax.set_title(f"pass@{PASS_KS[metric_index]} vs. runtime", fontweight="bold")
        ax.grid(color="#D9DEE7", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("DRM scaling efficiency: width labels shown at each point", fontsize=15, fontweight="bold", y=1.12)
    fig.savefig(
        OUTPUT_DIR / "drm_width_recurrence_efficiency_20260722.png",
        dpi=190,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_suite(
        "arc2",
        "DRM width/recurrence scaling — ARC-AGI-2 holdout30",
        8.2,
        "drm_width_recurrence_arc2_20260722.png",
    )
    plot_suite(
        "arc15",
        "DRM width/recurrence scaling — ARC 1.5 hard100",
        31,
        "drm_width_recurrence_arc15_20260722.png",
    )
    plot_efficiency()


if __name__ == "__main__":
    main()
