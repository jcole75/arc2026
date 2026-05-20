#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


DEFAULT_DATASETS = {
    "training": Path("data/arc-agi-2_training_challenges.json"),
    "evaluation": Path("data/arc-agi-2_evaluation_challenges.json"),
}


def _load_pair_counts(path: Path) -> tuple[list[int], list[int]]:
    tasks = json.loads(path.read_text())
    if not isinstance(tasks, dict):
        raise ValueError(f"Expected task dictionary in {path}")

    train_counts: list[int] = []
    test_counts: list[int] = []
    for task_id, task in tasks.items():
        if not isinstance(task, dict):
            raise ValueError(f"Expected object for task {task_id!r} in {path}")
        train = task.get("train", [])
        test = task.get("test", [])
        if not isinstance(train, list) or not isinstance(test, list):
            raise ValueError(f"Expected train/test lists for task {task_id!r} in {path}")
        train_counts.append(len(train))
        test_counts.append(len(test))
    return train_counts, test_counts


def _write_histogram_csv(
    counters: dict[tuple[str, str], Counter[int]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "pair_type", "pair_count", "task_count"],
        )
        writer.writeheader()
        for split in ("training", "evaluation"):
            for pair_type in ("train", "test"):
                counter = counters[(split, pair_type)]
                for pair_count in sorted(counter):
                    writer.writerow(
                        {
                            "split": split,
                            "pair_type": pair_type,
                            "pair_count": pair_count,
                            "task_count": counter[pair_count],
                        }
                    )


def _plot_histograms(
    counters: dict[tuple[str, str], Counter[int]],
    totals: dict[str, int],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    out_path.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        ("training", "train"): "#4C78A8",
        ("training", "test"): "#F58518",
        ("evaluation", "train"): "#54A24B",
        ("evaluation", "test"): "#B279A2",
    }
    column_max = {
        pair_type: max(
            max(counter.keys(), default=0)
            for (split, kind), counter in counters.items()
            if kind == pair_type
        )
        for pair_type in ("train", "test")
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=180)
    fig.suptitle("ARC-AGI-2 Train/Test Pairs per Task", fontsize=15, fontweight="bold")

    for row, split in enumerate(("training", "evaluation")):
        for col, pair_type in enumerate(("train", "test")):
            ax = axes[row][col]
            counter = counters[(split, pair_type)]
            xs = list(range(1, column_max[pair_type] + 1))
            ys = [counter.get(x, 0) for x in xs]
            bars = ax.bar(xs, ys, color=colors[(split, pair_type)], edgecolor="#222222", linewidth=0.7)

            ax.set_title(f"{split.title()} split: {pair_type} pairs (n={totals[split]})")
            ax.set_xlabel(f"Number of {pair_type} pairs in task")
            ax.set_ylabel("Number of tasks")
            ax.set_xticks(xs)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)

            y_top = max(ys) if ys else 0
            ax.set_ylim(0, max(1, y_top * 1.16))
            for bar, y in zip(bars, ys, strict=False):
                if y == 0:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y + max(1, y_top * 0.015),
                    str(y),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_pair_count_histogram(
    datasets: dict[str, Path],
    out_dir: Path,
) -> tuple[Path, Path]:
    counters: dict[tuple[str, str], Counter[int]] = {}
    totals: dict[str, int] = {}
    for split, path in datasets.items():
        train_counts, test_counts = _load_pair_counts(path)
        counters[(split, "train")] = Counter(train_counts)
        counters[(split, "test")] = Counter(test_counts)
        totals[split] = len(train_counts)

    png_path = out_dir / "arc_agi2_pair_counts_histogram.png"
    csv_path = out_dir / "arc_agi2_pair_counts_histogram.csv"
    _plot_histograms(counters, totals, png_path)
    _write_histogram_csv(counters, csv_path)
    return png_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot ARC-AGI-2 train/test pair-count histograms for training and evaluation splits."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/arc_agi2_pair_counts"),
        help="Directory for the PNG histogram and CSV counts.",
    )
    parser.add_argument(
        "--training",
        type=Path,
        default=DEFAULT_DATASETS["training"],
        help="Path to arc-agi-2 training challenges JSON.",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=DEFAULT_DATASETS["evaluation"],
        help="Path to arc-agi-2 evaluation challenges JSON.",
    )
    args = parser.parse_args()

    png_path, csv_path = build_pair_count_histogram(
        {"training": args.training, "evaluation": args.evaluation},
        args.out_dir,
    )
    print(f"Wrote {png_path}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
