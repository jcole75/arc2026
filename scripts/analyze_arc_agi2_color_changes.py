#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from typing import Any


DEFAULT_PATHS = {
    "training": {
        "challenges": Path("data/arc-agi-2_training_challenges.json"),
        "solutions": Path("data/arc-agi-2_training_solutions.json"),
    },
    "evaluation": {
        "challenges": Path("data/arc-agi-2_evaluation_challenges.json"),
        "solutions": Path("data/arc-agi-2_evaluation_solutions.json"),
    },
}
SPLIT_ORDER = ["training", "evaluation"]
SCOPE_ORDER = ["pair", "input", "output"]


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _grid_colors(grid: Any, context: str) -> set[int]:
    if not isinstance(grid, list):
        raise ValueError(f"Expected grid list for {context}")
    colors: set[int] = set()
    for row_index, row in enumerate(grid):
        if not isinstance(row, list):
            raise ValueError(f"Expected row list for {context}/{row_index}")
        for value in row:
            if not isinstance(value, int):
                raise ValueError(f"Expected integer color for {context}/{row_index}")
            colors.add(value)
    return colors


def _format_colors(colors: set[int]) -> str:
    return "".join(str(color) for color in sorted(colors))


def _comparison_row(
    *,
    split: str,
    task_id: str,
    test_index: int,
    scope: str,
    train_colors: set[int],
    test_colors: set[int],
) -> dict[str, Any]:
    introduced = test_colors - train_colors
    removed = train_colors - test_colors
    return {
        "split": split,
        "task_id": task_id,
        "test_index": test_index,
        "scope": scope,
        "train_color_count": len(train_colors),
        "test_color_count": len(test_colors),
        "introduced_color_count": len(introduced),
        "removed_color_count": len(removed),
        "introduced": bool(introduced),
        "removed": bool(removed),
        "changed": bool(introduced or removed),
        "train_colors": _format_colors(train_colors),
        "test_colors": _format_colors(test_colors),
        "introduced_colors": _format_colors(introduced),
        "removed_colors": _format_colors(removed),
    }


def _random_train_comparison_row(
    *,
    split: str,
    task_id: str,
    sample_index: int,
    heldout_train_index: int,
    scope: str,
    rest_train_colors: set[int],
    heldout_train_colors: set[int],
) -> dict[str, Any]:
    introduced = heldout_train_colors - rest_train_colors
    removed = rest_train_colors - heldout_train_colors
    return {
        "split": split,
        "task_id": task_id,
        "sample_index": sample_index,
        "heldout_train_index": heldout_train_index,
        "scope": scope,
        "rest_train_color_count": len(rest_train_colors),
        "heldout_train_color_count": len(heldout_train_colors),
        "introduced_color_count": len(introduced),
        "removed_color_count": len(removed),
        "introduced": bool(introduced),
        "removed": bool(removed),
        "changed": bool(introduced or removed),
        "rest_train_colors": _format_colors(rest_train_colors),
        "heldout_train_colors": _format_colors(heldout_train_colors),
        "introduced_colors": _format_colors(introduced),
        "removed_colors": _format_colors(removed),
    }


def _train_pair_scope_colors(pair: dict[str, Any], context: str) -> dict[str, set[int]]:
    input_colors = _grid_colors(pair["input"], f"{context}/input")
    output_colors = _grid_colors(pair["output"], f"{context}/output")
    return {
        "pair": input_colors | output_colors,
        "input": input_colors,
        "output": output_colors,
    }


def _load_split_rows(
    *,
    split: str,
    challenges_path: Path,
    solutions_path: Path,
) -> list[dict[str, Any]]:
    challenges = _load_json_dict(challenges_path)
    solutions = _load_json_dict(solutions_path)
    rows: list[dict[str, Any]] = []

    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"Expected task object for {split}/{task_id}")
        train_pairs = task.get("train", [])
        test_pairs = task.get("test", [])
        if not isinstance(train_pairs, list) or not isinstance(test_pairs, list):
            raise ValueError(f"Expected train/test lists for {split}/{task_id}")

        train_input_colors: set[int] = set()
        train_output_colors: set[int] = set()
        for train_index, pair in enumerate(train_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"Expected train pair object for {split}/{task_id}/{train_index}")
            train_input_colors |= _grid_colors(pair["input"], f"{split}/{task_id}/train/{train_index}/input")
            train_output_colors |= _grid_colors(pair["output"], f"{split}/{task_id}/train/{train_index}/output")
        train_pair_colors = train_input_colors | train_output_colors

        solution_outputs = solutions.get(task_id)
        if not isinstance(solution_outputs, list):
            raise ValueError(f"Expected solution output list for {split}/{task_id}")
        if len(solution_outputs) != len(test_pairs):
            raise ValueError(
                f"Expected {len(test_pairs)} solution outputs for {split}/{task_id}, got {len(solution_outputs)}"
            )

        for test_index, pair in enumerate(test_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"Expected test pair object for {split}/{task_id}/{test_index}")
            test_input_colors = _grid_colors(pair["input"], f"{split}/{task_id}/test/{test_index}/input")
            test_output_colors = _grid_colors(solution_outputs[test_index], f"{split}/{task_id}/test/{test_index}/output")
            test_pair_colors = test_input_colors | test_output_colors

            rows.append(
                _comparison_row(
                    split=split,
                    task_id=task_id,
                    test_index=test_index,
                    scope="pair",
                    train_colors=train_pair_colors,
                    test_colors=test_pair_colors,
                )
            )
            rows.append(
                _comparison_row(
                    split=split,
                    task_id=task_id,
                    test_index=test_index,
                    scope="input",
                    train_colors=train_input_colors,
                    test_colors=test_input_colors,
                )
            )
            rows.append(
                _comparison_row(
                    split=split,
                    task_id=task_id,
                    test_index=test_index,
                    scope="output",
                    train_colors=train_output_colors,
                    test_colors=test_output_colors,
                )
            )

    return rows


def _load_random_train_rows(
    *,
    split: str,
    challenges_path: Path,
    rng: random.Random,
    samples_per_task: int,
) -> list[dict[str, Any]]:
    challenges = _load_json_dict(challenges_path)
    rows: list[dict[str, Any]] = []

    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"Expected task object for {split}/{task_id}")
        train_pairs = task.get("train", [])
        if not isinstance(train_pairs, list):
            raise ValueError(f"Expected train list for {split}/{task_id}")
        if len(train_pairs) < 2:
            continue

        pair_colors: list[dict[str, set[int]]] = []
        for train_index, pair in enumerate(train_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"Expected train pair object for {split}/{task_id}/{train_index}")
            pair_colors.append(_train_pair_scope_colors(pair, f"{split}/{task_id}/train/{train_index}"))

        selected_indices = rng.sample(range(len(train_pairs)), k=min(samples_per_task, len(train_pairs)))
        for sample_index, heldout_train_index in enumerate(selected_indices):
            for scope in SCOPE_ORDER:
                rest_train_colors: set[int] = set()
                for train_index, colors in enumerate(pair_colors):
                    if train_index != heldout_train_index:
                        rest_train_colors |= colors[scope]
                rows.append(
                    _random_train_comparison_row(
                        split=split,
                        task_id=task_id,
                        sample_index=sample_index,
                        heldout_train_index=heldout_train_index,
                        scope=scope,
                        rest_train_colors=rest_train_colors,
                        heldout_train_colors=pair_colors[heldout_train_index][scope],
                    )
                )

    return rows


def _write_csv(rows: list[dict[str, Any]], out_path: Path, fieldnames: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    count_column: str = "test_pair_count",
) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for split in SPLIT_ORDER:
        for scope in SCOPE_ORDER:
            subset = [row for row in rows if row["split"] == split and row["scope"] == scope]
            total = len(subset)
            if not total:
                continue
            introduced = sum(1 for row in subset if row["introduced"])
            removed = sum(1 for row in subset if row["removed"])
            both = sum(1 for row in subset if row["introduced"] and row["removed"])
            changed = sum(1 for row in subset if row["changed"])
            unchanged = total - changed
            summary_rows.append(
                {
                    "split": split,
                    "scope": scope,
                    count_column: total,
                    "introduced_count": introduced,
                    "introduced_fraction": f"{introduced / total:.6g}",
                    "removed_count": removed,
                    "removed_fraction": f"{removed / total:.6g}",
                    "both_count": both,
                    "both_fraction": f"{both / total:.6g}",
                    "changed_count": changed,
                    "changed_fraction": f"{changed / total:.6g}",
                    "unchanged_count": unchanged,
                    "unchanged_fraction": f"{unchanged / total:.6g}",
                }
            )

    _write_csv(
        summary_rows,
        out_path,
        [
            "split",
            "scope",
            count_column,
            "introduced_count",
            "introduced_fraction",
            "removed_count",
            "removed_fraction",
            "both_count",
            "both_fraction",
            "changed_count",
            "changed_fraction",
            "unchanged_count",
            "unchanged_fraction",
        ],
    )
    return summary_rows


def _write_task_summary(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    prefix: str = "",
) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for split in SPLIT_ORDER:
        for scope in SCOPE_ORDER:
            task_groups: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                if row["split"] == split and row["scope"] == scope:
                    task_groups.setdefault(str(row["task_id"]), []).append(row)

            total = len(task_groups)
            if not total:
                continue
            introduced = sum(1 for group in task_groups.values() if any(row["introduced"] for row in group))
            removed = sum(1 for group in task_groups.values() if any(row["removed"] for row in group))
            both = sum(
                1
                for group in task_groups.values()
                if any(row["introduced"] for row in group) and any(row["removed"] for row in group)
            )
            changed = sum(1 for group in task_groups.values() if any(row["changed"] for row in group))
            unchanged = total - changed
            summary_rows.append(
                {
                    "split": split,
                    "scope": scope,
                    "task_count": total,
                    f"{prefix}introduced_task_count": introduced,
                    f"{prefix}introduced_task_fraction": f"{introduced / total:.6g}",
                    f"{prefix}removed_task_count": removed,
                    f"{prefix}removed_task_fraction": f"{removed / total:.6g}",
                    f"{prefix}both_task_count": both,
                    f"{prefix}both_task_fraction": f"{both / total:.6g}",
                    f"{prefix}changed_task_count": changed,
                    f"{prefix}changed_task_fraction": f"{changed / total:.6g}",
                    f"{prefix}unchanged_task_count": unchanged,
                    f"{prefix}unchanged_task_fraction": f"{unchanged / total:.6g}",
                }
            )

    _write_csv(
        summary_rows,
        out_path,
        [
            "split",
            "scope",
            "task_count",
            f"{prefix}introduced_task_count",
            f"{prefix}introduced_task_fraction",
            f"{prefix}removed_task_count",
            f"{prefix}removed_task_fraction",
            f"{prefix}both_task_count",
            f"{prefix}both_task_fraction",
            f"{prefix}changed_task_count",
            f"{prefix}changed_task_fraction",
            f"{prefix}unchanged_task_count",
            f"{prefix}unchanged_task_fraction",
        ],
    )
    return summary_rows


def _write_color_frequency(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    count_column: str = "test_pair_count",
) -> None:
    counters: Counter[tuple[str, str, str, int]] = Counter()
    for row in rows:
        for kind, colors_key in (("introduced", "introduced_colors"), ("removed", "removed_colors")):
            for char in row[colors_key]:
                counters[(row["split"], row["scope"], kind, int(char))] += 1

    output_rows = [
        {
            "split": split,
            "scope": scope,
            "change_type": kind,
            "color": color,
            count_column: count,
        }
        for (split, scope, kind, color), count in sorted(counters.items())
    ]
    _write_csv(output_rows, out_path, ["split", "scope", "change_type", "color", count_column])


def _combined_summary_rows(
    *,
    test_summary_rows: list[dict[str, Any]],
    random_train_summary_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    for comparison, rows, count_column in (
        ("test_vs_train", test_summary_rows, "test_pair_count"),
        ("random_train_vs_rest", random_train_summary_rows, "random_train_pair_count"),
    ):
        for row in rows:
            combined.append(
                {
                    "comparison": comparison,
                    "split": row["split"],
                    "scope": row["scope"],
                    "comparison_count": row[count_column],
                    "introduced_count": row["introduced_count"],
                    "introduced_fraction": row["introduced_fraction"],
                    "removed_count": row["removed_count"],
                    "removed_fraction": row["removed_fraction"],
                    "both_count": row["both_count"],
                    "both_fraction": row["both_fraction"],
                    "changed_count": row["changed_count"],
                    "changed_fraction": row["changed_fraction"],
                    "unchanged_count": row["unchanged_count"],
                    "unchanged_fraction": row["unchanged_fraction"],
                }
            )
    return combined


def _write_combined_summary(
    *,
    test_summary_rows: list[dict[str, Any]],
    random_train_summary_rows: list[dict[str, Any]],
    out_path: Path,
) -> list[dict[str, Any]]:
    combined = _combined_summary_rows(
        test_summary_rows=test_summary_rows,
        random_train_summary_rows=random_train_summary_rows,
    )
    _write_csv(
        combined,
        out_path,
        [
            "comparison",
            "split",
            "scope",
            "comparison_count",
            "introduced_count",
            "introduced_fraction",
            "removed_count",
            "removed_fraction",
            "both_count",
            "both_fraction",
            "changed_count",
            "changed_fraction",
            "unchanged_count",
            "unchanged_fraction",
        ],
    )
    return combined


def _plot_summary(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("introduced_count", "Introduced"),
        ("removed_count", "Removed"),
        ("both_count", "Both"),
        ("unchanged_count", "Unchanged"),
    ]
    colors = ["#4C78A8", "#F58518", "#B279A2", "#54A24B"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=180, sharey=False)
    fig.suptitle("ARC-AGI-2 Test-Pair Color Changes vs. Training Pairs", fontsize=15, fontweight="bold")

    for ax, scope in zip(axes, SCOPE_ORDER, strict=False):
        scope_rows = {row["split"]: row for row in summary_rows if row["scope"] == scope}
        x_centers = list(range(len(SPLIT_ORDER)))
        width = 0.18
        max_y = 0
        for metric_index, (metric, label) in enumerate(metrics):
            offset = (metric_index - 1.5) * width
            values = [int(scope_rows[split][metric]) for split in SPLIT_ORDER]
            max_y = max(max_y, max(values))
            bars = ax.bar(
                [x + offset for x in x_centers],
                values,
                width=width,
                label=label,
                color=colors[metric_index],
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, value in zip(bars, values, strict=False):
                if value == 0:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + max(1, max_y * 0.015),
                    str(value),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(scope.title())
        ax.set_xticks(x_centers)
        ax.set_xticklabels([split.title() for split in SPLIT_ORDER])
        ax.set_ylabel("Number of test pairs")
        ax.set_ylim(0, max(1, max_y * 1.18))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if scope == "output":
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_test_vs_random_summary(combined_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("introduced_fraction", "Introduced"),
        ("removed_fraction", "Removed"),
        ("both_fraction", "Both"),
        ("changed_fraction", "Any change"),
    ]
    colors = ["#4C78A8", "#F58518", "#B279A2", "#54A24B"]
    groups = [
        ("training", "test_vs_train", "Training\nTest"),
        ("training", "random_train_vs_rest", "Training\nRandom train"),
        ("evaluation", "test_vs_train", "Evaluation\nTest"),
        ("evaluation", "random_train_vs_rest", "Evaluation\nRandom train"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180, sharey=True)
    fig.suptitle("ARC-AGI-2 Color-Change Rates: Test Pairs vs. Random Train Pairs", fontsize=15, fontweight="bold")

    for ax, scope in zip(axes, SCOPE_ORDER, strict=False):
        lookup = {
            (row["split"], row["comparison"]): row
            for row in combined_rows
            if row["scope"] == scope
        }
        x_centers = list(range(len(groups)))
        width = 0.18
        for metric_index, (metric, label) in enumerate(metrics):
            offset = (metric_index - 1.5) * width
            values = [float(lookup[(split, comparison)][metric]) for split, comparison, _ in groups]
            bars = ax.bar(
                [x + offset for x in x_centers],
                values,
                width=width,
                label=label,
                color=colors[metric_index],
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, value in zip(bars, values, strict=False):
                if value == 0:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.018,
                    f"{value:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

        ax.set_title(scope.title())
        ax.set_xticks(x_centers)
        ax.set_xticklabels([label for _, _, label in groups], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction of comparisons")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if scope == "output":
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_color_change_report(
    datasets: dict[str, dict[str, Path]],
    out_dir: Path,
    *,
    seed: int,
    random_train_samples_per_task: int,
) -> list[Path]:
    rows: list[dict[str, Any]] = []
    random_train_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for split in SPLIT_ORDER:
        rows.extend(
            _load_split_rows(
                split=split,
                challenges_path=datasets[split]["challenges"],
                solutions_path=datasets[split]["solutions"],
            )
        )
        random_train_rows.extend(
            _load_random_train_rows(
                split=split,
                challenges_path=datasets[split]["challenges"],
                rng=rng,
                samples_per_task=random_train_samples_per_task,
            )
        )

    detail_csv = out_dir / "arc_agi2_test_color_changes_by_pair.csv"
    summary_csv = out_dir / "arc_agi2_test_color_changes_summary.csv"
    task_summary_csv = out_dir / "arc_agi2_test_color_changes_task_summary.csv"
    color_frequency_csv = out_dir / "arc_agi2_test_color_change_frequency_by_color.csv"
    plot_path = out_dir / "arc_agi2_test_color_changes_summary.png"
    random_train_detail_csv = out_dir / "arc_agi2_random_train_color_changes_by_pair.csv"
    random_train_summary_csv = out_dir / "arc_agi2_random_train_color_changes_summary.csv"
    random_train_task_summary_csv = out_dir / "arc_agi2_random_train_color_changes_task_summary.csv"
    random_train_color_frequency_csv = out_dir / "arc_agi2_random_train_color_change_frequency_by_color.csv"
    combined_summary_csv = out_dir / "arc_agi2_test_vs_random_train_color_changes_summary.csv"
    combined_plot_path = out_dir / "arc_agi2_test_vs_random_train_color_changes_summary.png"

    _write_csv(
        rows,
        detail_csv,
        [
            "split",
            "task_id",
            "test_index",
            "scope",
            "train_color_count",
            "test_color_count",
            "introduced_color_count",
            "removed_color_count",
            "introduced",
            "removed",
            "changed",
            "train_colors",
            "test_colors",
            "introduced_colors",
            "removed_colors",
        ],
    )
    _write_csv(
        random_train_rows,
        random_train_detail_csv,
        [
            "split",
            "task_id",
            "sample_index",
            "heldout_train_index",
            "scope",
            "rest_train_color_count",
            "heldout_train_color_count",
            "introduced_color_count",
            "removed_color_count",
            "introduced",
            "removed",
            "changed",
            "rest_train_colors",
            "heldout_train_colors",
            "introduced_colors",
            "removed_colors",
        ],
    )
    summary_rows = _write_summary(rows, summary_csv)
    _write_task_summary(rows, task_summary_csv)
    _write_color_frequency(rows, color_frequency_csv)
    _plot_summary(summary_rows, plot_path)
    random_train_summary_rows = _write_summary(
        random_train_rows,
        random_train_summary_csv,
        count_column="random_train_pair_count",
    )
    _write_task_summary(random_train_rows, random_train_task_summary_csv)
    _write_color_frequency(
        random_train_rows,
        random_train_color_frequency_csv,
        count_column="random_train_pair_count",
    )
    combined_rows = _write_combined_summary(
        test_summary_rows=summary_rows,
        random_train_summary_rows=random_train_summary_rows,
        out_path=combined_summary_csv,
    )
    _plot_test_vs_random_summary(combined_rows, combined_plot_path)
    return [
        plot_path,
        combined_plot_path,
        detail_csv,
        summary_csv,
        task_summary_csv,
        color_frequency_csv,
        random_train_detail_csv,
        random_train_summary_csv,
        random_train_task_summary_csv,
        random_train_color_frequency_csv,
        combined_summary_csv,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze ARC-AGI-2 colors introduced or removed in test pairs versus training pairs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/arc_agi2_color_changes"),
        help="Directory for generated CSV and PNG report files.",
    )
    parser.add_argument("--training", type=Path, default=DEFAULT_PATHS["training"]["challenges"])
    parser.add_argument("--training-solutions", type=Path, default=DEFAULT_PATHS["training"]["solutions"])
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_PATHS["evaluation"]["challenges"])
    parser.add_argument("--evaluation-solutions", type=Path, default=DEFAULT_PATHS["evaluation"]["solutions"])
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for selecting random held-out train pairs.",
    )
    parser.add_argument(
        "--random-train-samples-per-task",
        type=int,
        default=1,
        help="Number of random train pairs to hold out per task.",
    )
    args = parser.parse_args()
    if args.random_train_samples_per_task < 1:
        raise ValueError("--random-train-samples-per-task must be >= 1")

    written = build_color_change_report(
        {
            "training": {"challenges": args.training, "solutions": args.training_solutions},
            "evaluation": {"challenges": args.evaluation, "solutions": args.evaluation_solutions},
        },
        args.out_dir,
        seed=args.seed,
        random_train_samples_per_task=args.random_train_samples_per_task,
    )
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
