#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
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

ROLE_ORDER = ["train_input", "train_output", "test_input", "test_output"]
ROLE_LABELS = {
    "train_input": "Train inputs",
    "train_output": "Train outputs",
    "test_input": "Test inputs",
    "test_output": "Test outputs",
}
ROLE_COLORS = {
    "train_input": "#4C78A8",
    "train_output": "#72B7B2",
    "test_input": "#F58518",
    "test_output": "#E45756",
}
SPLIT_ORDER = ["training", "evaluation"]


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _grid_shape(grid: Any, context: str) -> tuple[int, int]:
    if not isinstance(grid, list) or not grid:
        raise ValueError(f"Expected non-empty grid list for {context}")
    if not isinstance(grid[0], list) or not grid[0]:
        raise ValueError(f"Expected non-empty first grid row for {context}")

    width = len(grid[0])
    for row_index, row in enumerate(grid):
        if not isinstance(row, list):
            raise ValueError(f"Expected list row {row_index} for {context}")
        if len(row) != width:
            raise ValueError(f"Expected rectangular grid for {context}")
    return len(grid), width


def _board_row(
    *,
    split: str,
    task_id: str,
    pair_type: str,
    pair_index: int,
    board_role: str,
    grid: Any,
) -> dict[str, Any]:
    height, width = _grid_shape(grid, f"{split}/{task_id}/{board_role}/{pair_index}")
    return {
        "split": split,
        "task_id": task_id,
        "pair_type": pair_type,
        "pair_index": pair_index,
        "board_role": board_role,
        "height": height,
        "width": width,
        "area": height * width,
    }


def _mean_relation(test_areas: list[int], train_areas: list[int]) -> str:
    test_mean = mean(test_areas)
    train_mean = mean(train_areas)
    if test_mean > train_mean:
        return "grows"
    if test_mean < train_mean:
        return "shrinks"
    return "same"


def _range_relation(test_areas: list[int], train_areas: list[int]) -> str:
    train_min = min(train_areas)
    train_max = max(train_areas)
    positions: set[str] = set()
    for area in test_areas:
        if area < train_min:
            positions.add("below_train_range")
        elif area > train_max:
            positions.add("above_train_range")
        else:
            positions.add("within_train_range")
    if len(positions) == 1:
        return positions.pop()
    return "mixed"


def _relation_row(
    *,
    split: str,
    task_id: str,
    board_kind: str,
    train_areas: list[int],
    test_areas: list[int],
) -> dict[str, Any]:
    return {
        "split": split,
        "task_id": task_id,
        "board_kind": board_kind,
        "train_min_area": min(train_areas),
        "train_mean_area": f"{mean(train_areas):.6g}",
        "train_max_area": max(train_areas),
        "test_min_area": min(test_areas),
        "test_mean_area": f"{mean(test_areas):.6g}",
        "test_max_area": max(test_areas),
        "mean_relation": _mean_relation(test_areas, train_areas),
        "range_relation": _range_relation(test_areas, train_areas),
        "train_areas": ";".join(str(v) for v in train_areas),
        "test_areas": ";".join(str(v) for v in test_areas),
    }


def _load_split_rows(
    *,
    split: str,
    challenges_path: Path,
    solutions_path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    challenges = _load_json_dict(challenges_path)
    solutions = _load_json_dict(solutions_path) if solutions_path and solutions_path.exists() else {}

    board_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []

    for task_id, task in challenges.items():
        if not isinstance(task, dict):
            raise ValueError(f"Expected task object for {split}/{task_id}")
        train_pairs = task.get("train", [])
        test_pairs = task.get("test", [])
        if not isinstance(train_pairs, list) or not isinstance(test_pairs, list):
            raise ValueError(f"Expected train/test lists for {split}/{task_id}")

        train_input_areas: list[int] = []
        train_output_areas: list[int] = []
        test_input_areas: list[int] = []
        test_output_areas: list[int] = []

        for pair_index, pair in enumerate(train_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"Expected train pair object for {split}/{task_id}/{pair_index}")
            input_row = _board_row(
                split=split,
                task_id=task_id,
                pair_type="train",
                pair_index=pair_index,
                board_role="train_input",
                grid=pair["input"],
            )
            output_row = _board_row(
                split=split,
                task_id=task_id,
                pair_type="train",
                pair_index=pair_index,
                board_role="train_output",
                grid=pair["output"],
            )
            board_rows.extend([input_row, output_row])
            train_input_areas.append(int(input_row["area"]))
            train_output_areas.append(int(output_row["area"]))

        solution_outputs = solutions.get(task_id, [])
        if solution_outputs and not isinstance(solution_outputs, list):
            raise ValueError(f"Expected solution output list for {split}/{task_id}")
        if solution_outputs and len(solution_outputs) != len(test_pairs):
            raise ValueError(
                f"Expected {len(test_pairs)} solution outputs for {split}/{task_id}, got {len(solution_outputs)}"
            )

        for pair_index, pair in enumerate(test_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"Expected test pair object for {split}/{task_id}/{pair_index}")
            input_row = _board_row(
                split=split,
                task_id=task_id,
                pair_type="test",
                pair_index=pair_index,
                board_role="test_input",
                grid=pair["input"],
            )
            board_rows.append(input_row)
            test_input_areas.append(int(input_row["area"]))

            output_grid = solution_outputs[pair_index] if solution_outputs else pair.get("output")
            if output_grid is not None:
                output_row = _board_row(
                    split=split,
                    task_id=task_id,
                    pair_type="test",
                    pair_index=pair_index,
                    board_role="test_output",
                    grid=output_grid,
                )
                board_rows.append(output_row)
                test_output_areas.append(int(output_row["area"]))

        if train_input_areas and test_input_areas:
            relation_rows.append(
                _relation_row(
                    split=split,
                    task_id=task_id,
                    board_kind="input",
                    train_areas=train_input_areas,
                    test_areas=test_input_areas,
                )
            )
        if train_output_areas and test_output_areas:
            relation_rows.append(
                _relation_row(
                    split=split,
                    task_id=task_id,
                    board_kind="output",
                    train_areas=train_output_areas,
                    test_areas=test_output_areas,
                )
            )

    return board_rows, relation_rows


def _write_csv(rows: list[dict[str, Any]], out_path: Path, fieldnames: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_relation_summary_csv(relation_rows: list[dict[str, Any]], out_path: Path) -> None:
    counters: Counter[tuple[str, str, str, str]] = Counter()
    totals: Counter[tuple[str, str, str]] = Counter()
    for row in relation_rows:
        for relation_type in ("mean_relation", "range_relation"):
            key = (row["split"], row["board_kind"], relation_type)
            counters[(*key, row[relation_type])] += 1
            totals[key] += 1

    rows: list[dict[str, Any]] = []
    for (split, board_kind, relation_type, relation), task_count in sorted(counters.items()):
        total = totals[(split, board_kind, relation_type)]
        rows.append(
            {
                "split": split,
                "board_kind": board_kind,
                "relation_type": relation_type,
                "relation": relation,
                "task_count": task_count,
                "task_fraction": f"{task_count / total:.6g}",
            }
        )
    _write_csv(
        rows,
        out_path,
        ["split", "board_kind", "relation_type", "relation", "task_count", "task_fraction"],
    )


def _write_dimension_histogram_counts_csv(board_rows: list[dict[str, Any]], out_path: Path) -> None:
    counters: Counter[tuple[str, str, str, int]] = Counter()
    for row in board_rows:
        for metric in ("height", "width", "area"):
            counters[(row["split"], row["board_role"], metric, int(row[metric]))] += 1

    rows = [
        {
            "split": split,
            "board_role": board_role,
            "dimension": metric,
            "value": value,
            "board_count": board_count,
        }
        for (split, board_role, metric, value), board_count in sorted(counters.items())
    ]
    _write_csv(rows, out_path, ["split", "board_role", "dimension", "value", "board_count"])


def _plot_dimension_histograms(board_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_height = max(int(row["height"]) for row in board_rows)
    max_width = max(int(row["width"]) for row in board_rows)
    max_area = max(int(row["area"]) for row in board_rows)
    area_bin_width = 25
    area_upper = ((max_area + area_bin_width - 1) // area_bin_width) * area_bin_width

    metric_specs = [
        ("height", "Height", [x - 0.5 for x in range(1, max_height + 2)]),
        ("width", "Width", [x - 0.5 for x in range(1, max_width + 2)]),
        ("area", "Area", list(range(0, area_upper + area_bin_width, area_bin_width))),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.3), dpi=180)
    fig.suptitle("ARC-AGI-2 Board Dimension Histograms", fontsize=15, fontweight="bold")

    for row_index, split in enumerate(SPLIT_ORDER):
        split_rows = [row for row in board_rows if row["split"] == split]
        for col_index, (metric, title, bins) in enumerate(metric_specs):
            ax = axes[row_index][col_index]
            for role in ROLE_ORDER:
                values = [int(row[metric]) for row in split_rows if row["board_role"] == role]
                if not values:
                    continue
                ax.hist(
                    values,
                    bins=bins,
                    histtype="step",
                    linewidth=1.9,
                    color=ROLE_COLORS[role],
                    label=f"{ROLE_LABELS[role]} (n={len(values)})",
                )

            ax.set_title(f"{split.title()} split: {title}")
            ax.set_xlabel(title if metric != "area" else "Area (height x width)")
            ax.set_ylabel("Number of boards")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            if metric in {"height", "width"}:
                ax.set_xlim(0.5, max(max_height, max_width) + 0.5)
                ax.set_xticks(list(range(1, max(max_height, max_width) + 1, 2)))
            if row_index == 0 and col_index == 2:
                ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_test_vs_train_relations(relation_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    relation_specs = [
        ("mean_relation", ["shrinks", "same", "grows"], "Mean test area vs. mean train area"),
        (
            "range_relation",
            ["below_train_range", "within_train_range", "above_train_range", "mixed"],
            "Test areas vs. train area range",
        ),
    ]
    display = {
        "shrinks": "Shrinks",
        "same": "Same",
        "grows": "Grows",
        "below_train_range": "Below range",
        "within_train_range": "Within range",
        "above_train_range": "Above range",
        "mixed": "Mixed",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.7, 8.0), dpi=180)
    fig.suptitle("ARC-AGI-2 Test Board Area Relative to Train Items", fontsize=15, fontweight="bold")

    for row_index, board_kind in enumerate(("input", "output")):
        kind_rows = [row for row in relation_rows if row["board_kind"] == board_kind]
        for col_index, (relation_type, categories, title) in enumerate(relation_specs):
            ax = axes[row_index][col_index]
            xs = list(range(len(categories)))
            width = 0.36
            max_y = 0
            for split_index, split in enumerate(SPLIT_ORDER):
                split_rows = [row for row in kind_rows if row["split"] == split]
                counter = Counter(row[relation_type] for row in split_rows)
                values = [counter.get(category, 0) for category in categories]
                max_y = max(max_y, max(values, default=0))
                offset = (split_index - 0.5) * width
                bars = ax.bar(
                    [x + offset for x in xs],
                    values,
                    width=width,
                    label=f"{split.title()} (n={len(split_rows)})",
                    color="#4C78A8" if split == "training" else "#54A24B",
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

            ax.set_title(f"{board_kind.title()} boards: {title}")
            ax.set_ylabel("Number of tasks")
            ax.set_xticks(xs)
            ax.set_xticklabels([display[category] for category in categories], rotation=0)
            ax.set_ylim(0, max(1, max_y * 1.18))
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            if row_index == 0 and col_index == 1:
                ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_board_dimension_report(
    datasets: dict[str, dict[str, Path | None]],
    out_dir: Path,
) -> list[Path]:
    board_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []
    for split in SPLIT_ORDER:
        split_board_rows, split_relation_rows = _load_split_rows(
            split=split,
            challenges_path=datasets[split]["challenges"],
            solutions_path=datasets[split].get("solutions"),
        )
        board_rows.extend(split_board_rows)
        relation_rows.extend(split_relation_rows)

    dimensions_png = out_dir / "arc_agi2_board_dimension_histograms.png"
    relation_png = out_dir / "arc_agi2_test_vs_train_area_relations.png"
    board_csv = out_dir / "arc_agi2_board_dimensions.csv"
    dimension_counts_csv = out_dir / "arc_agi2_board_dimension_histogram_counts.csv"
    relation_csv = out_dir / "arc_agi2_test_vs_train_area_by_task.csv"
    summary_csv = out_dir / "arc_agi2_test_vs_train_area_summary.csv"

    _plot_dimension_histograms(board_rows, dimensions_png)
    _plot_test_vs_train_relations(relation_rows, relation_png)
    _write_csv(
        board_rows,
        board_csv,
        ["split", "task_id", "pair_type", "pair_index", "board_role", "height", "width", "area"],
    )
    _write_dimension_histogram_counts_csv(board_rows, dimension_counts_csv)
    _write_csv(
        relation_rows,
        relation_csv,
        [
            "split",
            "task_id",
            "board_kind",
            "train_min_area",
            "train_mean_area",
            "train_max_area",
            "test_min_area",
            "test_mean_area",
            "test_max_area",
            "mean_relation",
            "range_relation",
            "train_areas",
            "test_areas",
        ],
    )
    _write_relation_summary_csv(relation_rows, summary_csv)
    return [dimensions_png, relation_png, board_csv, dimension_counts_csv, relation_csv, summary_csv]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot ARC-AGI-2 board dimension histograms and test-vs-train size relation frequencies."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/arc_agi2_board_dimensions"),
        help="Directory for generated PNG and CSV report files.",
    )
    parser.add_argument("--training", type=Path, default=DEFAULT_PATHS["training"]["challenges"])
    parser.add_argument("--training-solutions", type=Path, default=DEFAULT_PATHS["training"]["solutions"])
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_PATHS["evaluation"]["challenges"])
    parser.add_argument("--evaluation-solutions", type=Path, default=DEFAULT_PATHS["evaluation"]["solutions"])
    args = parser.parse_args()

    written = build_board_dimension_report(
        {
            "training": {"challenges": args.training, "solutions": args.training_solutions},
            "evaluation": {"challenges": args.evaluation, "solutions": args.evaluation_solutions},
        },
        args.out_dir,
    )
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
