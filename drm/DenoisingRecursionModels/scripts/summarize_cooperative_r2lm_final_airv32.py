#!/usr/bin/env python3
"""Summarize selected deployable policies and the fixed-route AIRV-32 oracle."""

from __future__ import annotations

from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 5, 10, 32)
PAIR_NAMES = ("L0+L1", "L0+L2", "L0+L3", "L1+L2", "L1+L3", "L2+L3")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, payload: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


def task_scores(queries: list[dict[str, Any]]) -> dict[str, dict[int, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        grouped[query["task_name"]].append(query)
    return {
        task: {
            k: sum(
                item["correct_rank"] is not None and item["correct_rank"] <= k
                for item in items
            )
            / len(items)
            for k in PASS_KS
        }
        for task, items in grouped.items()
    }


def load_row(root: Path, label: str, step: int) -> tuple[dict[str, Any], dict[str, dict[int, float]]]:
    result = root / label / f"step_{step}"
    payload = read_json(result / "metrics.json")
    diagnostics = read_json(
        result / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    metrics = payload["metrics"]
    return (
        {
            "label": label,
            **{f"pass@{k}": float(metrics[f"ARC/pass@{k}"]) for k in PASS_KS},
            "dense_accuracy": float(metrics["all"]["accuracy"]),
            "lm_loss": float(metrics["all"]["lm_loss"]),
            "evaluation_seconds": float(payload["benchmark"]["evaluation_seconds"]),
            "metrics_path": str(result / "metrics.json"),
        },
        task_scores(diagnostics["queries"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()

    selection = read_json(args.selection)
    deployable: list[dict[str, Any]] = []
    deployable_tasks: dict[str, dict[str, dict[int, float]]] = {}
    for label in selection["airv32_labels"]:
        row, scores = load_row(args.root, label, args.step)
        deployable.append(row)
        deployable_tasks[label] = scores

    fixed_rows: list[dict[str, Any]] = []
    fixed_tasks: list[dict[str, dict[int, float]]] = []
    for route in range(6):
        row, scores = load_row(args.root, f"fixed_route_{route}", args.step)
        row["pair"] = PAIR_NAMES[route]
        fixed_rows.append(row)
        fixed_tasks.append(scores)

    task_names = sorted(fixed_tasks[0])
    oracle = {
        f"pass@{k}": sum(
            max(scores[task][k] for scores in fixed_tasks)
            for task in task_names
        )
        / len(task_names)
        for k in PASS_KS
    }
    solved_sets = [
        {task for task in task_names if scores[task][32] > 0}
        for scores in fixed_tasks
    ]
    unique = {
        str(route): sorted(
            solved_sets[route]
            - set().union(
                *(
                    solved_sets[other]
                    for other in range(6)
                    if other != route
                )
            )
        )
        for route in range(6)
    }
    rank_keys = ("pass@32", "pass@10", "pass@5", "pass@2", "pass@1", "dense_accuracy")
    best = max(
        deployable,
        key=lambda row: tuple(row[key] for key in rank_keys)
        + (-row["evaluation_seconds"],),
    )
    summary = {
        "format_version": 1,
        "protocol": {
            "checkpoint_step": args.step,
            "views": 32,
            "parent_tasks": len(task_names),
            "selection": selection,
        },
        "deployable_policies": deployable,
        "best_deployable_policy": best,
        "fixed_pair_routes": fixed_rows,
        "diagnostic_oracle_fixed_pair_per_task": oracle,
        "unique_pass32_tasks_by_fixed_pair": unique,
        "task_details": [
            {
                "task_name": task,
                "deployable": {
                    label: {f"pass@{k}": scores[task][k] for k in PASS_KS}
                    for label, scores in deployable_tasks.items()
                },
                "solving_fixed_routes": {
                    f"pass@{k}": [
                        route
                        for route, scores in enumerate(fixed_tasks)
                        if scores[task][k] > 0
                    ]
                    for k in PASS_KS
                },
            }
            for task in task_names
        ],
        "caveat": "The fixed-pair oracle uses hidden evaluation labels and is diagnostic only.",
    }
    atomic_write(
        args.root / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )

    lines = [
        "# Cooperative R²LM final AIRV-32 diagnostic",
        "",
        "| Policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in deployable + fixed_rows:
        label = row.get("pair", row["label"])
        passes = " | ".join(
            f"{round(24 * row[f'pass@{k}'])}/24" for k in PASS_KS
        )
        lines.append(
            f"| {label} | {passes} | {row['dense_accuracy']:.4f} | "
            f"{row['evaluation_seconds']:.1f} |"
        )
    oracle_passes = " | ".join(
        f"{round(24 * oracle[f'pass@{k}'])}/24" for k in PASS_KS
    )
    lines.extend(
        (
            "",
            "## Fixed-route oracle",
            "",
            "| Oracle | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Best fixed route per task | {oracle_passes} |",
            "",
            f"Best deployable policy: **{best['label']}**.",
            "",
        )
    )
    atomic_write(args.root / "summary.md", "\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
