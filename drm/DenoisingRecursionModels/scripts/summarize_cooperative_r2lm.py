#!/usr/bin/env python3
"""Summarize learned, random, and fixed-pair cooperative R²LM evaluations."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 5, 10, 32)
PAIR_NAMES = ("L0+L1", "L0+L2", "L0+L3", "L1+L2", "L1+L3", "L2+L3")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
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
    result_dir = root / label / f"step_{step}"
    payload = read_json(result_dir / "metrics.json")
    diagnostics = read_json(
        result_dir / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    metrics = payload["metrics"]
    row = {
        "label": label,
        **{f"pass@{k}": metrics[f"ARC/pass@{k}"] for k in PASS_KS},
        "dense_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"]["exact_accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
        "metrics_path": str(result_dir / "metrics.json"),
    }
    return row, task_scores(diagnostics["queries"])


def fmt(value: float, denominator: int) -> str:
    numerator = round(value * denominator)
    if math.isclose(value, numerator / denominator, abs_tol=1e-10):
        return f"{numerator}/{denominator} ({100 * value:.1f}%)"
    return f"{100 * value:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--views", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()

    learned, learned_tasks = load_row(args.root, "learned", args.step)
    random_row, random_tasks = load_row(args.root, "random", args.step)
    fixed_rows: list[dict[str, Any]] = []
    fixed_tasks: list[dict[str, dict[int, float]]] = []
    for route_index in range(len(PAIR_NAMES)):
        row, scores = load_row(args.root, f"fixed_route_{route_index}", args.step)
        row["route_index"] = route_index
        row["pair"] = PAIR_NAMES[route_index]
        fixed_rows.append(row)
        fixed_tasks.append(scores)

    task_names = sorted(learned_tasks)
    if set(random_tasks) != set(task_names):
        raise ValueError("random-route tasks do not match learned-route tasks")
    for route_index, scores in enumerate(fixed_tasks):
        if set(scores) != set(task_names):
            raise ValueError(f"fixed route {route_index} tasks do not match")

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
    unique_tasks = {
        str(route): sorted(
            solved_sets[route]
            - set().union(
                *(solved_sets[other] for other in range(len(solved_sets)) if other != route)
            )
        )
        for route in range(len(solved_sets))
    }
    task_details = []
    for task in task_names:
        task_details.append(
            {
                "task_name": task,
                "learned": {f"pass@{k}": learned_tasks[task][k] for k in PASS_KS},
                "random": {f"pass@{k}": random_tasks[task][k] for k in PASS_KS},
                "solving_fixed_routes": {
                    f"pass@{k}": [
                        route
                        for route, scores in enumerate(fixed_tasks)
                        if scores[task][k] > 0
                    ]
                    for k in PASS_KS
                },
            }
        )

    summary = {
        "format_version": 1,
        "protocol": {
            "checkpoint_step": args.step,
            "views": args.views,
            "evaluation_batch_size": args.batch_size,
            "pair_routes": dict(enumerate(PAIR_NAMES)),
        },
        "learned_step_router": learned,
        "balanced_random_step_router": random_row,
        "fixed_pair_routes": fixed_rows,
        "diagnostic_oracle_fixed_pair_per_task": oracle,
        "unique_pass32_tasks_by_fixed_pair": unique_tasks,
        "task_details": task_details,
        "caveat": "The fixed-pair oracle uses hidden evaluation labels and is diagnostic only.",
    }
    atomic_write(args.root / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")

    count = len(task_names)
    lines = [
        f"# Cooperative R²LM AIRV-{args.views} diagnostic",
        "",
        "All rows use the same checkpoint, candidate views, and denoising RNG seed.",
        "",
        "| Route policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in (("Learned step router", learned), ("Balanced random steps", random_row)):
        lines.append(
            f"| {label} | "
            + " | ".join(fmt(row[f"pass@{k}"], count) for k in PASS_KS)
            + f" | {row['dense_accuracy']:.4f} | {row['evaluation_seconds']:.1f} |"
        )
    for row in fixed_rows:
        lines.append(
            f"| Fixed {row['pair']} | "
            + " | ".join(fmt(row[f"pass@{k}"], count) for k in PASS_KS)
            + f" | {row['dense_accuracy']:.4f} | {row['evaluation_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Fixed-pair diagnostic oracle",
            "",
            "| Oracle | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 |",
            "|---|---:|---:|---:|---:|---:|",
            "| Best fixed pair per task | "
            + " | ".join(fmt(oracle[f"pass@{k}"], count) for k in PASS_KS)
            + " |",
            "",
            "This oracle uses hidden evaluation labels and is not deployable.",
            "",
            "## Unique pass@32 solves",
            "",
        ]
    )
    for route, pair in enumerate(PAIR_NAMES):
        tasks = unique_tasks[str(route)]
        lines.append(f"- {pair}: {', '.join(tasks) if tasks else 'none'}")
    lines.append("")
    atomic_write(args.root / "summary.md", "\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
