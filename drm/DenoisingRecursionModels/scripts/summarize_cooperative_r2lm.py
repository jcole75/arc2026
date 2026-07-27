#!/usr/bin/env python3
"""Summarize learned, random, and fixed-route R²LM evaluations."""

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
    parser.add_argument(
        "--route-names",
        nargs="+",
        default=list(PAIR_NAMES),
        help="Ordered display names for fixed_route_0..N (default: six pairs)",
    )
    args = parser.parse_args()
    route_names = tuple(args.route_names)

    learned, learned_tasks = load_row(args.root, "learned", args.step)
    random_row, random_tasks = load_row(args.root, "random", args.step)
    capacity_row = None
    capacity_tasks = None
    if (args.root / "capacity" / f"step_{args.step}" / "metrics.json").is_file():
        capacity_row, capacity_tasks = load_row(
            args.root, "capacity", args.step
        )
    centered_row = None
    centered_tasks = None
    if (args.root / "centered" / f"step_{args.step}" / "metrics.json").is_file():
        centered_row, centered_tasks = load_row(args.root, "centered", args.step)
    standardized_row = None
    standardized_tasks = None
    if (args.root / "standardized" / f"step_{args.step}" / "metrics.json").is_file():
        standardized_row, standardized_tasks = load_row(
            args.root, "standardized", args.step
        )
    group_policies: dict[str, tuple[dict[str, Any], dict[str, dict[int, float]]]] = {}
    for label in (
        "group_learned",
        "group_capacity",
        "group_centered",
        "group_standardized",
    ):
        if (args.root / label / f"step_{args.step}" / "metrics.json").is_file():
            group_policies[label] = load_row(args.root, label, args.step)
    supervised_window_row = None
    supervised_window_tasks = None
    if (
        args.root
        / "supervised_window_standardized"
        / f"step_{args.step}"
        / "metrics.json"
    ).is_file():
        supervised_window_row, supervised_window_tasks = load_row(
            args.root,
            "supervised_window_standardized",
            args.step,
        )
    supervised_window_sticky_row = None
    supervised_window_sticky_tasks = None
    if (
        args.root
        / "supervised_window_sticky"
        / f"step_{args.step}"
        / "metrics.json"
    ).is_file():
        supervised_window_sticky_row, supervised_window_sticky_tasks = load_row(
            args.root,
            "supervised_window_sticky",
            args.step,
        )
    supervised_window_group_row = None
    supervised_window_group_tasks = None
    if (
        args.root
        / "supervised_window_group_warmup"
        / f"step_{args.step}"
        / "metrics.json"
    ).is_file():
        supervised_window_group_row, supervised_window_group_tasks = load_row(
            args.root,
            "supervised_window_group_warmup",
            args.step,
        )
    supervised_window_soft_row = None
    supervised_window_soft_tasks = None
    if (
        args.root
        / "supervised_window_soft"
        / f"step_{args.step}"
        / "metrics.json"
    ).is_file():
        supervised_window_soft_row, supervised_window_soft_tasks = load_row(
            args.root,
            "supervised_window_soft",
            args.step,
        )
    fixed_ensemble_row = None
    fixed_ensemble_tasks = None
    if (args.root / "fixed_ensemble" / f"step_{args.step}" / "metrics.json").is_file():
        fixed_ensemble_row, fixed_ensemble_tasks = load_row(
            args.root, "fixed_ensemble", args.step
        )
    fixed_rows: list[dict[str, Any]] = []
    fixed_tasks: list[dict[str, dict[int, float]]] = []
    for route_index in range(len(route_names)):
        row, scores = load_row(args.root, f"fixed_route_{route_index}", args.step)
        row["route_index"] = route_index
        row["pair"] = route_names[route_index]
        fixed_rows.append(row)
        fixed_tasks.append(scores)

    task_names = sorted(learned_tasks)
    if set(random_tasks) != set(task_names):
        raise ValueError("random-route tasks do not match learned-route tasks")
    if capacity_tasks is not None and set(capacity_tasks) != set(task_names):
        raise ValueError("capacity-route tasks do not match learned-route tasks")
    if centered_tasks is not None and set(centered_tasks) != set(task_names):
        raise ValueError("centered-route tasks do not match learned-route tasks")
    if standardized_tasks is not None and set(standardized_tasks) != set(task_names):
        raise ValueError("standardized-route tasks do not match learned-route tasks")
    for label, (_row, scores) in group_policies.items():
        if set(scores) != set(task_names):
            raise ValueError(f"{label} tasks do not match learned-route tasks")
    if (
        supervised_window_tasks is not None
        and set(supervised_window_tasks) != set(task_names)
    ):
        raise ValueError(
            "supervised-window tasks do not match learned-route tasks"
        )
    if (
        supervised_window_sticky_tasks is not None
        and set(supervised_window_sticky_tasks) != set(task_names)
    ):
        raise ValueError(
            "sticky supervised-window tasks do not match learned-route tasks"
        )
    if (
        supervised_window_group_tasks is not None
        and set(supervised_window_group_tasks) != set(task_names)
    ):
        raise ValueError(
            "group-warmup supervised-window tasks do not match learned-route tasks"
        )
    if (
        supervised_window_soft_tasks is not None
        and set(supervised_window_soft_tasks) != set(task_names)
    ):
        raise ValueError(
            "soft supervised-window tasks do not match learned-route tasks"
        )
    if fixed_ensemble_tasks is not None and set(fixed_ensemble_tasks) != set(task_names):
        raise ValueError("fixed-ensemble tasks do not match learned-route tasks")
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
                "capacity": (
                    {f"pass@{k}": capacity_tasks[task][k] for k in PASS_KS}
                    if capacity_tasks is not None
                    else None
                ),
                "centered": (
                    {f"pass@{k}": centered_tasks[task][k] for k in PASS_KS}
                    if centered_tasks is not None
                    else None
                ),
                "standardized": (
                    {f"pass@{k}": standardized_tasks[task][k] for k in PASS_KS}
                    if standardized_tasks is not None
                    else None
                ),
                **{
                    label: {
                        f"pass@{k}": scores[task][k]
                        for k in PASS_KS
                    }
                    for label, (_row, scores) in group_policies.items()
                },
                "supervised_window_standardized": (
                    {
                        f"pass@{k}": supervised_window_tasks[task][k]
                        for k in PASS_KS
                    }
                    if supervised_window_tasks is not None
                    else None
                ),
                "supervised_window_sticky_standardized": (
                    {
                        f"pass@{k}": supervised_window_sticky_tasks[task][k]
                        for k in PASS_KS
                    }
                    if supervised_window_sticky_tasks is not None
                    else None
                ),
                "supervised_window_group_warmup_standardized": (
                    {
                        f"pass@{k}": supervised_window_group_tasks[task][k]
                        for k in PASS_KS
                    }
                    if supervised_window_group_tasks is not None
                    else None
                ),
                "supervised_window_soft_standardized": (
                    {
                        f"pass@{k}": supervised_window_soft_tasks[task][k]
                        for k in PASS_KS
                    }
                    if supervised_window_soft_tasks is not None
                    else None
                ),
                "fixed_ensemble": (
                    {f"pass@{k}": fixed_ensemble_tasks[task][k] for k in PASS_KS}
                    if fixed_ensemble_tasks is not None
                    else None
                ),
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
            "pair_routes": dict(enumerate(route_names)),
        },
        "learned_step_router": learned,
        "capacity_learned_step_router": capacity_row,
        "centered_learned_step_router": centered_row,
        "standardized_learned_step_router": standardized_row,
        **{
            f"{label}_step_router": row
            for label, (row, _scores) in group_policies.items()
        },
        "supervised_window_standardized_step_router": supervised_window_row,
        "supervised_window_sticky_standardized_step_router": (
            supervised_window_sticky_row
        ),
        "supervised_window_group_warmup_standardized_step_router": (
            supervised_window_group_row
        ),
        "supervised_window_soft_standardized_step_router": (
            supervised_window_soft_row
        ),
        "coherent_fixed_route_ensemble": fixed_ensemble_row,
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
    policy_rows = [("Learned step router", learned)]
    if capacity_row is not None:
        policy_rows.append(("Capacity-learned steps", capacity_row))
    if centered_row is not None:
        policy_rows.append(("Centered learned steps", centered_row))
    if standardized_row is not None:
        policy_rows.append(("Standardized learned steps", standardized_row))
    group_policy_names = {
        "group_learned": "Task-coherent learned steps",
        "group_capacity": "Task-coherent capacity steps",
        "group_centered": "Task-coherent centered steps",
        "group_standardized": "Task-coherent standardized steps",
    }
    for label, display_name in group_policy_names.items():
        if label in group_policies:
            policy_rows.append((display_name, group_policies[label][0]))
    if supervised_window_row is not None:
        policy_rows.append(
            ("Supervised-window standardized", supervised_window_row)
        )
    if supervised_window_sticky_row is not None:
        policy_rows.append(
            (
                "Sticky supervised-window standardized",
                supervised_window_sticky_row,
            )
        )
    if supervised_window_group_row is not None:
        policy_rows.append(
            (
                "Group-warmup supervised-window standardized",
                supervised_window_group_row,
            )
        )
    if supervised_window_soft_row is not None:
        policy_rows.append(
            (
                "Soft supervised-window standardized",
                supervised_window_soft_row,
            )
        )
    if fixed_ensemble_row is not None:
        policy_rows.append(("Coherent fixed-route ensemble", fixed_ensemble_row))
    policy_rows.append(("Balanced random steps", random_row))
    for label, row in policy_rows:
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
            "## Fixed-route diagnostic oracle",
            "",
            "| Oracle | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 |",
            "|---|---:|---:|---:|---:|---:|",
            "| Best fixed route per task | "
            + " | ".join(fmt(oracle[f"pass@{k}"], count) for k in PASS_KS)
            + " |",
            "",
            "This oracle uses hidden evaluation labels and is not deployable.",
            "",
            "## Unique pass@32 solves",
            "",
        ]
    )
    for route, pair in enumerate(route_names):
        tasks = unique_tasks[str(route)]
        lines.append(f"- {pair}: {', '.join(tasks) if tasks else 'none'}")
    lines.append("")
    atomic_write(args.root / "summary.md", "\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
