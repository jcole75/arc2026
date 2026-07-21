#!/usr/bin/env python3
"""Summarize forced-expert ARC evaluations and their diagnostic oracle."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 5, 10, 32)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _task_scores(queries: list[dict[str, Any]]) -> dict[str, dict[int, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in queries:
        grouped[query["task_name"]].append(query)
    scores: dict[str, dict[int, float]] = {}
    for task_name, task_queries in grouped.items():
        scores[task_name] = {
            k: sum(
                query["correct_rank"] is not None and query["correct_rank"] <= k
                for query in task_queries
            )
            / len(task_queries)
            for k in PASS_KS
        }
    return scores


def _fmt_fraction(value: float, denominator: int) -> str:
    numerator = round(value * denominator)
    if math.isclose(value, numerator / denominator, rel_tol=0.0, abs_tol=1e-10):
        return f"{numerator}/{denominator} ({100 * value:.1f}%)"
    return f"{100 * value:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--learned-metrics", type=Path, required=True)
    parser.add_argument("--learned-diagnostics", type=Path, required=True)
    parser.add_argument("--historical-learned-metrics", type=Path)
    parser.add_argument("--experts", type=int, default=7)
    args = parser.parse_args()

    learned_metrics_payload = _read_json(args.learned_metrics)
    learned_diagnostics = _read_json(args.learned_diagnostics)
    learned_metrics = learned_metrics_payload["metrics"]
    learned_tasks = _task_scores(learned_diagnostics["queries"])

    expert_rows: list[dict[str, Any]] = []
    expert_tasks: dict[int, dict[str, dict[int, float]]] = {}
    expert_queries: dict[int, list[dict[str, Any]]] = {}
    for expert in range(args.experts):
        result_dir = args.root / f"expert_{expert}" / "step_24000"
        metrics_payload = _read_json(result_dir / "metrics.json")
        diagnostics = _read_json(result_dir / "evaluators" / "ARC" / "candidate_diagnostics.json")
        metrics = metrics_payload["metrics"]
        expert_tasks[expert] = _task_scores(diagnostics["queries"])
        expert_queries[expert] = diagnostics["queries"]
        expert_rows.append(
            {
                "expert": expert,
                "pass@1": metrics["ARC/pass@1"],
                "pass@2": metrics["ARC/pass@2"],
                "pass@5": metrics["ARC/pass@5"],
                "pass@10": metrics["ARC/pass@10"],
                "pass@32": metrics["ARC/pass@32"],
                "dense_accuracy": metrics["all"]["accuracy"],
                "exact_accuracy": metrics["all"]["exact_accuracy"],
                "lm_loss": metrics["all"]["lm_loss"],
                "evaluation_seconds": metrics_payload["benchmark"]["evaluation_seconds"],
                "cuda_peak_allocated_gib": metrics_payload["benchmark"].get(
                    "cuda_peak_allocated_gib"
                ),
            }
        )

    task_names = sorted(learned_tasks)
    if not task_names:
        raise ValueError("Learned-router diagnostics contain no tasks")
    for expert, task_scores in expert_tasks.items():
        if set(task_scores) != set(task_names):
            raise ValueError(f"Expert {expert} diagnostics do not match learned-router tasks")

    oracle_fixed_expert_per_task = {
        f"pass@{k}": sum(
            max(expert_tasks[expert][task][k] for expert in expert_tasks)
            for task in task_names
        )
        / len(task_names)
        for k in PASS_KS
    }

    query_index: dict[int, dict[tuple[str, int], dict[str, Any]]] = {}
    for expert, queries in expert_queries.items():
        query_index[expert] = {
            (query["task_name"], query["query_index"]): query for query in queries
        }
    query_keys = sorted(query_index[0])
    oracle_any_expert_per_query = {}
    for k in PASS_KS:
        task_values: dict[str, list[float]] = defaultdict(list)
        for key in query_keys:
            solved = any(
                query_index[expert][key]["correct_rank"] is not None
                and query_index[expert][key]["correct_rank"] <= k
                for expert in expert_tasks
            )
            task_values[key[0]].append(float(solved))
        oracle_any_expert_per_query[f"pass@{k}"] = sum(
            sum(values) / len(values) for values in task_values.values()
        ) / len(task_values)

    task_details: list[dict[str, Any]] = []
    for task in task_names:
        detail: dict[str, Any] = {
            "task_name": task,
            "learned_router": {f"pass@{k}": learned_tasks[task][k] for k in PASS_KS},
            "solving_experts": {},
            "best_experts": {},
        }
        for k in PASS_KS:
            scores = {expert: expert_tasks[expert][task][k] for expert in expert_tasks}
            best = max(scores.values())
            detail["solving_experts"][f"pass@{k}"] = [
                expert for expert, score in scores.items() if score > 0
            ]
            detail["best_experts"][f"pass@{k}"] = [
                expert for expert, score in scores.items() if score == best
            ]
        task_details.append(detail)

    correct_sets = {
        expert: {
            task for task in task_names if expert_tasks[expert][task][32] > 0
        }
        for expert in expert_tasks
    }
    unique_pass32 = {
        str(expert): sorted(
            correct_sets[expert]
            - set().union(*(correct_sets[other] for other in expert_tasks if other != expert))
        )
        for expert in expert_tasks
    }

    learned_row = {
        "router": "learned",
        **{f"pass@{k}": learned_metrics[f"ARC/pass@{k}"] for k in PASS_KS},
        "dense_accuracy": learned_metrics["all"]["accuracy"],
        "exact_accuracy": learned_metrics["all"]["exact_accuracy"],
        "lm_loss": learned_metrics["all"]["lm_loss"],
        "evaluation_seconds": learned_metrics_payload["benchmark"]["evaluation_seconds"],
    }
    historical_learned_row = None
    if args.historical_learned_metrics is not None:
        historical_payload = _read_json(args.historical_learned_metrics)
        historical_metrics = historical_payload["metrics"]
        historical_learned_row = {
            "router": "learned_rng_shifted_historical",
            **{f"pass@{k}": historical_metrics[f"ARC/pass@{k}"] for k in PASS_KS},
            "dense_accuracy": historical_metrics["all"]["accuracy"],
            "exact_accuracy": historical_metrics["all"]["exact_accuracy"],
            "lm_loss": historical_metrics["all"]["lm_loss"],
            "evaluation_seconds": historical_payload["benchmark"]["evaluation_seconds"],
        }
    summary = {
        "format_version": 1,
        "protocol": {
            "checkpoint": learned_metrics_payload["checkpoint"],
            "checkpoint_step": learned_metrics_payload["step"],
            "airv_views": 32,
            "evaluation_batch_size": 256,
            "expert_count": args.experts,
        },
        "learned_router": learned_row,
        "historical_learned_router_rng_shifted": historical_learned_row,
        "forced_experts": expert_rows,
        "diagnostic_oracle_fixed_expert_per_task": oracle_fixed_expert_per_task,
        "diagnostic_oracle_any_expert_per_query": oracle_any_expert_per_query,
        "unique_pass32_tasks_by_expert": unique_pass32,
        "task_details": task_details,
        "caveat": (
            "Both oracle results use hidden evaluation labels and are diagnostic upper bounds, "
            "not deployable selectors. The fixed-expert-per-task oracle is the stricter result."
        ),
    }
    _atomic_write(args.root / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")

    lines = [
        "# R2LM forced-expert AIRV32 diagnostic",
        "",
        "All rows use the same EMA step-24000 checkpoint, 32 inference views, and evaluation batch 256.",
        "",
        "| Route | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | LM loss | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    learned_count = len(task_names)
    lines.append(
        "| Learned router (RNG-aligned) | "
        + " | ".join(_fmt_fraction(learned_row[f"pass@{k}"], learned_count) for k in PASS_KS)
        + f" | {learned_row['dense_accuracy']:.4f} | {learned_row['lm_loss']:.4f} | "
        + f"{learned_row['evaluation_seconds']:.1f} |"
    )
    if historical_learned_row is not None:
        lines.append(
            "| Learned router (historical RNG-shifted) | "
            + " | ".join(
                _fmt_fraction(historical_learned_row[f"pass@{k}"], learned_count)
                for k in PASS_KS
            )
            + f" | {historical_learned_row['dense_accuracy']:.4f} | "
            + f"{historical_learned_row['lm_loss']:.4f} | "
            + f"{historical_learned_row['evaluation_seconds']:.1f} |"
        )
    for row in expert_rows:
        lines.append(
            f"| Forced expert {row['expert']} | "
            + " | ".join(_fmt_fraction(row[f"pass@{k}"], learned_count) for k in PASS_KS)
            + f" | {row['dense_accuracy']:.4f} | {row['lm_loss']:.4f} | "
            + f"{row['evaluation_seconds']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic upper bounds",
            "",
            "| Oracle | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 |",
            "|---|---:|---:|---:|---:|---:|",
            "| Best fixed expert per task | "
            + " | ".join(
                _fmt_fraction(oracle_fixed_expert_per_task[f"pass@{k}"], learned_count)
                for k in PASS_KS
            )
            + " |",
            "| Any expert per query | "
            + " | ".join(
                _fmt_fraction(oracle_any_expert_per_query[f"pass@{k}"], learned_count)
                for k in PASS_KS
            )
            + " |",
            "",
            "These oracle rows use hidden evaluation labels. They measure available expert diversity; they are not valid deployment results.",
            "",
            "## Unique pass@32 solves",
            "",
        ]
    )
    for expert in range(args.experts):
        tasks = unique_pass32[str(expert)]
        lines.append(f"- Expert {expert}: {', '.join(tasks) if tasks else 'none'}")
    lines.append("")
    _atomic_write(args.root / "summary.md", "\n".join(lines))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
