#!/usr/bin/env python3
"""Materialize and score fixed two-attempt Qwen/LLaDA merge policies.

This scorer is deliberately separate from generation.  It may read visible
solutions, but the fixed merge policies may use only candidate positions, not
query labels or correctness signals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


POLICIES = {
    "production_1_llada_1": (("production", "attempt_1"), ("llada", "attempt_1")),
    "production_1_llada_2": (("production", "attempt_1"), ("llada", "attempt_2")),
    "production_2_llada_1": (("production", "attempt_2"), ("llada", "attempt_1")),
    "llada_1_llada_2": (("llada", "attempt_1"), ("llada", "attempt_2")),
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def candidate(row: dict[str, Any], source: tuple[str, str], llada_row: dict[str, Any]) -> Any:
    origin, attempt = source
    return (row if origin == "production" else llada_row)[attempt]


def score_submission(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    task_rows = []
    exact_top1 = []
    exact_top2 = []
    total_top1 = 0
    total_top2 = 0
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise ValueError(f"query-count drift for {task_id}")
        top1_hits = [row["attempt_1"] == target for row, target in zip(predicted, gold, strict=True)]
        top2_hits = [
            first or row["attempt_2"] == target
            for row, target, first in zip(predicted, gold, top1_hits, strict=True)
        ]
        top1_points = sum(top1_hits) / len(gold)
        top2_points = sum(top2_hits) / len(gold)
        total_top1 += sum(top1_hits)
        total_top2 += sum(top2_hits)
        if all(top1_hits):
            exact_top1.append(task_id)
        if all(top2_hits):
            exact_top2.append(task_id)
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "top1_points": top1_points,
                "top2_points": top2_points,
                "query_hits_top1": sum(top1_hits),
                "query_hits_top2": sum(top2_hits),
            }
        )
    return {
        "official_top1_points": sum(row["top1_points"] for row in task_rows),
        "official_top2_points": sum(row["top2_points"] for row in task_rows),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "query_hits_top1": total_top1,
        "query_hits_top2": total_top2,
        "query_count": sum(row["query_count"] for row in task_rows),
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llada-run", type=Path, required=True)
    parser.add_argument("--production-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    solutions = load(args.solutions)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    checkpoints = [int(value) for value in plan["ttt"]["evaluation_checkpoints"]]
    production: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        production[task_id] = load(args.production_root / task_id / "submission.json")[task_id]
    baseline = score_submission(production, solutions, task_ids)

    report: dict[str, Any] = {
        "format_version": 1,
        "protocol": "fixed-two-attempt-qwen-llada-merge-audit-v1",
        "panel_is_unbiased": False,
        "query_labels_used_for_generation": False,
        "query_labels_used_for_policy_selection": False,
        "query_labels_used_by_offline_scorer": True,
        "task_ids": task_ids,
        "production_root": str(args.production_root),
        "production_top2_baseline": baseline,
        "checkpoints": {},
    }
    for step in checkpoints:
        llada_path = args.llada_run / f"submission_step_{step}.json"
        llada = load(llada_path)
        if sorted(llada) != sorted(task_ids):
            raise ValueError(f"incomplete LLaDA submission at step {step}")
        step_report: dict[str, Any] = {
            "llada_submission_sha256": sha256(llada_path),
            "policies": {},
        }
        for policy, (first_source, second_source) in POLICIES.items():
            merged = {}
            gained_keys = []
            lost_keys = []
            for task_id in task_ids:
                rows = []
                gold_rows = solutions[task_id]
                for index, (primary_row, llada_row, gold) in enumerate(
                    zip(production[task_id], llada[task_id], gold_rows, strict=True)
                ):
                    merged_row = {
                        "attempt_1": candidate(primary_row, first_source, llada_row),
                        "attempt_2": candidate(primary_row, second_source, llada_row),
                    }
                    primary_hit = primary_row["attempt_1"] == gold or primary_row["attempt_2"] == gold
                    merged_hit = merged_row["attempt_1"] == gold or merged_row["attempt_2"] == gold
                    key = f"{task_id}_{index}"
                    if merged_hit and not primary_hit:
                        gained_keys.append(key)
                    if primary_hit and not merged_hit:
                        lost_keys.append(key)
                    rows.append(merged_row)
                merged[task_id] = rows
            merged_path = args.output_dir / f"submission_step_{step}_{policy}.json"
            atomic_json(merged_path, merged)
            scored = score_submission(merged, solutions, task_ids)
            scored.update(
                {
                    "submission_path": str(merged_path),
                    "submission_sha256": sha256(merged_path),
                    "net_official_delta_vs_production_top2": scored["official_top2_points"]
                    - baseline["official_top2_points"],
                    "gained_query_keys_vs_production_top2": gained_keys,
                    "lost_query_keys_vs_production_top2": lost_keys,
                }
            )
            step_report["policies"][policy] = scored
        report["checkpoints"][str(step)] = step_report

    report_path = args.output_dir / "two_attempt_merge_report.json"
    atomic_json(report_path, report)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
