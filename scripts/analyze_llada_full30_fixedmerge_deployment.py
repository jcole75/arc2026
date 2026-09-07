#!/usr/bin/env python3
"""Audit a fixed Qwen/LLaDA policy over disjoint LLaDA panel archives.

This is an offline, label-aware scorer.  Generation and the merge policy are
already frozen before this script reads solutions.  It fails closed unless the
input panels are disjoint, collectively cover the production full-30 panel,
and each archive carries label-safety and immutable-audit evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


COMMON_CHECKPOINTS = (0, 16, 64)
FIXED_POLICY = "production_1_llada_1"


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
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve_run_root(archive: Path) -> Path:
    run_root = archive / "run"
    return run_root if run_root.is_dir() else archive


def score_submission(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    query_hits_top1 = 0
    query_hits_top2 = 0
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise ValueError(f"query-count drift for {task_id}")
        top1 = [row["attempt_1"] == target for row, target in zip(predicted, gold, strict=True)]
        top2 = [first or row["attempt_2"] == target for row, target, first in zip(predicted, gold, top1, strict=True)]
        if all(top1):
            exact_top1.append(task_id)
        if all(top2):
            exact_top2.append(task_id)
        query_hits_top1 += sum(top1)
        query_hits_top2 += sum(top2)
        tasks.append(
            {
                "task_id": task_id,
                "query_count": len(gold),
                "query_hits_top1": sum(top1),
                "query_hits_top2": sum(top2),
                "top1_points": sum(top1) / len(gold),
                "top2_points": sum(top2) / len(gold),
            }
        )
    return {
        "official_top1_points": sum(row["top1_points"] for row in tasks),
        "official_top2_points": sum(row["top2_points"] for row in tasks),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "query_hits_top1": query_hits_top1,
        "query_hits_top2": query_hits_top2,
        "query_count": sum(row["query_count"] for row in tasks),
        "tasks": tasks,
    }


def production_submission(production_root: Path, task_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        path = production_root / task_id / "submission.json"
        value = load(path)
        output[task_id] = value[task_id]
    return output


def parse_run_argument(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("--run must be LABEL=PATH")
    return label, Path(raw_path).resolve()


def audit_run(label: str, archive: Path) -> dict[str, Any]:
    run_root = resolve_run_root(archive)
    audit_marker = archive / "AUDIT_COMPLETE"
    sums = archive / "SHA256SUMS"
    if not audit_marker.is_file() or not sums.is_file():
        raise ValueError(f"{label}: immutable audit evidence is incomplete")
    plan_path = run_root / "plan.json"
    protocol_path = run_root / "protocol.json"
    run_path = run_root / "run.json"
    for path in (plan_path, protocol_path, run_path):
        if not path.is_file():
            raise ValueError(f"{label}: missing {path.name}")
    plan = load(plan_path)
    protocol = load(protocol_path)
    run = load(run_path)
    label_safe = (
        run.get("query_labels_used_for_training") is False
        and protocol.get("solution_file_argument_supported") is False
        and protocol.get("test_outputs_used_for_training") is False
        and protocol.get("test_outputs_used_for_generation") is False
    )
    if not label_safe:
        raise ValueError(f"{label}: label-safety contract failed")
    task_ids = [str(task_id) for task_id in plan["panel"]["task_ids"]]
    task_reports = {str(row["task_id"]): row for row in run["task_reports"]}
    if sorted(task_reports) != sorted(task_ids):
        raise ValueError(f"{label}: task report coverage mismatch")
    checkpoint_seconds: dict[str, dict[str, float]] = {}
    task_checkpoint_seconds: dict[str, dict[str, float]] = {}
    timing_methods: dict[str, str] = {}

    def inference_seconds(row: dict[str, Any]) -> float:
        if "wall_seconds" in row:
            return float(row["wall_seconds"])
        return sum(
            float(batch["duration_seconds"]) for query in row["inference"]["queries"] for batch in query["batches"]
        )

    def elapsed_seconds(task_id: str, row: dict[str, Any]) -> float:
        if "task_elapsed_seconds" in row:
            timing_methods[task_id] = "exact_checkpoint_elapsed"
            return float(row["task_elapsed_seconds"])
        timing_methods[task_id] = "conservative_full_task_wall"
        return float(task_reports[task_id]["wall_seconds"])

    for step in COMMON_CHECKPOINTS:
        rows = [
            next(checkpoint for checkpoint in task_reports[task_id]["checkpoints"] if int(checkpoint["step"]) == step)
            for task_id in task_ids
        ]
        checkpoint_seconds[str(step)] = {
            "inference_wall_seconds_sum": sum(inference_seconds(row) for row in rows),
            "task_elapsed_seconds_sum": sum(
                elapsed_seconds(task_id, row) for task_id, row in zip(task_ids, rows, strict=True)
            ),
            "task_elapsed_seconds_max": max(
                elapsed_seconds(task_id, row) for task_id, row in zip(task_ids, rows, strict=True)
            ),
        }
        task_checkpoint_seconds[str(step)] = {
            task_id: elapsed_seconds(
                task_id,
                next(
                    checkpoint for checkpoint in task_reports[task_id]["checkpoints"] if int(checkpoint["step"]) == step
                ),
            )
            for task_id in task_ids
        }
    return {
        "label": label,
        "archive": str(archive),
        "archive_sha256sums_sha256": sha256(sums),
        "run_root": run_root,
        "task_ids": task_ids,
        "run_wall_seconds": float(run["wall_seconds"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
        "checkpoint_seconds": checkpoint_seconds,
        "task_checkpoint_seconds": task_checkpoint_seconds,
        "task_timing_methods": timing_methods,
    }


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_run_argument, required=True)
    parser.add_argument("--production-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    solutions = load(args.solutions)
    audited = [audit_run(label, path) for label, path in args.run]
    seen: dict[str, str] = {}
    for item in audited:
        for task_id in item["task_ids"]:
            if task_id in seen:
                raise ValueError(f"task {task_id} appears in both {seen[task_id]} and {item['label']}")
            seen[task_id] = item["label"]

    production_task_ids = sorted(
        path.parent.name for path in args.production_root.glob("*/submission.json") if path.is_file()
    )
    task_ids = sorted(seen)
    if task_ids != production_task_ids:
        missing = sorted(set(production_task_ids).difference(task_ids))
        extra = sorted(set(task_ids).difference(production_task_ids))
        raise ValueError(f"full-panel coverage mismatch: missing={missing}, extra={extra}")
    if len(task_ids) != 30:
        raise ValueError(f"expected 30 tasks, found {len(task_ids)}")
    if not set(task_ids).issubset(solutions):
        raise ValueError("solutions do not contain the exact full-30 panel")

    production = production_submission(args.production_root, task_ids)
    baseline = score_submission(production, solutions, task_ids)
    report: dict[str, Any] = {
        "format_version": 1,
        "protocol": "llada-disjoint-full30-fixedmerge-deployment-audit-v1",
        "panel_is_unbiased": False,
        "panel_role": "development-only deployment and complementarity accounting",
        "query_labels_used_for_generation": False,
        "query_labels_used_for_policy_selection": False,
        "query_labels_used_by_offline_scorer": True,
        "fixed_policy": FIXED_POLICY,
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(solutions[task_id]) for task_id in task_ids),
        "production_root": str(args.production_root.resolve()),
        "production_top2_baseline": baseline,
        "panels": [{key: value for key, value in item.items() if key != "run_root"} for item in audited],
        "checkpoints": {},
    }

    for step in COMMON_CHECKPOINTS:
        llada: dict[str, list[dict[str, Any]]] = {}
        source_hashes: dict[str, str] = {}
        for item in audited:
            path = item["run_root"] / f"submission_step_{step}.json"
            value = load(path)
            if sorted(value) != sorted(item["task_ids"]):
                raise ValueError(f"{item['label']}: incomplete step-{step} submission")
            overlap = set(llada).intersection(value)
            if overlap:
                raise ValueError(f"duplicate step-{step} task predictions: {sorted(overlap)}")
            llada.update(value)
            source_hashes[item["label"]] = sha256(path)
        if sorted(llada) != task_ids:
            raise ValueError(f"step-{step} does not cover full-30")
        task_seconds = {
            task_id: float(item["task_checkpoint_seconds"][str(step)][task_id])
            for item in audited
            for task_id in item["task_ids"]
        }
        if sorted(task_seconds) != task_ids:
            raise ValueError(f"step-{step} timing does not cover full-30")

        merged: dict[str, list[dict[str, Any]]] = {}
        gained: list[str] = []
        lost: list[str] = []
        for task_id in task_ids:
            merged_rows: list[dict[str, Any]] = []
            for index, (primary_row, llada_row, target) in enumerate(
                zip(production[task_id], llada[task_id], solutions[task_id], strict=True)
            ):
                merged_row = {
                    "attempt_1": primary_row["attempt_1"],
                    "attempt_2": llada_row["attempt_1"],
                }
                primary_hit = primary_row["attempt_1"] == target or primary_row["attempt_2"] == target
                merged_hit = merged_row["attempt_1"] == target or merged_row["attempt_2"] == target
                query_key = f"{task_id}_{index}"
                if merged_hit and not primary_hit:
                    gained.append(query_key)
                if primary_hit and not merged_hit:
                    lost.append(query_key)
                merged_rows.append(merged_row)
            merged[task_id] = merged_rows

        merged_path = args.output_dir / f"submission_step_{step}_{FIXED_POLICY}.json"
        atomic_json(merged_path, merged)
        score = score_submission(merged, solutions, task_ids)
        for row in score["tasks"]:
            row["seconds"] = task_seconds[row["task_id"]]
            row["strict_admitted"] = True
        raw_llada = score_submission(llada, solutions, task_ids)
        for row in raw_llada["tasks"]:
            row["seconds"] = task_seconds[row["task_id"]]
            row["strict_admitted"] = True
        raw_schedule_path = args.output_dir / f"raw_llada_step_{step}_schedule.json"
        atomic_json(
            raw_schedule_path,
            {
                **raw_llada,
                "task_count": len(task_ids),
                "checkpoint": step,
                "protocol": "llada-full30-observed-task-time-schedule-v1",
                "panel_is_unbiased": False,
            },
        )
        score.update(
            {
                "submission_path": str(merged_path.resolve()),
                "submission_sha256": sha256(merged_path),
                "llada_source_sha256": source_hashes,
                "net_official_delta_vs_production_top2": (
                    score["official_top2_points"] - baseline["official_top2_points"]
                ),
                "gained_query_keys_vs_production_top2": gained,
                "lost_query_keys_vs_production_top2": lost,
                "zero_lost_queries": not lost,
                "raw_llada": raw_llada,
                "raw_llada_schedule_path": str(raw_schedule_path.resolve()),
                "raw_llada_schedule_sha256": sha256(raw_schedule_path),
            }
        )
        report["checkpoints"][str(step)] = score

    step64 = report["checkpoints"]["64"]
    report["deployment_gate"] = {
        "approved": bool(step64["zero_lost_queries"] and step64["net_official_delta_vs_production_top2"] > 0),
        "requires_actual_l4_gpu_before_submission": False,
        "reason": (
            "positive additive fixed-policy coverage with zero losses"
            if step64["zero_lost_queries"] and step64["net_official_delta_vs_production_top2"] > 0
            else "fixed policy did not provide positive lossless full-30 coverage"
        ),
        "timing_caveat": (
            "panel runs span RTX3090 and GH200; do not infer Kaggle-L4 wall time "
            "without an explicitly documented scaling bound"
        ),
    }
    report_path = args.output_dir / "full30_fixedmerge_deployment_report.json"
    atomic_json(report_path, report)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
