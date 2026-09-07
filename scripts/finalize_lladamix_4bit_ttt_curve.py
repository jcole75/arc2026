#!/usr/bin/env python3
"""Independently score, audit, and seal a public 4-bit LLaDA TTT curve."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from finalize_local_lladamix_4bit_gate import _independent_score


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _paired_submission(
    baseline: dict[str, Any], adapted: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
    paired: dict[str, Any] = {}
    for task_id in task_ids:
        if len(baseline[task_id]) != len(adapted[task_id]):
            raise ValueError(f"query-count drift for {task_id}")
        paired[task_id] = []
        for base_row, adapted_row in zip(baseline[task_id], adapted[task_id], strict=True):
            paired[task_id].append(
                {
                    "attempt_1": base_row["attempt_1"],
                    "attempt_2": adapted_row["attempt_1"],
                }
            )
    return paired


def _row_top2(row: dict[str, Any], gold: Any) -> bool:
    return row.get("attempt_1") == gold or row.get("attempt_2") == gold


def _union_score(
    candidate: dict[str, Any],
    production_root: Path,
    solutions: dict[str, Any],
    task_ids: list[str],
) -> dict[str, Any]:
    production_points = 0.0
    candidate_points = 0.0
    union_points = 0.0
    production_hits_total = 0
    candidate_hits_total = 0
    union_hits_total = 0
    new_exact: list[str] = []
    unique_hits: list[str] = []
    rows = []
    for task_id in task_ids:
        production = _load(production_root / task_id / "submission.json")[task_id]
        predicted = candidate[task_id]
        gold_rows = solutions[task_id]
        if len(production) != len(predicted) or len(predicted) != len(gold_rows):
            raise ValueError(f"query-count drift for {task_id}")
        production_hits = []
        candidate_hits = []
        union_hits = []
        for index, (primary_row, candidate_row, gold) in enumerate(
            zip(production, predicted, gold_rows, strict=True)
        ):
            primary_hit = _row_top2(primary_row, gold)
            candidate_hit = _row_top2(candidate_row, gold)
            production_hits.append(primary_hit)
            candidate_hits.append(candidate_hit)
            union_hits.append(primary_hit or candidate_hit)
            if candidate_hit and not primary_hit:
                unique_hits.append(f"{task_id}_{index}")
        count = len(gold_rows)
        primary_task_points = sum(production_hits) / count
        candidate_task_points = sum(candidate_hits) / count
        union_task_points = sum(union_hits) / count
        production_points += primary_task_points
        candidate_points += candidate_task_points
        union_points += union_task_points
        production_hits_total += sum(production_hits)
        candidate_hits_total += sum(candidate_hits)
        union_hits_total += sum(union_hits)
        if all(union_hits) and not all(production_hits):
            new_exact.append(task_id)
        rows.append(
            {
                "task_id": task_id,
                "production_top2_points": primary_task_points,
                "candidate_top2_points": candidate_task_points,
                "union_points": union_task_points,
                "union_delta": union_task_points - primary_task_points,
            }
        )
    return {
        "production_top2_points": production_points,
        "candidate_top2_points": candidate_points,
        "candidate_bank_union_points": union_points,
        "official_union_delta": union_points - production_points,
        "production_query_hits": production_hits_total,
        "candidate_query_hits": candidate_hits_total,
        "candidate_bank_union_query_hits": union_hits_total,
        "new_union_exact_tasks": new_exact,
        "unique_candidate_hit_keys": unique_hits,
        "candidate_bank_is_oracle_upper_bound": True,
        "tasks": rows,
    }


def _seconds_to_checkpoint(run: dict[str, Any], step: int) -> float:
    seconds = 0.0
    for task in run["task_reports"]:
        match = [row for row in task["checkpoints"] if int(row["step"]) == step]
        if len(match) != 1:
            raise ValueError(f"missing timing for {task['task_id']} step {step}")
        seconds += float(match[0]["task_elapsed_seconds"])
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--llada-runner", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--production-root", type=Path, required=True)
    args = parser.parse_args()

    run_root = args.root / "run"
    if not (args.root / "COMPLETE").is_file() or not (run_root / "COMPLETE").is_file():
        raise SystemExit("TTT run is not complete")
    plan = _load(args.plan)
    protocol = _load(run_root / "protocol.json")
    run = _load(run_root / "run.json")
    solutions = _load(args.solutions)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    checkpoints = [int(value) for value in plan["ttt"]["evaluation_checkpoints"]]

    raw_scores: dict[str, Any] = {}
    paired_scores: dict[str, Any] = {}
    raw_unions: dict[str, Any] = {}
    paired_unions: dict[str, Any] = {}
    submissions = {
        str(step): _load(run_root / f"submission_step_{step}.json") for step in checkpoints
    }
    baseline = submissions[str(checkpoints[0])]
    for step in checkpoints:
        key = str(step)
        raw_scores[key] = _independent_score(submissions[key], solutions, task_ids)
        raw_unions[key] = _union_score(
            submissions[key], args.production_root, solutions, task_ids
        )
        if step == checkpoints[0]:
            continue
        paired = _paired_submission(baseline, submissions[key], task_ids)
        _atomic_json(run_root / f"submission_paired_step0_step{step}.json", paired)
        paired_scores[key] = _independent_score(paired, solutions, task_ids)
        paired_unions[key] = _union_score(paired, args.production_root, solutions, task_ids)
        _atomic_json(run_root / f"independent_score_paired_step0_step{step}.json", paired_scores[key])
        _atomic_json(run_root / f"production_union_paired_step0_step{step}.json", paired_unions[key])
    for step in checkpoints:
        key = str(step)
        _atomic_json(run_root / f"independent_score_step_{step}.json", raw_scores[key])
        _atomic_json(run_root / f"production_union_step_{step}.json", raw_unions[key])

    finite_training = all(
        math.isfinite(float(row[metric]))
        for task in run["task_reports"]
        for row in task["training"]
        for metric in ("loss", "masked_token_accuracy")
    )
    hashes = {
        "plan_sha256": _sha256(args.plan),
        "challenges_sha256": _sha256(args.challenges),
        "solutions_sha256": _sha256(args.solutions),
        "runner_sha256": _sha256(args.runner),
        "llada_runner_sha256": _sha256(args.llada_runner),
        "launcher_sha256": _sha256(args.launcher),
    }
    expected_model_hashes = {
        key: plan["model"][key]
        for key in (
            "model_safetensors_sha256",
            "config_json_sha256",
            "wrapper_modeling_sha256",
            "wrapper_configuration_sha256",
        )
    }
    hash_clean = (
        protocol.get("plan_sha256") == hashes["plan_sha256"]
        and protocol.get("challenges_sha256") == hashes["challenges_sha256"]
        and protocol.get("runtime_versions") == plan["runtime"]["package_versions"]
        and protocol.get("model_hashes") == expected_model_hashes
        and hashes["runner_sha256"] == plan["runtime"]["runner_sha256"]
        and hashes["llada_runner_sha256"] == plan["runtime"]["llada_runner_sha256"]
    )
    label_safe = (
        protocol.get("solution_file_argument_supported") is False
        and protocol.get("test_outputs_used_for_training") is False
        and protocol.get("test_outputs_used_for_generation") is False
        and run.get("query_labels_used_for_training") is False
        and run.get("initial_adapter") is None
    )
    baseline_score = raw_scores[str(checkpoints[0])]
    candidate_steps = checkpoints[1:]
    best_step = max(
        candidate_steps,
        key=lambda step: (
            paired_unions[str(step)]["official_union_delta"],
            paired_scores[str(step)]["official_top2_points"],
            paired_scores[str(step)]["query_hits_top2"],
            -step,
        ),
    )
    best_key = str(best_step)
    selected_seconds = _seconds_to_checkpoint(run, best_step)
    paired_gain = (
        paired_scores[best_key]["official_top2_points"]
        - baseline_score["official_top2_points"]
    )
    additive_gain = paired_unions[best_key]["official_union_delta"]
    memory_pass = int(run["cuda_peak_reserved_bytes"]) <= 24_696_061_952
    research_promote = bool(
        label_safe and hash_clean and finite_training and memory_pass and paired_gain > 0
    )
    deployment_promote = bool(research_promote and additive_gain > 0)
    audit = {
        "status": "AUDITED",
        "panel_is_unbiased": False,
        "panel_role": plan["panel"]["role"],
        "label_safe": label_safe,
        "hash_clean": hash_clean,
        "finite_training_metrics": finite_training,
        "checkpoints": checkpoints,
        "raw_scores": raw_scores,
        "paired_scores": paired_scores,
        "raw_production_unions": raw_unions,
        "paired_production_unions": paired_unions,
        "best_paired_step": best_step,
        "best_paired_official_gain_over_step0": paired_gain,
        "best_additive_union_gain": additive_gain,
        "selected_policy_seconds_sum": selected_seconds,
        "selected_policy_points_per_hour": (
            paired_scores[best_key]["official_top2_points"] * 3600.0 / selected_seconds
        ),
        "selected_policy_additive_points_per_hour": additive_gain * 3600.0 / selected_seconds,
        "run_wall_seconds": float(run["wall_seconds"]),
        "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
        "l4_memory_gate_pass": memory_pass,
        "research_promote": research_promote,
        "deployment_promote": deployment_promote,
        "hashes": hashes,
    }
    _atomic_json(args.root / "AUDIT.json", audit)
    files = sorted(
        path
        for path in args.root.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    lines = [f"{_sha256(path)}  {path.relative_to(args.root)}" for path in files]
    (args.root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.root / "AUDIT_COMPLETE").write_text(
        _sha256(args.root / "AUDIT.json") + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "best_step": best_step,
                "official_gain": paired_gain,
                "additive_gain": additive_gain,
                "deployment_promote": deployment_promote,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
