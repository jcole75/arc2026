#!/usr/bin/env python3
"""Independently score and protocol-audit a cheap-first fallback gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stage_completed(stage: dict[str, Any]) -> bool:
    model = stage.get("model_result") or {}
    events = int(model.get("events", 0))
    intentional = bool(
        model.get("stopped_after_artifact")
        or model.get("stopped_after_step_cap")
        or model.get("stopped_after_unmodified_step_cap")
    )
    return events >= 1 and (
        int(model.get("returncode", 1)) == 0
        or (intentional and not bool(model.get("timed_out")))
        or bool(model.get("timed_out"))
    )


def stable_pair_order(task: dict[str, Any]) -> list[int]:
    def size(index: int) -> tuple[int, int]:
        encoded = json.dumps(
            task["train"][index], separators=(",", ":"), sort_keys=True
        ).encode()
        return len(encoded), index

    return sorted(range(len(task["train"])), key=size)


def score(
    rows: list[dict[str, Any]], task_ids: list[str], solutions: dict[str, Any]
) -> dict[str, Any]:
    points = 0.0
    hits = 0
    queries = 0
    exact: list[str] = []
    for task_id in task_ids:
        row = next(item for item in rows if item["task_id"] == task_id)
        candidates = row.get("candidates") or []
        gold = solutions[task_id]
        matched = [
            index < len(candidates) and candidates[index] == target
            for index, target in enumerate(gold)
        ]
        task_hits = sum(matched)
        points += task_hits / len(gold)
        hits += task_hits
        queries += len(gold)
        if task_hits == len(gold):
            exact.append(task_id)
    seconds = sum(float(row["seconds"]) for row in rows)
    usage_keys = ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens", "steps")
    return {
        "official_top1_points": points,
        "official_top2_points": points,
        "exact_tasks": len(exact),
        "exact_task_ids": exact,
        "query_hits": hits,
        "query_count": queries,
        "task_seconds_sum": seconds,
        "points_per_task_hour": points / (seconds / 3600) if seconds else 0.0,
        "cheap_accepts": sum(bool(row["cheap_training_ok"]) for row in rows),
        "fallback_tasks": sum(bool(row["fallback_used"]) for row in rows),
        "usage": {
            key: sum(
                int((((stage.get("model_result") or {}).get("usage") or {}).get(key)) or 0)
                for row in rows
                for stage in row["stages"]
            )
            for key in usage_keys
        },
    }


def same_number(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    summary = load_json(root / "summary.json")
    rows = load_jsonl(root / "generation_attempts.jsonl")
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    task_ids = list(summary["task_ids"])
    errors: list[str] = []
    if summary.get("status") != "COMPLETE":
        errors.append("summary is not COMPLETE")
    if len(rows) != len(task_ids):
        errors.append(f"expected {len(task_ids)} rows, found {len(rows)}")
    if {row.get("task_id") for row in rows} != set(task_ids):
        errors.append("row task IDs do not match plan")
    forbidden = {"gold", "correct", "top1_correct", "top2_correct", "offline_query_exact"}
    for row in rows:
        overlap = forbidden.intersection(row)
        if overlap:
            errors.append(f"{row.get('task_id')} generation row contains {sorted(overlap)}")
        expected_reveal = stable_pair_order(challenges[row["task_id"]])[:2]
        if row.get("initial_revealed_indices") != expected_reveal:
            errors.append(f"{row['task_id']} did not reveal the two smallest pairs")
        cheap_ok = bool(row.get("cheap_training_ok"))
        fallback_needed = not cheap_ok
        fallback = bool(row.get("fallback_used"))
        cheap_only = bool(row.get("cheap_only"))
        if bool(row.get("fallback_needed")) != fallback_needed:
            errors.append(f"{row['task_id']} fallback-needed marker mismatch")
        if fallback != (fallback_needed and not cheap_only):
            errors.append(f"{row['task_id']} fallback routing contradicts policy")
        expected_stages = 2 if fallback else 1
        if len(row.get("stages") or []) != expected_stages:
            errors.append(f"{row['task_id']} has wrong stage count")
        if bool(row.get("fallback_stage_present")) != fallback:
            errors.append(f"{row['task_id']} fallback marker mismatch")
        for index, stage in enumerate(row.get("stages") or []):
            if not stage_completed(stage):
                errors.append(f"{row['task_id']} stage {index} lacks valid model events")

    recomputed = score(rows, task_ids, solutions)
    reported = summary["arm"]
    for field in (
        "official_top1_points",
        "official_top2_points",
        "task_seconds_sum",
        "points_per_task_hour",
    ):
        if not same_number(recomputed[field], reported[field]):
            errors.append(f"{field} mismatch: {recomputed[field]} != {reported[field]}")
    for field in (
        "exact_tasks",
        "exact_task_ids",
        "query_hits",
        "query_count",
        "cheap_accepts",
        "fallback_tasks",
        "usage",
    ):
        if recomputed[field] != reported[field]:
            errors.append(f"{field} mismatch: {recomputed[field]} != {reported[field]}")

    control = summary["historical_control"]
    evaluated = not bool(summary["settings"].get("cheap_only_configuration_smoke"))
    promotion = {
        "evaluated": evaluated,
        "no_official_loss": recomputed["official_top2_points"]
        >= control["official_top2_points"],
        "higher_points_per_task_hour": recomputed["points_per_task_hour"]
        > control["official_top2_points"] / (control["task_seconds_sum"] / 3600),
        "at_least_one_cheap_accept": recomputed["cheap_accepts"] >= 1,
        "zero_generation_label_access": (
            summary.get("generation_used_test_labels") is False
            and summary.get("solution_path_opened_during_generation") is False
        ),
    }
    promotion["passed"] = (
        all(value for key, value in promotion.items() if key != "evaluated")
        if evaluated
        else None
    )
    if summary.get("promotion") != promotion:
        errors.append("promotion decision mismatch")

    audit = {
        "format_version": "arc2-opencode-cheap-first-fallback-independent-audit-v1",
        "status": "PASS" if not errors else "FAIL",
        "protocol_clean": not errors,
        "errors": errors,
        "task_ids": task_ids,
        "recomputed": recomputed,
        "promotion": promotion,
        "inputs": {
            "summary_sha256": sha256_file(root / "summary.json"),
            "generation_attempts_sha256": sha256_file(root / "generation_attempts.jsonl"),
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
        },
    }
    args.output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
