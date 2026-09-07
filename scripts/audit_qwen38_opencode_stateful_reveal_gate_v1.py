#!/usr/bin/env python3
"""Independently score and protocol-audit a terminal OpenCode reveal gate."""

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


def stage_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    if row["arm"] == "full_context":
        return [row["stage"]]
    return [item["stage"] for item in row["rounds"]]


def model_stage_succeeded(model: dict[str, Any]) -> bool:
    intentional_stop = bool(
        model.get("stopped_after_artifact")
        or model.get("stopped_after_step_cap")
        or model.get("stopped_after_unmodified_step_cap")
    )
    return (
        int(model.get("events", 0)) >= 1
        and (
            int(model.get("returncode", 1)) == 0
            or (intentional_stop and not bool(model.get("timed_out")))
        )
    )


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
        task_hits = sum(
            index < len(candidates) and candidates[index] == target
            for index, target in enumerate(gold)
        )
        points += task_hits / len(gold)
        hits += task_hits
        queries += len(gold)
        if task_hits == len(gold):
            exact.append(task_id)
    seconds = sum(float(row["seconds"]) for row in rows)
    usages = []
    for row in rows:
        usages.append(
            {
                key: sum(
                    int(
                        (((stage.get("model_result") or {}).get("usage") or {}).get(key))
                        or 0
                    )
                    for stage in stage_rows(row)
                )
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "reasoning_tokens",
                    "total_tokens",
                    "steps",
                )
            }
        )
    return {
        "official_top1_points": points,
        "official_top2_points": points,
        "exact_tasks": len(exact),
        "exact_task_ids": exact,
        "query_hits": hits,
        "query_count": queries,
        "task_seconds_sum": seconds,
        "points_per_task_hour": points / (seconds / 3600) if seconds else 0.0,
        "usage": {
            key: sum(usage[key] for usage in usages)
            for key in usages[0]
        },
        "early_stopped_tasks": sum(bool(row["early_stopped"]) for row in rows),
        "training_pass_tasks": sum(bool(row["training_ok"]) for row in rows),
    }


def same_number(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    summary = load_json(root / "summary.json")
    generation = load_jsonl(root / "generation_attempts.jsonl")
    solutions = load_json(args.solutions)
    task_ids = list(summary["task_ids"])
    errors: list[str] = []

    if summary.get("status") != "COMPLETE":
        errors.append("summary is not COMPLETE")
    if len(generation) != len(task_ids) * 2:
        errors.append(f"expected {len(task_ids) * 2} generated rows, found {len(generation)}")
    forbidden_generation_keys = {
        "gold",
        "correct",
        "top1_correct",
        "top2_correct",
        "offline_query_exact",
    }
    for index, row in enumerate(generation):
        overlap = forbidden_generation_keys.intersection(row)
        if overlap:
            errors.append(f"generation row {index} contains score keys {sorted(overlap)}")
        for stage_index, stage in enumerate(stage_rows(row)):
            model = stage.get("model_result") or {}
            if not model_stage_succeeded(model):
                errors.append(
                    f"{row['arm']}:{row['task_id']} stage {stage_index} failed "
                    f"return={model.get('returncode')} events={model.get('events')} "
                    f"stop_reason={model.get('stop_reason')} timed_out={model.get('timed_out')}"
                )

    initial_reveal_pairs = int(summary["settings"].get("initial_reveal_pairs", 1))
    reveal_rows = [row for row in generation if row["arm"] == "stateful_reveal"]
    for row in reveal_rows:
        rounds = row["rounds"]
        revealed_counts = [len(item["revealed_indices"]) for item in rounds]
        expected_counts = list(
            range(initial_reveal_pairs, initial_reveal_pairs + len(rounds))
        )
        if revealed_counts and revealed_counts != expected_counts:
            errors.append(f"{row['task_id']} reveal counts are not successive: {revealed_counts}")
        session_ids = [
            item["stage"].get("session_id")
            for item in rounds
            if item["stage"].get("session_id")
        ]
        if rounds and len(session_ids) != len(rounds):
            errors.append(f"{row['task_id']} missing OpenCode session id")
        if len(set(session_ids)) > 1:
            errors.append(f"{row['task_id']} did not preserve one OpenCode session")

    recomputed: dict[str, Any] = {}
    for arm in ("full_context", "stateful_reveal"):
        arm_rows = [row for row in generation if row["arm"] == arm]
        recomputed[arm] = score(arm_rows, task_ids, solutions)
        reported = summary["arms"][arm]
        for field in (
            "official_top1_points",
            "official_top2_points",
            "task_seconds_sum",
            "points_per_task_hour",
        ):
            if not same_number(recomputed[arm][field], reported[field]):
                errors.append(
                    f"{arm} {field} mismatch: {recomputed[arm][field]} != {reported[field]}"
                )
        for field in (
            "exact_tasks",
            "exact_task_ids",
            "query_hits",
            "query_count",
            "usage",
            "early_stopped_tasks",
            "training_pass_tasks",
        ):
            if recomputed[arm][field] != reported[field]:
                errors.append(
                    f"{arm} {field} mismatch: {recomputed[arm][field]} != {reported[field]}"
                )

    expected_promotion = {
        "no_official_loss": (
            recomputed["stateful_reveal"]["official_top2_points"]
            >= recomputed["full_context"]["official_top2_points"]
        ),
        "higher_points_per_task_hour": (
            recomputed["stateful_reveal"]["points_per_task_hour"]
            > recomputed["full_context"]["points_per_task_hour"]
        ),
        "early_stop_before_all_pairs": (
            recomputed["stateful_reveal"]["early_stopped_tasks"] >= 1
        ),
        "fewer_output_tokens": (
            recomputed["stateful_reveal"]["usage"]["output_tokens"]
            < recomputed["full_context"]["usage"]["output_tokens"]
        ),
        "zero_generation_label_access": (
            summary.get("generation_used_test_labels") is False
            and summary.get("solution_path_opened_during_generation") is False
        ),
    }
    expected_promotion["passed"] = all(expected_promotion.values())
    if summary.get("promotion") != expected_promotion:
        errors.append("promotion decision does not match independent recomputation")

    audit = {
        "format_version": "arc2-opencode-stateful-reveal-independent-audit-v1",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "task_ids": task_ids,
        "rows": len(generation),
        "generation_score_keys_absent": not any(
            forbidden_generation_keys.intersection(row) for row in generation
        ),
        "all_model_stages_nonzero_event_success": not any(
            "stage" in error for error in errors
        ),
        "recomputed": recomputed,
        "promotion": expected_promotion,
        "inputs": {
            "summary_sha256": sha256_file(root / "summary.json"),
            "generation_attempts_sha256": sha256_file(root / "generation_attempts.jsonl"),
            "solutions_sha256": sha256_file(args.solutions),
        },
    }
    args.output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
