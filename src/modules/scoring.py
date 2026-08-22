"""
Scoring module for ARC Prize 2025 solution.
Evaluates submission against ground truth solutions when available.

# SCORING SYSTEM REFERENCE GUIDE

## Key Files for Scoring System Development:
1. `src/modules/scoring.py` - Main scoring logic, HTML report generation (THIS FILE)
2. `src/modules/grid_utils.py` - Grid parsing and validation functions
3. `src/modules/inference_worker.py` - Prediction collection and processing
4. `src/modules/submission_handler.py` - Final submission creation
5. `src/main.py` - Integration point where scoring is called

## Key Functions for Scoring Features:
- `score_submission()` - Core scoring logic, accepts augmentation_metadata parameter
- `generate_html_report()` - HTML visualization with augmentation stats
- `print_scoring_summary()` - Console output summary
- `score_if_solutions_available()` - Main entry point called from main.py

## Data Flow for Augmentation Tracking:
1. Inference worker processes augmentations and tracks metadata in inference_worker.py:300+
2. Main.py collects overall stats and parsing errors in main.py:350+
3. Augmentation metadata passed to scoring via score_if_solutions_available()
4. HTML report displays augmentation grid and non-parseable statistics

## HTML Report Sections:
- Overall Stats (#overall-stats)
- Augmentation Stats (#augmentation-stats)
- Position Stats (#position-stats)
- Task Details (#task-details)
"""

from __future__ import annotations

from datetime import datetime
import html
import math
import json
import os
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config


MAX_ATTEMPTS = 5  # support up to top-5


# ------------------------------- Small utilities -------------------------------


def _base_task_id(task_key: str) -> str:
    """Return base task id (strip trailing '_N' if present, except for ARC-style 'task_N')."""
    parts = task_key.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit() and parts[0] != "task":
        return parts[0]
    return task_key


def _score_count(value: float, total: int) -> str:
    count = float(value) * int(total)
    if abs(count - round(count)) < 1e-9:
        return str(int(round(count)))
    return f"{count:.3f}".rstrip("0").rstrip(".")


def _avg(values: list[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def calculate_row_pixel_accuracy(pred_row: list[int], true_row: list[int]) -> float:
    """
    Pixel accuracy for one row; compares overlapping positions and penalizes
    missing predictions by dividing by len(true_row).
    """
    if not true_row:
        return 0.0
    m = min(len(pred_row), len(true_row))
    matches = sum(1 for i in range(m) if pred_row[i] == true_row[i])
    return matches / len(true_row)


def rowwise_pixel_accuracy(pred: list[list[int]], true: list[list[int]]) -> float:
    """
    Pixel accuracy over the union of predicted and true grid extents.

    Missing and extra predicted cells both count as wrong. The previous
    row-wise helper only divided by true-row widths, which made oversized
    or ragged predictions look better than they should in diagnostic reports.
    """
    pred_rows = _grid_rows(pred)
    true_rows = _grid_rows(true)
    rows = max(len(pred_rows), len(true_rows))
    if rows <= 0:
        return 0.0
    total = 0
    matches = 0
    for r in range(rows):
        pred_width = len(pred_rows[r]) if r < len(pred_rows) else 0
        true_width = len(true_rows[r]) if r < len(true_rows) else 0
        cols = max(pred_width, true_width)
        for c in range(cols):
            pred_ok, pred_val = _grid_value(pred_rows, r, c)
            true_ok, true_val = _grid_value(true_rows, r, c)
            total += 1
            if pred_ok and true_ok and pred_val == true_val:
                matches += 1
    return matches / total if total else 0.0


def _empty_task_result(task_id: str, attempted: bool, reason: str) -> dict:
    """Standard zeroed-out result blob for a task."""
    return {
        "task_id": task_id,
        "top1_score": 0.0,
        "top2_score": 0.0,
        "top3_score": 0.0,
        "top4_score": 0.0,
        "top5_score": 0.0,
        "top_max_score": 0.0,
        "max_attempts_used": 0.0,
        "pixel_accuracy_top1": 0.0,
        "pixel_accuracy_top2": 0.0,
        "pixel_accuracy_top3": 0.0,
        "pixel_accuracy_top4": 0.0,
        "pixel_accuracy_top5": 0.0,
        "task_score": 0.0,
        "attempted": attempted,
        "reason": reason,
    }


def get_solutions_path(data_path: str) -> str | None:
    """
    Derive solutions file path from the data path by swapping 'challenges'→'solutions'.
    Return None if not found.
    """
    rerun_flag = str(os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "")).strip().lower()
    if rerun_flag in {"1", "true", "yes", "on"}:
        return None
    p = Path(data_path)
    candidate = p.parent / p.name.replace("challenges", "solutions")
    return str(candidate) if candidate.exists() else None


def load_solutions(solutions_path: str) -> dict | None:
    try:
        with open(solutions_path) as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load solutions from {solutions_path}: {e}")
        return None


def _grid_validation_error(grid: Any) -> str | None:
    if not isinstance(grid, list) or not grid:
        return "grid is not a non-empty list"
    if not all(isinstance(row, list) and row for row in grid):
        return "grid rows must be non-empty lists"
    width = len(grid[0])
    if width <= 0:
        return "grid width is zero"
    if len(grid) > 30 or width > 30:
        return "grid exceeds 30x30"
    for row in grid:
        if len(row) != width:
            return "grid is not rectangular"
        for cell in row:
            if not isinstance(cell, int) or isinstance(cell, bool) or cell < 0 or cell > 9:
                return "grid cells must be integers in [0, 9]"
    return None


def validate_submission_format(
    submission: dict[str, Any],
    solutions: dict[str, Any],
    challenges: dict[str, Any] | None = None,
    *,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Validate the ARC submission JSON shape against expected task/test counts.

    Expected contest shape:
      {challenge_id: [{"attempt_1": grid, "attempt_2": grid}, ...]}

    There must be one list entry per test input/output item for every challenge.
    """

    errors: list[str] = []
    expected_task_ids = set(solutions)
    submitted_task_ids = set(submission) if isinstance(submission, dict) else set()
    missing_task_ids = sorted(expected_task_ids - submitted_task_ids)
    extra_task_ids = sorted(submitted_task_ids - expected_task_ids)
    expected_items = 0
    submitted_items = 0

    if not isinstance(submission, dict):
        errors.append("submission root must be a JSON object")
        submission = {}

    for task_id, correct_outputs in solutions.items():
        if not isinstance(correct_outputs, list):
            errors.append(f"{task_id}: solutions entry must be a list")
            continue
        expected_count = len(correct_outputs)
        expected_items += expected_count

        if challenges is not None:
            challenge = challenges.get(task_id)
            challenge_tests = challenge.get("test", []) if isinstance(challenge, dict) else None
            if isinstance(challenge_tests, list) and len(challenge_tests) != expected_count:
                errors.append(
                    f"{task_id}: challenge test count {len(challenge_tests)} != solution count {expected_count}"
                )

        rows = submission.get(task_id)
        if not isinstance(rows, list):
            errors.append(f"{task_id}: missing or non-list submission rows")
            continue
        submitted_items += len(rows)
        if len(rows) != expected_count:
            errors.append(f"{task_id}: submitted {len(rows)} test rows, expected {expected_count}")

        for idx in range(min(len(rows), expected_count)):
            row = rows[idx]
            if not isinstance(row, dict):
                errors.append(f"{task_id}[{idx}]: row must be an object with attempt_1/attempt_2")
                continue
            keys = set(row)
            if keys != {"attempt_1", "attempt_2"}:
                errors.append(f"{task_id}[{idx}]: expected exactly attempt_1 and attempt_2, got {sorted(keys)}")
            for attempt in ("attempt_1", "attempt_2"):
                err = _grid_validation_error(row.get(attempt))
                if err:
                    errors.append(f"{task_id}[{idx}].{attempt}: {err}")

    for task_id in missing_task_ids:
        errors.append(f"{task_id}: missing task from submission")
    for task_id in extra_task_ids:
        errors.append(f"{task_id}: extra task not present in solutions")

    return {
        "valid": not errors,
        "error_count": len(errors),
        "errors": errors[: max(0, int(max_examples))],
        "missing_task_count": len(missing_task_ids),
        "extra_task_count": len(extra_task_ids),
        "expected_task_count": len(expected_task_ids),
        "submitted_task_count": len(submitted_task_ids),
        "expected_item_count": expected_items,
        "submitted_item_count": submitted_items,
    }


def calculate_correct_position_stats(
    vote_metadata: dict, solutions: dict, attempted_task_keys: list[str]
) -> dict[str, float | None]:
    """
    Calculate position statistics for correct answers in vote rankings.
    Returns dict with 'average' and 'median' positions (1-indexed).
    Only includes items where correct answer was found in predictions.
    Uses string equality only (no eval for safety/perf).
    """
    if not vote_metadata or not solutions:
        return {"average": None, "median": None}

    attempted_bases = {_base_task_id(k) for k in attempted_task_keys}
    positions: list[int] = []

    for task_id in attempted_bases:
        solution_data = solutions.get(task_id)
        if not solution_data:
            continue

        # Handle both formats: list of grids or dict with "test" key
        correct_outputs = solution_data["test"] if isinstance(solution_data, dict) and "test" in solution_data else solution_data
        if not isinstance(correct_outputs, list):
            continue

        for idx, correct_output in enumerate(correct_outputs):
            task_key_for_item = f"{task_id}_{idx}"
            votes = vote_metadata.get(task_key_for_item, {}).get("vote_counts", {})
            if not votes:
                continue

            correct_str = str(correct_output)
            # sort predictions by vote count desc
            for pos, (pred_str, _) in enumerate(sorted(votes.items(), key=lambda x: x[1], reverse=True), 1):
                if pred_str == correct_str:
                    positions.append(pos)
                    break

    if not positions:
        return {"average": None, "median": None}

    avg = _avg(positions)
    # Calculate median
    sorted_pos = sorted(positions)
    n = len(sorted_pos)
    if n % 2 == 1:
        median = float(sorted_pos[n // 2])
    else:
        median = (sorted_pos[n // 2 - 1] + sorted_pos[n // 2]) / 2.0

    return {"average": avg, "median": median}


# ------------------------------- Core scoring -------------------------------


def score_submission(
    submission_path: str,
    solutions_path: str,
    attempted_task_keys: list[str],
    augmentation_metadata: dict | None = None,
    vote_metadata: dict | None = None,
    challenges_path: str | None = None,
) -> dict:
    """
    Score a submission against ground-truth solutions. Returns:
      {
        "task_results": [...],
        "item_results": [...],
        "overall_stats": {...},
        "position_stats": {...},
        (optional) "augmentation_stats": {...},
        (optional) "vote_metadata": {...}
      }
    """
    try:
        with open(submission_path) as f:
            submission = json.load(f)
        with open(solutions_path) as f:
            solutions = json.load(f)
    except Exception as e:
        return {"error": f"Failed to load files: {e}"}

    challenges = None
    if challenges_path and os.path.exists(challenges_path):
        try:
            with open(challenges_path) as f:
                challenges = json.load(f)
        except Exception:
            challenges = None

    format_validation = validate_submission_format(submission, solutions, challenges)
    attempted_item_keys = {str(k) for k in attempted_task_keys}
    attempted_bases = {_base_task_id(k) for k in attempted_task_keys}
    task_results, item_results = [], []
    item_position_stats: dict[int, dict[str, list[float]]] = {}
    attempted_task_scores, all_task_scores = [], []

    def record_zero_item(task_id: str, idx: int, weight: float, attempted: bool, reason: str) -> None:
        pos = item_position_stats.setdefault(
            idx,
            {
                "top1_scores": [],
                "top2_scores": [],
                "pixel_top1": [],
                "pixel_top2": [],
                "weights": [],
                "top1_contributions": [],
                "top2_contributions": [],
            },
        )
        pos["top1_scores"].append(0.0)
        pos["top2_scores"].append(0.0)
        pos["pixel_top1"].append(0.0)
        pos["pixel_top2"].append(0.0)
        pos["weights"].append(weight)
        pos["top1_contributions"].append(0.0)
        pos["top2_contributions"].append(0.0)
        item_results.append(
            {
                "task_id": task_id,
                "item_index": idx,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "top_max_score": 0.0,
                "max_attempts_used": 0.0,
                "pixel_accuracy_top1": 0.0,
                "pixel_accuracy_top2": 0.0,
                "attempted": attempted,
                "reason": reason,
            }
        )

    for task_id, correct_outputs in solutions.items():
        was_attempted = task_id in attempted_bases
        weight = 1.0 / max(1, len(correct_outputs))

        preds_for_task = submission.get(task_id)
        if preds_for_task is None:
            tr = _empty_task_result(task_id, was_attempted, "Missing from submission")
            task_results.append(tr)
            all_task_scores.append(0.0)
            for idx, _correct in enumerate(correct_outputs):
                item_key = f"{task_id}_{idx}"
                record_zero_item(
                    task_id,
                    idx,
                    weight,
                    item_key in attempted_item_keys or task_id in attempted_item_keys,
                    "Missing from submission",
                )
            if was_attempted:
                attempted_task_scores.append(0.0)
            continue

        if len(preds_for_task) != len(correct_outputs):
            tr = _empty_task_result(task_id, was_attempted, "Mismatch in number of outputs")
            task_results.append(tr)
            all_task_scores.append(0.0)
            for idx, _correct in enumerate(correct_outputs):
                item_key = f"{task_id}_{idx}"
                record_zero_item(
                    task_id,
                    idx,
                    weight,
                    item_key in attempted_item_keys or task_id in attempted_item_keys,
                    "Mismatch in number of outputs",
                )
            if was_attempted:
                attempted_task_scores.append(0.0)
            continue

        top_scores = [0.0] * MAX_ATTEMPTS
        top_pixel_acc: list[list[float]] = [[] for _ in range(MAX_ATTEMPTS)]

        for idx, (pred, correct) in enumerate(zip(preds_for_task, correct_outputs, strict=False)):
            item_key = f"{task_id}_{idx}"
            item_was_attempted = item_key in attempted_item_keys or task_id in attempted_item_keys
            attempts = (
                [
                    pred.get("attempt_1", []),
                    pred.get("attempt_2", []),
                    pred.get("attempt_3", []),
                    pred.get("attempt_4", []),
                    pred.get("attempt_5", []),
                ]
                if isinstance(pred, dict)
                else [[] for _ in range(MAX_ATTEMPTS)]
            )

            is_correct = [attempts[k] == correct for k in range(MAX_ATTEMPTS)]
            pixel_accs = [rowwise_pixel_accuracy(attempts[k], correct) for k in range(MAX_ATTEMPTS)]
            if vote_metadata:
                uniques = (vote_metadata.get(item_key, {}) or {}).get("all_unique_grids", []) or []
                item_top_max = float(any(u == correct for u in uniques))
                item_max_attempts_used = len(uniques) if uniques else MAX_ATTEMPTS
            else:
                item_top_max = float(any(is_correct))
                item_max_attempts_used = MAX_ATTEMPTS

            for k in range(MAX_ATTEMPTS):
                if any(is_correct[: k + 1]):
                    top_scores[k] += weight
                top_pixel_acc[k].append(max(pixel_accs[: k + 1]))

            # per-position stats (backward-compat fields)
            is_top1, is_top2 = any(is_correct[:1]), any(is_correct[:2])
            pixel_top1 = max(pixel_accs[:1]) if pixel_accs else 0.0
            pixel_top2 = max(pixel_accs[:2]) if len(pixel_accs) >= 2 else pixel_top1

            pos = item_position_stats.setdefault(
                idx,
                {
                    "top1_scores": [],
                    "top2_scores": [],
                    "pixel_top1": [],
                    "pixel_top2": [],
                    "weights": [],
                    "top1_contributions": [],
                    "top2_contributions": [],
                },
            )
            pos["top1_scores"].append(float(is_top1))
            pos["top2_scores"].append(float(is_top2))
            pos["pixel_top1"].append(pixel_top1)
            pos["pixel_top2"].append(pixel_top2)
            pos["weights"].append(weight)
            pos["top1_contributions"].append(weight if is_top1 else 0.0)
            pos["top2_contributions"].append(weight if is_top2 else 0.0)

            item_results.append(
                {
                    "task_id": task_id,
                    "item_index": idx,
                    "top1_score": float(is_top1),
                    "top2_score": float(is_top2),
                    "top_max_score": item_top_max,
                    "max_attempts_used": item_max_attempts_used,
                    "pixel_accuracy_top1": pixel_top1,
                    "pixel_accuracy_top2": pixel_top2,
                    "attempted": item_was_attempted,
                }
            )

        # finalize task-level aggregates
        top1_score, top2_score = top_scores[0], top_scores[1]
        avg_pixel_acc = [_avg(a) for a in top_pixel_acc]

        # True Top-Max via vote metadata (unique prediction set) if available
        if vote_metadata:
            true_top_max = 0.0
            total_unique_attempts = 0
            for idx, correct in enumerate(correct_outputs):
                task_key = f"{task_id}_{idx}"
                v = vote_metadata.get(task_key, {})
                uniques = v.get("all_unique_grids", []) or []
                total_unique_attempts = max(total_unique_attempts, len(uniques))
                if any(u == correct for u in uniques):
                    true_top_max += weight
            top_max_score = true_top_max
            max_attempts_used = total_unique_attempts if total_unique_attempts > 0 else MAX_ATTEMPTS
        else:
            top_max_score = top_scores[-1]
            max_attempts_used = MAX_ATTEMPTS

        task_results.append(
            {
                "task_id": task_id,
                "top1_score": top1_score,
                "top2_score": top2_score,
                "top3_score": top_scores[2] if len(top_scores) > 2 else top2_score,
                "top4_score": top_scores[3] if len(top_scores) > 3 else top2_score,
                "top5_score": top_scores[4] if len(top_scores) > 4 else top2_score,
                "top_max_score": top_max_score,
                "max_attempts_used": max_attempts_used,
                "pixel_accuracy_top1": avg_pixel_acc[0] if len(avg_pixel_acc) > 0 else 0.0,
                "pixel_accuracy_top2": avg_pixel_acc[1] if len(avg_pixel_acc) > 1 else 0.0,
                "pixel_accuracy_top3": avg_pixel_acc[2]
                if len(avg_pixel_acc) > 2
                else (avg_pixel_acc[1] if len(avg_pixel_acc) > 1 else 0.0),
                "pixel_accuracy_top4": avg_pixel_acc[3]
                if len(avg_pixel_acc) > 3
                else (avg_pixel_acc[1] if len(avg_pixel_acc) > 1 else 0.0),
                "pixel_accuracy_top5": avg_pixel_acc[4]
                if len(avg_pixel_acc) > 4
                else (avg_pixel_acc[1] if len(avg_pixel_acc) > 1 else 0.0),
                "task_score": top2_score,
                "attempted": was_attempted,
            }
        )
        all_task_scores.append(top2_score)
        if was_attempted:
            attempted_task_scores.append(top2_score)

    attempted_tasks = [r for r in task_results if r["attempted"]]
    attempted_items = [r for r in item_results if r["attempted"]]
    # helper to reduce boilerplate when averaging across result rows

    def average_for(key: str, rows: list[dict[str, Any]]) -> float:
        return _avg([row[key] for row in rows]) if rows else 0.0

    overall_stats = {
        "total_tasks": len(solutions),
        "total_items": len(item_results),
        "attempted_tasks": len(attempted_tasks),
        "attempted_items": len(attempted_items),
        "attempted_percentage": (len(attempted_tasks) / len(solutions) * 100) if solutions else 0.0,
        "attempted_item_percentage": (len(attempted_items) / len(item_results) * 100) if item_results else 0.0,
        # attempted only
        "attempted_top1_score": average_for("top1_score", attempted_tasks),
        "attempted_top2_score": average_for("top2_score", attempted_tasks),
        "attempted_top3_score": average_for("top3_score", attempted_tasks),
        "attempted_top4_score": average_for("top4_score", attempted_tasks),
        "attempted_top5_score": average_for("top5_score", attempted_tasks),
        "attempted_top_max_score": average_for("top_max_score", attempted_tasks),
        "attempted_max_attempts_avg": average_for("max_attempts_used", attempted_tasks),
        "attempted_pixel_accuracy_top1": average_for("pixel_accuracy_top1", attempted_tasks),
        "attempted_pixel_accuracy_top2": average_for("pixel_accuracy_top2", attempted_tasks),
        "attempted_pixel_accuracy_top3": average_for("pixel_accuracy_top3", attempted_tasks),
        "attempted_pixel_accuracy_top4": average_for("pixel_accuracy_top4", attempted_tasks),
        "attempted_pixel_accuracy_top5": average_for("pixel_accuracy_top5", attempted_tasks),
        "attempted_item_top1_score": average_for("top1_score", attempted_items),
        "attempted_item_top2_score": average_for("top2_score", attempted_items),
        "attempted_item_top_max_score": average_for("top_max_score", attempted_items),
        "attempted_item_max_attempts_avg": average_for("max_attempts_used", attempted_items),
        "attempted_item_pixel_accuracy_top1": average_for("pixel_accuracy_top1", attempted_items),
        "attempted_item_pixel_accuracy_top2": average_for("pixel_accuracy_top2", attempted_items),
        # overall (unattempted count as 0)
        "overall_top1_score": average_for("top1_score", task_results),
        "overall_top2_score": average_for("top2_score", task_results),
        "overall_top3_score": average_for("top3_score", task_results),
        "overall_top4_score": average_for("top4_score", task_results),
        "overall_top5_score": average_for("top5_score", task_results),
        "overall_top_max_score": average_for("top_max_score", task_results),
        "overall_max_attempts_avg": average_for("max_attempts_used", task_results),
        "overall_pixel_accuracy_top1": average_for("pixel_accuracy_top1", task_results),
        "overall_pixel_accuracy_top2": average_for("pixel_accuracy_top2", task_results),
        "overall_pixel_accuracy_top3": average_for("pixel_accuracy_top3", task_results),
        "overall_pixel_accuracy_top4": average_for("pixel_accuracy_top4", task_results),
        "overall_pixel_accuracy_top5": average_for("pixel_accuracy_top5", task_results),
        "overall_item_top1_score": average_for("top1_score", item_results),
        "overall_item_top2_score": average_for("top2_score", item_results),
        "overall_item_top_max_score": average_for("top_max_score", item_results),
        "overall_item_max_attempts_avg": average_for("max_attempts_used", item_results),
        "overall_item_pixel_accuracy_top1": average_for("pixel_accuracy_top1", item_results),
        "overall_item_pixel_accuracy_top2": average_for("pixel_accuracy_top2", item_results),
    }
    overall_stats.update(
        {
            "official_top1_score": overall_stats["overall_item_top1_score"],
            "official_top2_score": overall_stats["overall_item_top2_score"],
            "official_score": overall_stats["overall_item_top2_score"],
            "official_total_items": overall_stats["total_items"],
            "official_attempted_items": overall_stats["attempted_items"],
        }
    )

    # per-position aggregates
    position_stats = {}
    for pos, stats in item_position_stats.items():
        w_sum = sum(stats["weights"]) if stats["weights"] else 0.0
        position_stats[f"position_{pos}"] = {
            "count": len(stats["top1_scores"]),
            "top1_accuracy": _avg(stats["top1_scores"]),
            "top2_accuracy": _avg(stats["top2_scores"]),
            "pixel_accuracy_top1": _avg(stats["pixel_top1"]),
            "pixel_accuracy_top2": _avg(stats["pixel_top2"]),
            "top1_total_contribution": sum(stats["top1_contributions"]),
            "top2_total_contribution": sum(stats["top2_contributions"]),
            "total_possible_contribution": w_sum,
            "average_weight_per_item": (w_sum / len(stats["weights"])) if stats["weights"] else 0.0,
        }

    # optional: correct answer position statistics in vote rankings
    if vote_metadata:
        pos_stats = calculate_correct_position_stats(vote_metadata, solutions, attempted_task_keys)
        if pos_stats["average"] is not None:
            overall_stats["average_correct_answer_position"] = pos_stats["average"]
            overall_stats["median_correct_answer_position"] = pos_stats["median"]
            print(f"📍 Correct answer position - avg: {pos_stats['average']:.2f}, median: {pos_stats['median']:.1f}")
        else:
            print("⚠️ Correct answer position calculation returned None")

    # Store overall_stats in config for immediate access by implicit grid search
    try:
        from . import config as config_mod
        config_mod._LAST_OVERALL_STATS = overall_stats.copy()
    except Exception:
        pass

    result = {
        "task_results": task_results,
        "item_results": item_results,
        "overall_stats": overall_stats,
        "position_stats": position_stats,
        "submission_validation": format_validation,
    }
    if augmentation_metadata:
        result["augmentation_stats"] = augmentation_metadata
    if vote_metadata:
        result["vote_metadata"] = vote_metadata
    return result


# ------------------------------- Console summary -------------------------------


def _coverage_stage_label(stage: str) -> str:
    labels = {
        "timed_out": "timed out",
        "no_notebook_output_files": "no notebook output files",
        "no_notebook_decoded_output": "output files not decoded",
        "all_parse_failed": "all parse failed",
        "no_valid_prediction": "no valid prediction",
        "no_final_prediction": "no final prediction",
        "unattempted_unknown": "unknown no-output reason",
    }
    return labels.get(str(stage), str(stage).replace("_", " "))


def _print_model_output_diagnostics(stats: dict, scoring_results: dict) -> None:
    coverage = scoring_results.get("task_coverage") or scoring_results.get("coverage_diagnostics") or {}
    if not isinstance(coverage, dict):
        return

    total_items = int(stats.get("total_items") or 0)
    total_tasks = int(stats.get("total_tasks") or 0)
    item_reasons = coverage.get("unattempted_item_reason_summary") or {}
    item_ids = coverage.get("unattempted_item_ids") or []
    if isinstance(item_reasons, dict) and total_items:
        timed_out = int(item_reasons.get("timed_out") or 0)
        if timed_out:
            print(f"  • Items timed out: {timed_out}/{total_items}")
        missing_items = len(item_ids) if isinstance(item_ids, list) else sum(int(v or 0) for v in item_reasons.values())
        if missing_items:
            reason_bits = [
                f"{_coverage_stage_label(stage)}={int(count)}"
                for stage, count in sorted(item_reasons.items())
                if int(count or 0) > 0 and stage != "timed_out"
            ]
            suffix = f" ({', '.join(reason_bits)})" if reason_bits else ""
            print(f"  • Items without model outputs: {missing_items}/{total_items}{suffix}")
        return

    task_reasons = coverage.get("unattempted_reason_summary") or {}
    task_ids = coverage.get("unattempted_task_ids") or []
    if isinstance(task_reasons, dict) and total_tasks:
        timed_out = int(task_reasons.get("timed_out") or 0)
        if timed_out:
            print(f"  • Challenge IDs timed out: {timed_out}/{total_tasks}")
        missing_tasks = len(task_ids) if isinstance(task_ids, list) else sum(int(v or 0) for v in task_reasons.values())
        if missing_tasks:
            reason_bits = [
                f"{_coverage_stage_label(stage)}={int(count)}"
                for stage, count in sorted(task_reasons.items())
                if int(count or 0) > 0 and stage != "timed_out"
            ]
            suffix = f" ({', '.join(reason_bits)})" if reason_bits else ""
            print(f"  • Challenge IDs without model outputs: {missing_tasks}/{total_tasks}{suffix}")


def print_scoring_summary(scoring_results: dict):
    if "error" in scoring_results:
        print(f"❌ Scoring Error: {scoring_results['error']}")
        return

    stats = scoring_results["overall_stats"]
    position_stats = scoring_results["position_stats"]

    print("\n" + "=" * 60)
    print("🎯 SCORING RESULTS")
    print("=" * 60)

    print("\n📊 Model Output Coverage:")
    print(
        f"  • Challenge IDs with model outputs: {stats['attempted_tasks']}/{stats['total_tasks']} "
        f"({stats['attempted_percentage']:.1f}%)"
    )
    if "total_items" in stats:
        print(
            f"  • Test items with model outputs: {stats.get('attempted_items', 0)}/{stats['total_items']} "
            f"({stats.get('attempted_item_percentage', 0.0):.1f}%)"
        )
    _print_model_output_diagnostics(stats, scoring_results)
    validation = scoring_results.get("submission_validation") or {}
    if validation:
        status = "valid" if validation.get("valid") else f"INVALID ({validation.get('error_count', 0)} issue(s))"
        print(
            f"  • Submission format: {status}; "
            f"{validation.get('submitted_task_count', 0)}/{validation.get('expected_task_count', 0)} challenge IDs, "
            f"{validation.get('submitted_item_count', 0)}/{validation.get('expected_item_count', 0)} test items"
        )

    print("\n🎯 Accuracy (Model Outputs Only):")
    a1 = _score_count(stats["attempted_top1_score"], stats["attempted_tasks"])
    a2 = _score_count(stats["attempted_top2_score"], stats["attempted_tasks"])
    amax = _score_count(stats["attempted_top_max_score"], stats["attempted_tasks"])
    print(
        f"  • Top-1 Challenge Score: {stats['attempted_top1_score']:.3f} ({stats['attempted_top1_score'] * 100:.1f}%) - {a1}/{stats['attempted_tasks']} challenge-points"
    )
    print(
        f"  • Top-2 Challenge Score: {stats['attempted_top2_score']:.3f} ({stats['attempted_top2_score'] * 100:.1f}%) - {a2}/{stats['attempted_tasks']} challenge-points"
    )
    print(
        f"  • Top-Max Challenge Score: {stats['attempted_top_max_score']:.3f} ({stats['attempted_top_max_score'] * 100:.1f}%) - {amax}/{stats['attempted_tasks']} challenge-points (avg {stats['attempted_max_attempts_avg']:.1f} attempts)"
    )
    if stats.get("attempted_items"):
        ai = int(stats["attempted_items"])
        item_a1 = _score_count(stats.get("attempted_item_top1_score", 0.0), ai)
        item_a2 = _score_count(stats.get("attempted_item_top2_score", 0.0), ai)
        item_amax = _score_count(stats.get("attempted_item_top_max_score", 0.0), ai)
        print(
            f"  • Top-1 Test Items: {stats.get('attempted_item_top1_score', 0.0):.3f} "
            f"({stats.get('attempted_item_top1_score', 0.0) * 100:.1f}%) - {item_a1}/{ai} items"
        )
        print(
            f"  • Top-2 Test Items: {stats.get('attempted_item_top2_score', 0.0):.3f} "
            f"({stats.get('attempted_item_top2_score', 0.0) * 100:.1f}%) - {item_a2}/{ai} items"
        )
        print(
            f"  • Top-Max Test Items: {stats.get('attempted_item_top_max_score', 0.0):.3f} "
            f"({stats.get('attempted_item_top_max_score', 0.0) * 100:.1f}%) - {item_amax}/{ai} items "
            f"(avg {stats.get('attempted_item_max_attempts_avg', 0.0):.1f} attempts)"
        )
    print(
        f"  • Best Pixel Acc @1: {stats['attempted_pixel_accuracy_top1']:.3f} ({stats['attempted_pixel_accuracy_top1'] * 100:.1f}%)"
    )
    print(
        f"  • Best Pixel Acc @2: {stats['attempted_pixel_accuracy_top2']:.3f} ({stats['attempted_pixel_accuracy_top2'] * 100:.1f}%)"
    )
    if "average_correct_answer_position" in stats:
        avg_pos = stats['average_correct_answer_position']
        median_pos = stats.get('median_correct_answer_position')
        median_str = f", median: {median_pos:.1f}" if median_pos is not None else ""
        print(f"  • Correct answer position: avg {avg_pos:.2f}{median_str} (1=highest votes)")

    if stats.get("total_items"):
        official_solved = _score_count(stats.get("official_top2_score", 0.0), int(stats["total_items"]))
        print("\n🏁 Official-Style Score (All Test Outputs):")
        print(
            f"  • Top-2 Test-Output Average: {stats.get('official_top2_score', 0.0):.3f} "
            f"({stats.get('official_top2_score', 0.0) * 100:.1f}%) - "
            f"{official_solved}/{stats['total_items']} test outputs"
        )

    print("\n🌍 Overall Accuracy (All Tasks):")
    o1 = _score_count(stats["overall_top1_score"], stats["total_tasks"])
    o2 = _score_count(stats["overall_top2_score"], stats["total_tasks"])
    omax = _score_count(stats["overall_top_max_score"], stats["total_tasks"])
    print(
        f"  • Top-1 Challenge Score: {stats['overall_top1_score']:.3f} ({stats['overall_top1_score'] * 100:.1f}%) - {o1}/{stats['total_tasks']} challenge-points"
    )
    print(
        f"  • Top-2 Challenge Score: {stats['overall_top2_score']:.3f} ({stats['overall_top2_score'] * 100:.1f}%) - {o2}/{stats['total_tasks']} challenge-points"
    )
    print(
        f"  • Top-Max Challenge Score: {stats['overall_top_max_score']:.3f} ({stats['overall_top_max_score'] * 100:.1f}%) - {omax}/{stats['total_tasks']} challenge-points (avg {stats['overall_max_attempts_avg']:.1f} attempts)"
    )
    if stats.get("total_items"):
        ti = int(stats["total_items"])
        item_o1 = _score_count(stats.get("overall_item_top1_score", 0.0), ti)
        item_o2 = _score_count(stats.get("overall_item_top2_score", 0.0), ti)
        item_omax = _score_count(stats.get("overall_item_top_max_score", 0.0), ti)
        print(
            f"  • Top-1 Test Items: {stats.get('overall_item_top1_score', 0.0):.3f} "
            f"({stats.get('overall_item_top1_score', 0.0) * 100:.1f}%) - {item_o1}/{ti} items"
        )
        print(
            f"  • Top-2 Test Items: {stats.get('overall_item_top2_score', 0.0):.3f} "
            f"({stats.get('overall_item_top2_score', 0.0) * 100:.1f}%) - {item_o2}/{ti} items"
        )
        print(
            f"  • Top-Max Test Items: {stats.get('overall_item_top_max_score', 0.0):.3f} "
            f"({stats.get('overall_item_top_max_score', 0.0) * 100:.1f}%) - {item_omax}/{ti} items "
            f"(avg {stats.get('overall_item_max_attempts_avg', 0.0):.1f} attempts)"
        )
    print(
        f"  • Best Pixel Acc @1: {stats['overall_pixel_accuracy_top1']:.3f} ({stats['overall_pixel_accuracy_top1'] * 100:.1f}%)"
    )
    print(
        f"  • Best Pixel Acc @2: {stats['overall_pixel_accuracy_top2']:.3f} ({stats['overall_pixel_accuracy_top2'] * 100:.1f}%)"
    )

    if position_stats:
        print("\n📈 Accuracy by Test Item Position:")
        t1c = t2c = tpc = 0.0
        for pos_key in sorted(position_stats.keys(), key=lambda x: int(x.split("_")[1])):
            d = position_stats[pos_key]
            pos = pos_key.split("_")[1]
            r1 = int(d["top1_accuracy"] * d["count"])
            r2 = int(d["top2_accuracy"] * d["count"])
            t1c += d["top1_total_contribution"]
            t2c += d["top2_total_contribution"]
            tpc += d["total_possible_contribution"]
            print(f"  • Position {pos} ({d['count']} items, avg weight: {d['average_weight_per_item']:.3f}):")
            print(f"    - Top-1: {d['top1_accuracy']:.3f} ({d['top1_accuracy'] * 100:.1f}%) - {r1}/{d['count']} items")
            print(f"    - Top-2: {d['top2_accuracy']:.3f} ({d['top2_accuracy'] * 100:.1f}%) - {r2}/{d['count']} items")
            print(
                f"    - Contributes {d['top1_total_contribution']:.3f}/{d['total_possible_contribution']:.3f} points (Top-1) | "
                f"{d['top2_total_contribution']:.3f}/{d['total_possible_contribution']:.3f} points (Top-2)"
            )
        if tpc > 0:
            print("\n📊 Total Contribution Summary:")
            print(f"  • All positions combined: {t1c:.3f}/{tpc:.3f} (Top-1) | {t2c:.3f}/{tpc:.3f} (Top-2)")
            print(f"  • Overall efficiency: {t1c / tpc * 100:.1f}% (Top-1) | {t2c / tpc * 100:.1f}% (Top-2)")


# ------------------------------- Visuals -------------------------------


def _grid_rows(grid: Any) -> list[list[Any]]:
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if not isinstance(grid, list):
        return []
    return [row if isinstance(row, list) else [] for row in grid]


def _grid_shape(grid: Any) -> tuple[int, int]:
    rows = _grid_rows(grid)
    return len(rows), max((len(row) for row in rows), default=0)


def _grid_value(rows: list[list[Any]], r: int, c: int) -> tuple[bool, Any]:
    if r < 0 or r >= len(rows):
        return False, None
    row = rows[r]
    if c < 0 or c >= len(row):
        return False, None
    return True, row[c]


def _grid_mismatch_positions(grid: Any, correct_grid: Any) -> list[tuple[int, int]]:
    pred_rows = _grid_rows(grid)
    true_rows = _grid_rows(correct_grid)
    row_count = max(len(pred_rows), len(true_rows))
    positions: list[tuple[int, int]] = []
    for r in range(row_count):
        pred_width = len(pred_rows[r]) if r < len(pred_rows) else 0
        true_width = len(true_rows[r]) if r < len(true_rows) else 0
        for c in range(max(pred_width, true_width)):
            pred_ok, pred_val = _grid_value(pred_rows, r, c)
            true_ok, true_val = _grid_value(true_rows, r, c)
            if pred_ok != true_ok or pred_val != true_val:
                positions.append((r, c))
    return positions


def _display_grid_with_missing_cells(grid: Any, correct_grid: Any):
    import numpy as np

    pred_rows = _grid_rows(grid)
    true_rows = _grid_rows(correct_grid)
    rows = max(len(pred_rows), len(true_rows), 1)
    cols = max(_grid_shape(grid)[1], _grid_shape(correct_grid)[1], 1)
    display = np.full((rows, cols), 10, dtype=int)
    for r, row in enumerate(pred_rows):
        for c, value in enumerate(row):
            try:
                color = int(value)
            except Exception:
                color = 10
            display[r, c] = color if 0 <= color <= 9 else 10
    return display


def plot_grid_with_errors(ax, grid, correct_grid, title: str = "", gridlines: bool = True):
    """
    Plot a predicted grid and overlay a small red marker on every differing cell.

    Shape mismatches are visualized on the union grid. Missing predicted cells
    are shown as light cells with an X, and extra predicted cells are also
    marked as incorrect.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap

    from .visuals import cmap_values, draw_grid

    g = _display_grid_with_missing_cells(grid, correct_grid)
    mismatch_positions = _grid_mismatch_positions(grid, correct_grid)
    cmap = ListedColormap([*cmap_values.colors, "#f5f5f5"])
    norm = BoundaryNorm([i - 0.5 for i in range(12)], cmap.N)

    ax.imshow(g, cmap=cmap, norm=norm, origin="upper")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if gridlines:
        draw_grid(ax, g, 0.5)
    ax.set_aspect("equal", adjustable="box")

    for i, j in mismatch_positions:
        ax.scatter(
            [j],
            [i],
            marker="x",
            s=18,
            color="#d00000",
            linewidths=1.0,
            alpha=0.85,
        )


def plot_task_with_attempts(
    task_data: dict,
    task_id: str,
    submission_data: dict,
    solutions_data: dict,
    pixel_acc: float,
    rank: int,
    save_location: str | None = None,
    vote_metadata: dict | None = None,
    focus_item_index: int | None = None,
):
    """
    2-row layout:
      Row 1: Train inputs + Test inputs + Attempt 1 (with error overlays)
      Row 2: Train outputs + Correct test outputs + Attempt 2 (with error overlays)
    """
    from .visuals import plot_grid

    if not isinstance(task_data, dict):
        print(f"   ⚠️ Invalid task_data for {task_id}: expected dict, got {type(task_data).__name__}")
        return

    train_examples = task_data.get("train", []) or []
    test_examples = task_data.get("test", []) or []
    n_train, n_test = len(train_examples), len(test_examples)
    if focus_item_index is not None and 0 <= focus_item_index < n_test:
        test_indices = [focus_item_index]
    else:
        test_indices = list(range(n_test))

    if n_train == 0 and n_test == 0:
        print(f"   ⚠️ No examples found for task {task_id}")
        return

    train_cols = n_train
    test_cols = len(test_indices) * 2 if n_test > 0 else 0
    total_cols = train_cols + test_cols
    if total_cols == 0:
        print(f"   ⚠️ No examples to display for task {task_id}")
        return

    fig, axs = plt.subplots(2, total_cols, figsize=(max(1, total_cols) * 2.5, 6.5))
    if total_cols == 1:
        axs = axs.reshape(2, 1)
    plt.subplots_adjust(wspace=0.1, hspace=0.3, left=0.05, right=0.95, top=0.85, bottom=0.1)

    def _safe_blank(ax, text: str):
        ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

    col = 0
    # train examples
    for i, ex in enumerate(train_examples):
        plot_grid(axs[0, col], ex["input"], title=f"Train {i + 1} Input", gridlines=True)
        plot_grid(axs[1, col], ex["output"], title=f"Train {i + 1} Output", gridlines=True)
        col += 1

    # test examples
    submission_key = task_id if task_id in submission_data else _base_task_id(task_id)
    solutions_key = task_id if task_id in solutions_data else _base_task_id(task_id)

    if n_test > 0 and (submission_key in submission_data) and (solutions_key in solutions_data):
        predictions = submission_data[submission_key]
        correct_outputs = solutions_data[solutions_key]

        for i in test_indices:
            ex = test_examples[i]
            pred = predictions[i] if isinstance(predictions, list) and i < len(predictions) else {}
            correct = correct_outputs[i] if isinstance(correct_outputs, list) and i < len(correct_outputs) else None
            focus_suffix = " (focused)" if focus_item_index is not None and n_test > 1 else ""
            plot_grid(axs[0, col], ex["input"], title=f"Test {i + 1} Input{focus_suffix}", gridlines=True)
            if correct is not None:
                plot_grid(axs[1, col], correct, title=f"Test {i + 1} Output", gridlines=True)
            else:
                _safe_blank(axs[1, col], f"No Test {i + 1} Output")
            col += 1

            if isinstance(pred, dict):
                a1, a2 = pred.get("attempt_1", []), pred.get("attempt_2", [])
            else:
                a1 = a2 = []

            if a1 and correct is not None:
                plot_grid_with_errors(axs[0, col], a1, correct, title="Attempt 1", gridlines=True)
            else:
                _safe_blank(axs[0, col], "No Attempt 1")

            if a2 and correct is not None:
                plot_grid_with_errors(axs[1, col], a2, correct, title="Attempt 2", gridlines=True)
            else:
                _safe_blank(axs[1, col], "No Attempt 2")
            col += 1
    elif n_test > 0:
        for i in test_indices:
            ex = test_examples[i]
            plot_grid(axs[0, col], ex["input"], title=f"Test {i + 1} Input", gridlines=True)
            if "output" in ex:
                plot_grid(axs[1, col], ex["output"], title=f"Test {i + 1} Output", gridlines=True)
            else:
                _safe_blank(axs[1, col], "Unknown Output")
            col += 1
            axs[0, col].axis("off")
            axs[1, col].axis("off")
            col += 1

    focus_label = (
        f" | Focus: Test {focus_item_index + 1}/{n_test}"
        if focus_item_index is not None and 0 <= focus_item_index < n_test and n_test > 1
        else ""
    )
    fig.suptitle(f"Rank {rank}: {task_id} (Pixel Acc: {pixel_acc:.3f}){focus_label}", fontsize=14, y=0.95)
    try:
        if save_location:
            fig.savefig(save_location, dpi=150, bbox_inches="tight")
        else:
            plt.show()
    except Exception as e:
        print(f"   ⚠️ Failed to render/save plot for {task_id}: {e}")
    finally:
        plt.close(fig)


def _task_report_sort_key(row: dict) -> tuple[bool, float, float, float, float]:
    """Rank report task cards by Top-2 exact accuracy, then Top-2 pixel accuracy."""
    return (
        not bool(row.get("attempted")),
        -float(row.get("top2_score") or 0.0),
        -float(row.get("pixel_accuracy_top2") or 0.0),
        -float(row.get("top1_score") or 0.0),
        -float(row.get("top_max_score") or 0.0),
    )


def _item_results_by_task(scoring_results: dict) -> dict[str, list[dict]]:
    rows_by_task: dict[str, list[dict]] = {}
    for row in scoring_results.get("item_results") or []:
        task_id = str(row.get("task_id") or "")
        if not task_id:
            continue
        rows_by_task.setdefault(task_id, []).append(row)
    for rows in rows_by_task.values():
        rows.sort(key=lambda x: int(x.get("item_index") or 0))
    return rows_by_task


def _select_task_focus_item_index(task_row: dict, item_results_by_task: dict[str, list[dict]]) -> int | None:
    """Pick the item a task-level report card should display.

    Task-level ARC scores are averaged across test outputs. When a multi-output
    task is solved only on item 2/3, the top-task card should focus that item
    instead of visually defaulting to item 0.
    """
    task_id = str(task_row.get("task_id") or "")
    rows = item_results_by_task.get(task_id) or []
    if len(rows) <= 1:
        return None

    def _score(row: dict) -> tuple[int, int, float, int, int, float, int]:
        idx = int(row.get("item_index") or 0)
        return (
            1 if row.get("attempted") else 0,
            1 if float(row.get("top2_score") or 0.0) > 0.0 else 0,
            float(row.get("pixel_accuracy_top2") or 0.0),
            1 if float(row.get("top1_score") or 0.0) > 0.0 else 0,
            1 if float(row.get("top_max_score") or 0.0) > 0.0 else 0,
            float(row.get("pixel_accuracy_top1") or 0.0),
            -idx,
        )

    best = max(rows, key=_score)
    try:
        return int(best.get("item_index") or 0)
    except Exception:
        return None


def visualize_sorted_tasks_by_pixel_accuracy(
    scoring_results: dict, data_path: str, submission_path: str, top_n: int = 10, run_log_data: dict | None = None
):
    """
    Generate the scoring report for top-N tasks sorted by attempted status first,
    exact score second, then pixel acc.
    """
    if "error" in scoring_results:
        print(f"❌ Cannot visualize due to scoring error: {scoring_results['error']}")
        return

    # output dir (Kaggle-friendly)
    plot_output_dir = (
        "/kaggle/working/scoring_visualizations" if config.IS_KAGGLE else "scoring_visualizations"
    )
    try:
        os.makedirs(plot_output_dir, exist_ok=True)
        print(f"\n🖼️ Saving scoring report to: {os.path.abspath(plot_output_dir)}")
        can_save = True
    except OSError as e:
        print(f"\n⚠️ Could not create directory '{plot_output_dir}': {e}. Report will not be saved.")
        can_save = False

    legacy_images = os.environ.get("ARC_SCORING_REPORT_LEGACY_IMAGES", "").lower() in ("1", "true", "yes")
    render_mode = os.environ.get("ARC_SCORING_REPORT_RENDER_MODE", "browser").lower()
    legacy_images = legacy_images or render_mode in ("image", "images", "png", "matplotlib")
    if not legacy_images:
        print("   Browser-rendered task cards enabled; skipping matplotlib PNG generation.")
        tasks = scoring_results["task_results"]
        sorted_tasks = sorted(tasks, key=_task_report_sort_key)
        print(f"\n🎨 TOP {min(top_n, len(sorted_tasks))} TASKS (MODEL OUTPUTS FIRST, THEN TOP-2 SCORE, THEN TOP-2 PIXEL ACCURACY)")
        print("=" * 80)
        for i, tr in enumerate(sorted_tasks[:top_n]):
            task_id = tr["task_id"]
            pix = tr["pixel_accuracy_top2"]
            top2 = tr["top2_score"]
            attempted = tr["attempted"]
            print(f"\n📋 Rank {i + 1}: {task_id}")
            print(
                f"   Best Pixel Acc @2: {pix:.3f} | Top-2 Score: {top2:.3f} | Model output: {'✓' if attempted else '✗'}"
            )
        if can_save:
            html_path = generate_html_report(
                scoring_results, data_path, submission_path, plot_output_dir, top_n, run_log_data
            )
            if html_path:
                print(f"📄 Open the HTML report in your browser: file://{os.path.abspath(html_path)}")
        return

    for stale_png in Path(plot_output_dir).glob("rank_*_task_*.png"):
        try:
            stale_png.unlink()
        except OSError:
            pass

    # load data blobs
    try:
        with open(data_path) as f:
            challenges_data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load challenges data: {e}")
        return

    try:
        with open(submission_path) as f:
            submission_data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load submission data: {e}")
        submission_data = {}

    solutions_data = {}
    sol_path = get_solutions_path(data_path)
    if sol_path:
        try:
            with open(sol_path) as f:
                solutions_data = json.load(f)
        except Exception as e:
            print(f"❌ Failed to load solutions data: {e}")

    # sort results and iterate
    tasks = scoring_results["task_results"]
    sorted_tasks = sorted(tasks, key=_task_report_sort_key)
    item_results_by_task = _item_results_by_task(scoring_results)

    import time as _time

    print(f"\n🎨 TOP {min(top_n, len(sorted_tasks))} TASKS (MODEL OUTPUTS FIRST, THEN TOP-2 SCORE, THEN TOP-2 PIXEL ACCURACY)")
    print("=" * 80)

    viz_start_total = _time.perf_counter()
    for i, tr in enumerate(sorted_tasks[:top_n]):
        task_id = tr["task_id"]
        pix = tr["pixel_accuracy_top2"]
        top2 = tr["top2_score"]
        attempted = tr["attempted"]
        print(f"\n📋 Rank {i + 1}: {task_id}")
        print(f"   Best Pixel Acc @2: {pix:.3f} | Top-2 Score: {top2:.3f} | Model output: {'✓' if attempted else '✗'}")

        task_data = challenges_data.get(task_id)
        if task_data is None and "_" in task_id and task_id.rsplit("_", 1)[-1].isdigit():
            task_data = challenges_data.get(_base_task_id(task_id))

        if isinstance(task_data, dict) and (("train" in task_data) or ("test" in task_data)):
            save_as = os.path.join(plot_output_dir, f"rank_{i + 1}_task_{task_id}.png") if can_save else None
            try:
                plot_start = _time.perf_counter()
                plot_task_with_attempts(
                    task_data,
                    task_id,
                    submission_data,
                    solutions_data,
                    pix,
                    i + 1,
                    save_location=save_as,
                )
                if can_save:
                    for item_row in item_results_by_task.get(task_id, []):
                        try:
                            item_index = int(item_row.get("item_index") or 0)
                        except Exception:
                            continue
                        item_save_as = os.path.join(plot_output_dir, f"rank_{i + 1}_task_{task_id}_item_{item_index}.png")
                        plot_task_with_attempts(
                            task_data,
                            task_id,
                            submission_data,
                            solutions_data,
                            float(item_row.get("pixel_accuracy_top2") or pix),
                            i + 1,
                            save_location=item_save_as,
                            focus_item_index=item_index,
                        )
                plot_elapsed = _time.perf_counter() - plot_start
                print(f"   ⏱️ Visualization took {plot_elapsed:.2f}s")
            except Exception as e:
                print(f"   ⚠️ Failed to visualize or save task {task_id}: {e}")
                if "no display name" in str(e).lower() or "could not connect to display" in str(e).lower():
                    print("      Hint: This might be a headless environment. Plots are saved if possible.")
        else:
            print(f"   ⚠️ Task {task_id} not found or invalid in challenges data")
    viz_total_elapsed = _time.perf_counter() - viz_start_total
    print(f"\n⏱️ Total visualization time: {viz_total_elapsed:.2f}s")

    if can_save:
        html_path = generate_html_report(
            scoring_results, data_path, submission_path, plot_output_dir, top_n, run_log_data
        )
        if html_path:
            print(f"📄 Open the HTML report in your browser: file://{os.path.abspath(html_path)}")


# ------------------------------- Granular scoring -------------------------------


def perform_granular_scoring(solutions_path: str, attempted_task_keys: list[str], granular_scoring_data: dict):
    """Optional deep-dive scoring for ensembles."""
    import tempfile

    from .submission_handler import make_submission

    print(f"\n{'=' * 70}\n🎯 GRANULAR ENSEMBLE SCORING ANALYSIS\n{'=' * 70}")

    solutions = load_solutions(solutions_path)
    if not solutions:
        print("❌ No solutions available for granular scoring")
        return

    per_run_predictions = granular_scoring_data["per_run_predictions"]
    per_model_predictions = granular_scoring_data["per_model_predictions"]
    model_paths = granular_scoring_data["model_paths_for_tracking"]
    ensemble_settings = granular_scoring_data["ensemble_settings_per_model"]

    any_run_tracking = any(s["enable_run_tracking"] for s in ensemble_settings)
    any_model_only_ensemble = any(not s["enable_model_ensemble"] for s in ensemble_settings)

    if any_run_tracking:
        print(f"\n📊 INDIVIDUAL RUN SCORES\n{'=' * 50}")
        for m_idx, model_path in enumerate(model_paths):
            if not ensemble_settings[m_idx]["enable_run_tracking"]:
                continue
            model_name = os.path.basename(model_path)
            print(f"\n🔹 Model: {model_name}")
            if m_idx not in per_run_predictions:
                continue
            for run_idx, run_preds in per_run_predictions[m_idx].items():
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
                    temp_submission_path = tmp.name
                try:
                    make_submission(run_preds, attempted_task_keys, temp_submission_path)
                    run_scores = score_submission(temp_submission_path, solutions_path, attempted_task_keys)
                    # Extract from overall_stats
                    stats = run_scores.get("overall_stats", {})
                    acc = stats.get("attempted_top2_score", 0) * 100
                    px = stats.get("attempted_pixel_accuracy_top2", 0) * 100
                    solved = int(stats.get("attempted_top2_score", 0) * stats.get("attempted_tasks", 0))
                    print(
                        f"    Run {run_idx + 1}: {solved:2d}/{len(attempted_task_keys)} tasks ({acc:5.1f}%), Pixel: {px:5.1f}%"
                    )
                finally:
                    os.unlink(temp_submission_path)

    if any_model_only_ensemble:
        print(f"\n📊 PER-MODEL SCORES\n{'=' * 50}")
        for m_idx, model_path in enumerate(model_paths):
            if ensemble_settings[m_idx]["enable_model_ensemble"]:
                continue
            model_name = os.path.basename(model_path)
            model_preds = per_model_predictions[m_idx]
            import tempfile

            from .submission_handler import make_submission

            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
                temp_submission_path = tmp.name
            try:
                make_submission(model_preds, attempted_task_keys, temp_submission_path)
                model_scores = score_submission(temp_submission_path, solutions_path, attempted_task_keys)
                # Extract from overall_stats
                stats = model_scores.get("overall_stats", {})
                acc = stats.get("attempted_top2_score", 0) * 100
                px = stats.get("attempted_pixel_accuracy_top2", 0) * 100
                solved = int(stats.get("attempted_top2_score", 0) * stats.get("attempted_tasks", 0))
                print(f"🔹 {model_name}: {solved:2d}/{len(attempted_task_keys)} tasks ({acc:5.1f}%), Pixel: {px:5.1f}%")
            finally:
                os.unlink(temp_submission_path)


# ------------------------------- Orchestration -------------------------------


def score_if_solutions_available(
    submission_path: str,
    data_path: str,
    attempted_task_keys: list[str],
    augmentation_metadata: dict | None = None,
    run_log_data: dict | None = None,
    predictions: dict[str, list] | None = None,
    granular_scoring_data: dict | None = None,
    *,
    skip_visuals: bool = False,
    scoring_result_callback: Any | None = None,
):
    """
    Main entry: run scoring if a matching solutions file exists for `data_path`.
    """
    solutions_path = get_solutions_path(data_path)
    if not solutions_path:
        print(f"\n📝 No solutions file found for scoring (based on {data_path})")
        return
    if not os.path.exists(submission_path):
        print(f"\n❌ Submission file not found: {submission_path}")
        return

    print(f"\n🔍 Solutions file found: {solutions_path}")
    print(f"📊 Scoring submission: {submission_path}")

    vote_metadata = None
    if predictions:
        print(
            f"🔍 Predictions available: {len(predictions)} tasks, {sum(len(v) for v in predictions.values())} total predictions"
        )
        from .submission_handler import extract_vote_metadata

        vote_metadata = extract_vote_metadata(predictions, attempted_task_keys)
        print(f"🗳️ Extracted vote metadata for {len(vote_metadata)} tasks")
    else:
        print("⚠️ No predictions provided - vote metadata extraction skipped")

    if granular_scoring_data:
        perform_granular_scoring(solutions_path, attempted_task_keys, granular_scoring_data)

    scoring_results = score_submission(
        submission_path,
        solutions_path,
        attempted_task_keys,
        augmentation_metadata,
        vote_metadata,
        challenges_path=data_path,
    )
    if callable(scoring_result_callback):
        scoring_result_callback(scoring_results)
    print_scoring_summary(scoring_results)
    if not skip_visuals:
        visualize_sorted_tasks_by_pixel_accuracy(
            scoring_results, data_path, submission_path, top_n=10, run_log_data=run_log_data
        )
    return scoring_results


# ============================== HTML TEMPLATES ===============================

# Shared minimal CSS/JS (unchanged behavior; compacted)
_COMMON_CSS = """
:root{--bg:#f5f5f5;--card:#fff;--text:#333;--muted:#666;--border:#ddd;--shadow:rgba(0,0,0,.1);--nav-border:#4CAF50;--accent:#4CAF50;--accent-2:#667eea;--accent-3:#764ba2;--table-head:#667eea;--table-head-2:#764ba2;--chip:#f5f5f5;--chip-border:#eee;--diff-card:#fdfdfd}
[data-theme='dark']{--bg:#111;--card:#1b1b1f;--text:#e6e6e6;--muted:#a0a0a0;--border:#2c2c34;--shadow:rgba(0,0,0,.3);--nav-border:#6dd3a6;--accent:#6dd3a6;--accent-2:#4e6aff;--accent-3:#7c4dff;--table-head:#4e6aff;--table-head-2:#7c4dff;--chip:#1f1f28;--chip-border:#2e2e38;--diff-card:#16161c}
body{font-family:'Segoe UI',Tahoma,Geneva,Verdana,sans-serif;margin:0;padding:20px;background:var(--bg);color:var(--text)}
.container{max-width:1400px;margin:0 auto;background:var(--card);padding:30px;border-radius:10px;box-shadow:0 4px 6px var(--shadow)}
.header{text-align:center;border-bottom:3px solid var(--accent);padding-bottom:20px;margin-bottom:30px}
.header h1{color:var(--accent);margin:0;font-size:2.5em}.header .subtitle{color:var(--muted);font-size:1.2em;margin:10px 0 5px 0;font-style:italic}
.navigation{position:sticky;top:20px;background:var(--card);padding:15px;border:2px solid var(--nav-border);border-radius:10px;margin-bottom:20px;box-shadow:0 2px 4px var(--shadow);display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.navigation a{color:var(--accent);text-decoration:none;margin-right:15px;font-weight:700}.navigation a:hover{text-decoration:underline}
.theme-toggle{background:var(--accent);color:#fff;border:none;border-radius:20px;padding:6px 12px;font-weight:700;cursor:pointer;box-shadow:0 2px 4px var(--shadow)}
.theme-toggle:hover{filter:brightness(1.05)}
.stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;margin-bottom:30px}
.stats-card{background:linear-gradient(135deg,var(--accent-2) 0%,var(--accent-3) 100%);color:#fff;padding:20px;border-radius:10px;box-shadow:0 4px 6px var(--shadow)}
.stats-card h3{margin:0 0 15px 0;font-size:1.3em;border-bottom:2px solid rgba(255,255,255,.3);padding-bottom:10px}
.stats-card .metric{display:flex;justify-content:space-between;margin:8px 0;font-size:1.1em}
.position-stats{background:linear-gradient(135deg,#f093fb 0%,#f5576c 100%)}
.summary-section{margin:30px 0;padding:20px;background:var(--chip);border-left:5px solid var(--accent);border-radius:0 10px 10px 0;color:var(--text)}
.task-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,620px),1fr));gap:30px;margin-top:30px}
.task-card{background:var(--card);border:2px solid var(--border);border-radius:10px;overflow:hidden;box-shadow:0 4px 6px var(--shadow);transition:.2s}
.task-card:hover{transform:translateY(-5px);box-shadow:0 8px 15px var(--shadow)}
.task-header{background:linear-gradient(135deg,#74b9ff,#0984e3);color:#fff;padding:15px;font-weight:700;font-size:1.2em}
.task-stats{padding:15px;background:var(--chip);border-bottom:1px solid var(--border)}
.task-stats .stat{display:inline-block;margin-right:20px;margin-bottom:5px}.task-stats .stat .label{font-weight:700;color:var(--muted)}.task-stats .stat .value{color:var(--text);margin-left:5px}
.task-image{text-align:center;padding:20px}.task-image img{max-width:100%;height:auto;border:1px solid var(--border);border-radius:5px}
.arc-render-note{font-size:.9em;color:var(--muted);margin:0 0 12px 0;text-align:left}
.arc-task-render{text-align:left;padding:16px;background:var(--card)}
.arc-task-overview{border:1px solid var(--border);border-radius:8px;background:var(--chip);padding:10px}
.arc-task-overview-header{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;color:var(--muted);font-size:.88em}
.arc-task-canvas-wrap{background:var(--card);border:1px solid var(--border);border-radius:6px;overflow:hidden;cursor:zoom-in}
.arc-task-canvas{display:block;width:100%;height:auto}
.arc-modal{position:fixed;inset:0;background:rgba(0,0,0,.72);z-index:1000;display:flex;align-items:stretch;justify-content:center;padding:24px}
.arc-modal[hidden]{display:none}
.arc-modal-panel{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,.45);display:flex;flex-direction:column;width:min(96vw,1800px);max-height:94vh}
.arc-modal-header{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--border);font-weight:900}
.arc-modal-header button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:6px 10px;font-weight:800;cursor:pointer}
.arc-modal-body{overflow:auto;padding:14px;background:var(--chip)}
.arc-modal-body canvas{display:block;max-width:none;background:var(--card);border:1px solid var(--border);border-radius:6px}
.arc-task-sections{display:grid;grid-template-columns:1fr;gap:16px}
.arc-section-title{font-weight:800;color:var(--text);margin:0 0 8px 0;font-size:.98em}
.arc-examples{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.arc-pair,.arc-test-item{border:1px solid var(--border);border-radius:8px;background:var(--chip);padding:10px}
.arc-pair-title,.arc-test-title{font-weight:800;color:var(--text);margin-bottom:8px;display:flex;align-items:center;justify-content:space-between;gap:8px}
.arc-grid-row{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.arc-grid-block{min-width:0}
.arc-grid-label{font-size:.8em;font-weight:800;color:var(--muted);margin:0 0 4px 0}
.arc-browser-grid{display:grid;gap:1px;align-items:start;justify-content:start;background:rgba(127,127,127,.35);border:1px solid rgba(127,127,127,.5);padding:1px;max-width:100%;overflow:auto}
.arc-browser-cell{box-sizing:border-box;position:relative;border:1px solid rgba(255,255,255,.28);min-width:8px;min-height:8px}
.arc-browser-cell.missing{background:#f5f5f5;background-image:repeating-linear-gradient(45deg,rgba(0,0,0,.25) 0 2px,rgba(255,255,255,.85) 2px 4px)}
.arc-browser-cell.wrong::after{content:"×";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);color:#d00000;font-size:12px;font-weight:950;line-height:1;text-shadow:0 0 2px #fff}
.arc-attempts{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-top:10px}
.arc-attempt-card{border:1px solid var(--border);border-radius:7px;background:var(--card);padding:8px}
.arc-attempt-meta{font-size:.78em;color:var(--muted);margin-top:5px}
.arc-test-item[hidden]{display:none}
.arc-render-empty{color:var(--muted);font-style:italic;margin:0}
.leaderboard-tools{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:15px 0;padding:14px;background:var(--chip);border:1px solid var(--border);border-radius:8px}
.leaderboard-tools label{font-weight:800;color:var(--text)}
.leaderboard-tools select{border:1px solid var(--border);border-radius:6px;background:var(--card);color:var(--text);padding:6px 8px}
.leaderboard-tools button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:7px 11px;font-weight:800;cursor:pointer}
.leaderboard-sort-level{display:inline-flex;align-items:center;gap:6px}
.leaderboard-summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:15px 0}
.leaderboard-summary-card{background:var(--chip);border:1px solid var(--border);border-radius:8px;padding:12px}
.leaderboard-summary-card strong{display:block;font-size:1.1em;margin-bottom:4px}
.leaderboard-table{width:100%;border-collapse:collapse;margin-top:15px;background:var(--card);border:1px solid var(--border)}
.leaderboard-table th{background:linear-gradient(135deg,var(--table-head) 0%,var(--table-head-2) 100%);color:#fff;padding:9px;text-align:left;font-size:.84em}
.leaderboard-table th[data-sort-key]{cursor:pointer;white-space:nowrap}
.leaderboard-table th[data-sort-key]::after{content:" ↕";font-size:.8em;opacity:.75}
.leaderboard-table th.sort-active::after{content:" " attr(data-sort-dir);opacity:1}
.leaderboard-table td{padding:8px 9px;border-top:1px solid var(--border);vertical-align:top;font-size:.86em}
.leaderboard-table tr:hover{background:var(--chip)}
.leaderboard-source{font-size:.78em;color:var(--muted);max-width:260px;overflow:hidden;text-overflow:ellipsis}
.run-card{border:1px solid var(--border);border-radius:10px;background:var(--card);box-shadow:0 3px 6px var(--shadow);margin:14px 0;overflow:hidden}
.run-header{padding:14px 18px;background:var(--chip);border-bottom:1px solid var(--border);cursor:pointer}
.run-title{font-weight:900}.run-id{font-size:.8em;color:var(--muted);margin-top:3px}
.run-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;padding:14px 18px}
.stat-item{background:var(--chip);border:1px solid var(--chip-border);border-radius:6px;padding:7px}.stat-label{color:var(--muted);margin-right:4px}.stat-value{font-weight:800}
.model-badge{display:inline-block;padding:3px 7px;margin:2px;border-radius:999px;background:var(--chip);border:1px solid var(--border);font-size:.82em}
.attempted{background:linear-gradient(135deg,#00b894,#55a3ff)}.not-attempted{background:linear-gradient(135deg,#fd79a8,#fdcb6e)}
.score-high{color:#00b894;font-weight:700}.score-medium{color:#f39c12;font-weight:700}.score-low{color:#e74c3c;font-weight:700}
.footer{text-align:center;margin-top:40px;padding:20px;border-top:2px solid var(--border);color:var(--muted);font-size:.9em}
.run-summary-table{width:100%;border-collapse:collapse;margin:20px 0;background:var(--card);border-radius:10px;overflow:hidden;box-shadow:0 4px 6px var(--shadow)}
.run-summary-table th{background:linear-gradient(135deg,var(--table-head) 0%,var(--table-head-2) 100%);color:#fff;padding:12px 8px;text-align:center;font-weight:700;font-size:.8em}
.run-summary-table td{padding:10px 6px;text-align:center;border-bottom:1px solid var(--border);font-size:.8em}
.run-summary-table tr:hover{background:var(--chip)}.run-summary-table .checkpoint-name{text-align:left;font-weight:500;max-width:160px;min-width:140px}
.run-summary-table .score-value{font-weight:700;color:#2E7D32}.delta-positive{color:#4CAF50;font-weight:700}.delta-negative{color:#f44336;font-weight:700}.delta-zero{color:var(--muted)}
.vote-counts{margin:15px 0;padding:15px;background:var(--chip);border-radius:8px;border-left:4px solid #007bff}
.vote-badge{padding:4px 8px;border-radius:12px;font-size:.85em;font-weight:700;cursor:pointer;transition:.2s;border:2px solid transparent}
.vote-badge:hover{transform:scale(1.05);border-color:var(--text)}
.vote-badge.active{outline:3px solid var(--text);outline-offset:2px}
.vote-badge.correct{background:#28a745;color:#fff;border-color:#1e7e34}
.vote-badge.one-off{background:#6f42c1;color:#fff;border-color:#5a2d91}
.vote-badge.two-off{background:#fd7e14;color:#fff;border-color:#e55100}
.vote-badge.few-off{background:#e83e8c;color:#fff;border-color:#d91a72}
.vote-badge.many-off{background:#dc3545;color:#fff;border-color:#c82333}
.vote-badge.shape-off{background:#795548;color:#fff;border-color:#5d4037}
.vote-badge.invalid{background:#6c757d;color:#fff;border-color:#5a6268}
.vote-badge.all-items{background:#263238;color:#fff;border-color:#111}
.vote-expand-btn{background:#007bff;color:#fff;border:none;padding:6px 12px;border-radius:4px;cursor:pointer;font-size:.9em;margin-top:8px}
.vote-expand-btn:hover{background:#0056b3}
.vote-details{display:none;margin-top:15px;padding:15px;background:var(--card);border-radius:6px;border:1px solid #dee2e6}
.vote-details.expanded{display:block}
.vote-detail-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:8px 0 12px 0}
.vote-detail-controls button{background:#455a64;color:#fff;border:none;border-radius:4px;padding:5px 9px;font-weight:700;cursor:pointer}
.vote-detail-controls button.active{background:#1976d2}
.vote-focus-label{font-weight:700;color:var(--muted)}
.prediction-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:15px;margin-top:15px}
.prediction-item{background:var(--chip);border:1px solid #dee2e6;border-radius:6px;padding:12px}
.prediction-header{font-weight:700;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}
.prediction-votes{background:#007bff;color:#fff;padding:2px 6px;border-radius:10px;font-size:.8em}
.prediction-grid-display{font-family:monospace;font-size:.8em;background:var(--card);padding:8px;border-radius:4px;border:1px solid #dee2e6;overflow:auto}
.mini-arc-grid{display:grid;gap:1px;justify-content:start;align-items:start}
.mini-arc-cell{width:11px;height:11px;border:1px solid rgba(128,128,128,.55);box-sizing:border-box;position:relative}
.mini-arc-cell.missing{background:#f5f5f5;background-image:repeating-linear-gradient(45deg,rgba(0,0,0,.25) 0 2px,rgba(255,255,255,.85) 2px 4px)}
.mini-arc-cell.wrong::after{content:"×";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);color:#d00000;font-size:12px;font-weight:950;line-height:1;text-shadow:0 0 2px #fff}
.prediction-meta{font-size:.82em;color:var(--muted);margin-top:6px}
.diff-explorer{margin-top:20px;background:var(--card);border:1px solid #e0e0e0;border-radius:10px;padding:20px;box-shadow:0 4px 8px var(--shadow)}
.diff-controls{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.diff-controls .control-label{font-weight:600;color:var(--text)}
.diff-controls button{background:var(--accent);color:#fff;border:none;border-radius:6px;padding:8px 12px;cursor:pointer;font-weight:700;box-shadow:0 2px 4px var(--shadow)}
.diff-controls button:disabled{background:#bdbdbd;cursor:not-allowed;box-shadow:none}
.diff-controls.depth-row button{background:#1976d2}
.diff-toolbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:10px 0}
.diff-card{border:1px solid #e0e0e0;border-radius:10px;padding:15px;background:var(--diff-card)}
.diff-card-header{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}
.diff-badge{padding:4px 10px;border-radius:999px;font-weight:700;font-size:.85em;background:#e0f2f1;color:#00695c;border:1px solid #b2dfdb}
.diff-badge.warning{background:#fff3e0;color:#ef6c00;border-color:#ffe0b2}
.diff-summary{display:flex;flex-wrap:wrap;gap:12px;font-size:.95em;margin-bottom:10px}
.diff-summary .item{padding:6px 10px;background:var(--chip);border-radius:6px;border:1px solid var(--chip-border)}
.diff-grid-wrapper{margin-top:12px}
.diff-grid-label{font-weight:700;margin-bottom:6px;color:var(--text)}
.diff-grid{display:grid;gap:4px;align-items:center}
.diff-cell{position:relative;min-width:28px;min-height:28px;border:1px solid #ddd;border-radius:4px;box-shadow:inset 0 1px 2px rgba(0,0,0,.08);display:flex;align-items:center;justify-content:center;font-weight:700;color:#1b1b1b;outline:none}
.diff-cell .cell-wrong{position:absolute;top:-4px;left:-4px;font-size:.95em;font-weight:900;color:#fff;line-height:1;background:#b00020;border:1px solid #fff;border-radius:999px;width:14px;height:14px;display:flex;align-items:center;justify-content:center;box-shadow:0 1px 4px rgba(0,0,0,.45)}
.diff-cell .cell-count{position:absolute;top:2px;right:2px;font-size:.54em;color:#fff;font-weight:900;text-shadow:none;background:#111;padding:1px 2px;border-radius:3px;border:1px solid rgba(255,255,255,.75);letter-spacing:0;line-height:1.05;max-width:20px;overflow:hidden}
.diff-cell .cell-color{position:absolute;bottom:2px;left:3px;font-size:.7em;font-weight:900;color:#fff;text-shadow:none;background:rgba(0,0,0,.65);padding:0 3px;border-radius:4px;line-height:1.15}
.diff-cell.wrong .cell-color{display:none}
.diff-cell .cell-correction{display:none}
.diff-cell.wrong .cell-correction{display:none}
.corr-swatch{width:8px;height:8px;border:1px solid #fff;border-radius:2px;display:inline-block;box-shadow:0 0 0 1px rgba(0,0,0,.35)}
.corr-swatch.missing{background-image:repeating-linear-gradient(45deg,rgba(0,0,0,.35) 0 2px,rgba(255,255,255,.8) 2px 4px)}
.corr-arrow{font-size:8px;font-weight:950;color:#fff;line-height:1}
.diff-cell.agree{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #2e7d32}
.diff-cell.wrong{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #c62828}
.diff-cell.agree.wrong{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #2e7d32,0 0 0 4px #c62828}
.diff-cell.showing-correct{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #2e7d32}
.diff-cell.showing-correct .cell-wrong{opacity:.35}
.diff-cell.showing-wrong{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #c62828}
.diff-cell.showing-wrong.agree{box-shadow:inset 0 1px 2px rgba(0,0,0,.08),0 0 0 2px #2e7d32,0 0 0 4px #c62828}
.diff-cell.toggleable{cursor:pointer}
.diff-cell.uncertain{outline:2px solid #f9a825;outline-offset:1px}
.diff-cell.uncertain .cell-count{background:#111;border-color:#ffd54f}
.diff-cell .pixel-popover{display:none;position:absolute;z-index:40;bottom:calc(100% + 10px);left:50%;transform:translateX(-50%);min-width:260px;max-width:360px;padding:10px;background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:8px;box-shadow:0 10px 28px rgba(0,0,0,.25);font-size:12px;font-weight:500;line-height:1.25;text-align:left;pointer-events:auto}
.diff-cell .pixel-popover::after{content:"";position:absolute;left:50%;top:100%;transform:translateX(-50%);border:7px solid transparent;border-top-color:var(--border)}
.diff-cell:hover .pixel-popover,.diff-cell:focus .pixel-popover{display:block}
.pixel-popover-header{display:flex;justify-content:space-between;gap:10px;align-items:flex-start;margin-bottom:6px;font-weight:800}
.pixel-popover-meta{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 8px;margin-bottom:8px;color:var(--muted)}
.pixel-selected-info{padding:7px;border:1px solid #90caf9;border-radius:6px;background:rgba(25,118,210,.12);margin-bottom:7px}
.pixel-selected-title{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:900;margin-bottom:4px}
.pixel-choice{display:grid;grid-template-columns:22px 1fr auto;gap:7px;align-items:center;padding:5px;border:1px solid var(--chip-border);border-radius:6px;background:var(--chip);margin-top:5px}
.pixel-choice.selected{border-color:#1976d2;box-shadow:0 0 0 1px #1976d2}
.pixel-choice.hidden-selected-duplicate{display:none}
.pixel-choice.correct{border-color:#1b5e20;background:rgba(76,175,80,.18);box-shadow:inset 3px 0 0 #1b5e20}
.pixel-choice.wrong{border-color:#ef9a9a}
.pixel-badge{display:inline-block;margin-left:5px;padding:1px 5px;border-radius:999px;font-size:10px;font-weight:900;text-transform:uppercase;vertical-align:1px}
.pixel-badge.correct-answer{background:#1b5e20;color:#fff}
.pixel-swatch{width:20px;height:20px;border-radius:4px;border:1px solid rgba(0,0,0,.25)}
.pixel-swatch.missing{background-image:repeating-linear-gradient(45deg,rgba(0,0,0,.35) 0 3px,rgba(255,255,255,.8) 3px 6px)}
.pixel-choice-title{font-weight:800;color:var(--text)}
.pixel-choice-sub{font-size:11px;color:var(--muted)}
.pixel-confidence{min-width:54px;text-align:right;font-weight:800;color:var(--text)}
.pixel-confidence-bar{grid-column:2 / 4;height:4px;background:rgba(127,127,127,.25);border-radius:999px;overflow:hidden}
.pixel-confidence-bar span{display:block;height:100%;background:#1976d2;border-radius:999px}
.diff-legend{font-size:.9em;color:var(--muted);margin-top:6px}
.diff-note{margin-top:8px;color:var(--muted);font-size:.9em}
"""

_COMMON_JS = """
(function(){const KEY='arc-theme';function applyTheme(t){document.documentElement.setAttribute('data-theme',t);}const stored=localStorage.getItem(KEY);if(stored){applyTheme(stored);}window.toggleTheme=function(){const current=document.documentElement.getAttribute('data-theme')==='dark'?'dark':'light';const next=current==='dark'?'light':'dark';applyTheme(next);localStorage.setItem(KEY,next);const btn=document.getElementById('theme-toggle');if(btn){btn.textContent=next==='dark'?'☀️ Light Mode':'🌙 Dark Mode';}if(window.redrawAllArcTaskCards){setTimeout(window.redrawAllArcTaskCards,0);}};window.setThemeButtonLabel=function(){const btn=document.getElementById('theme-toggle');if(btn){const current=document.documentElement.getAttribute('data-theme')==='dark';btn.textContent=current?'☀️ Light Mode':'🌙 Dark Mode';}};document.addEventListener('DOMContentLoaded',()=>{setThemeButtonLabel();});})();
function scrollToTask(taskId){const el=document.getElementById('task-'+taskId);if(el){el.scrollIntoView({behavior:'smooth',block:'center'});el.style.background='#fffacd';setTimeout(()=>{el.style.background='';},2000);}}
function toggleVoteDetails(taskId){const d=document.getElementById('vote-details-'+taskId);const b=document.getElementById('vote-expand-btn-'+taskId);if(d.classList.contains('expanded')){d.classList.remove('expanded');b.textContent='Show All Predictions';}else{d.classList.add('expanded');b.textContent='Hide Predictions';}}
function selectTaskItemFocus(taskId,itemIndex){const card=document.getElementById('task-'+taskId);if(!card)return;const idx=String(itemIndex);card.querySelectorAll('.vote-badge[data-item-index]').forEach(btn=>btn.classList.toggle('active',btn.getAttribute('data-item-index')===idx));const label=card.querySelector('.vote-focus-label');if(label){label.textContent=idx==='all'?'Viewing all test items':'Viewing item '+idx;}card.setAttribute('data-active-item',idx);redrawArcTaskCard(card);filterPredictionCards(taskId);}
function filterPredictionCards(taskId){const card=document.getElementById('task-'+taskId);if(!card)return;const idx=card.getAttribute('data-active-item')||'all';card.querySelectorAll('.prediction-item[data-item-index]').forEach(el=>{const show=idx==='all'||el.getAttribute('data-item-index')===idx;el.style.display=show?'':'none';});}
function sortPredictionCards(taskId,mode){const card=document.getElementById('task-'+taskId);if(!card)return;const grid=card.querySelector('.prediction-grid');if(!grid)return;const cards=Array.from(grid.querySelectorAll('.prediction-item[data-item-index]'));cards.sort((a,b)=>{if(mode==='pixel'){const d=(parseFloat(b.dataset.pixel||'0')-parseFloat(a.dataset.pixel||'0'));if(Math.abs(d)>1e-12)return d;}const v=(parseFloat(b.dataset.votes||'0')-parseFloat(a.dataset.votes||'0'));if(Math.abs(v)>1e-12)return v;return (parseFloat(a.dataset.rank||'999999')-parseFloat(b.dataset.rank||'999999'));});cards.forEach(el=>grid.appendChild(el));card.querySelectorAll('.vote-sort-btn').forEach(btn=>btn.classList.toggle('active',btn.getAttribute('data-sort')===mode));card.setAttribute('data-sort-mode',mode);filterPredictionCards(taskId);}
function arcEscape(value){return String(value??'').replace(/[&<>"']/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]||ch));}
function arcColor(value){const palette=["#000000","#1f77b4","#d62728","#2ca02c","#ffbf00","#7f7f7f","#9467bd","#ff7f0e","#17becf","#8c564b","#fafafa"];const n=Number(value);return Number.isFinite(n)&&n>=0&&n<=9?palette[n]:palette[10];}
function arcRows(grid){return Array.isArray(grid)?grid.filter(row=>Array.isArray(row)):[];}
function arcShape(grid){const rows=arcRows(grid);return {rows:rows.length,cols:rows.reduce((m,row)=>Math.max(m,row.length),0)};}
function arcValue(rows,r,c){return r>=0&&r<rows.length&&c>=0&&c<rows[r].length?{ok:true,value:rows[r][c]}:{ok:false,value:null};}
function arcThemeColors(){const dark=document.documentElement.getAttribute('data-theme')==='dark';return dark?{bg:'#1b1b1f',panel:'#202028',text:'#e6e6e6',muted:'#a0a0a0',border:'#3a3a44',wrong:'#ff5252'}:{bg:'#ffffff',panel:'#f7f7f9',text:'#222222',muted:'#666666',border:'#c7c7c7',wrong:'#d00000'};}
function arcGridSpec(grid,label,correct){return {grid:grid,label:label,correct:correct};}
function arcColumn(title,top,bottom){return {title:title,top:top,bottom:bottom};}
function arcTaskColumns(data,focus){const cols=[];(data.train||[]).forEach((pair,idx)=>{cols.push(arcColumn('Train '+(idx+1),arcGridSpec(pair.input,'Input',null),arcGridSpec(pair.output,'Output',null)));});let tests=Array.isArray(data.test)?data.test:[];if(focus&&focus!=='all'){tests=tests.filter(item=>String(item.item_index)===String(focus));}tests.forEach(item=>{const n=Number(item.item_index)+1;cols.push(arcColumn('Test '+n,arcGridSpec(item.input,'Input',null),arcGridSpec(item.expected,item.has_expected?'Expected':'Expected unavailable',null)));const attempts=Array.isArray(item.attempts)?item.attempts:[];for(let i=0;i<attempts.length;i+=2){const a=attempts[i];const b=attempts[i+1];cols.push(arcColumn((a?a.label:'Attempt')+(b?' / '+b.label:''),a?arcGridSpec(a.grid,a.label,item.expected):null,b?arcGridSpec(b.grid,b.label,item.expected):null));}});return cols;}
function arcCanvasLayout(cols,cell){const pad=12,gap=14,innerGap=8,titleH=18,labelH=14;let topH=20,bottomH=20;const widths=cols.map(col=>{const ts=col.top?arcShape(col.top.grid):{rows:0,cols:0};const bs=col.bottom?arcShape(col.bottom.grid):{rows:0,cols:0};topH=Math.max(topH,ts.rows*cell);bottomH=Math.max(bottomH,bs.rows*cell);return Math.max(34,ts.cols*cell,bs.cols*cell);});const width=pad*2+widths.reduce((a,b)=>a+b,0)+Math.max(0,widths.length-1)*gap;const height=pad+titleH+labelH+topH+innerGap+labelH+bottomH+pad;return {pad,gap,innerGap,titleH,labelH,topH,bottomH,widths,width:Math.max(width,260),height:Math.max(height,120)};}
function drawArcGridCanvas(ctx,spec,x,y,w,maxH,cell,colors){ctx.fillStyle=colors.muted;ctx.font='700 11px Segoe UI, sans-serif';ctx.fillText(spec?spec.label:'n/a',x,y-4);if(!spec||!Array.isArray(spec.grid)){ctx.fillStyle=colors.muted;ctx.fillText('n/a',x,y+14);return;}const rows=arcRows(spec.grid);const trueRows=arcRows(spec.correct);const shape=arcShape(spec.grid);const trueShape=arcShape(spec.correct);const rowCount=Math.max(shape.rows,trueShape.rows,1);const colCount=Math.max(shape.cols,trueShape.cols,1);const gridW=colCount*cell;const startX=x+Math.max(0,(w-gridW)/2);for(let r=0;r<rowCount;r++){for(let c=0;c<colCount;c++){const pv=arcValue(rows,r,c);const tv=arcValue(trueRows,r,c);const cx=startX+c*cell;const cy=y+r*cell;ctx.fillStyle=pv.ok?arcColor(pv.value):'#fafafa';ctx.fillRect(cx,cy,cell,cell);ctx.strokeStyle=colors.border;ctx.lineWidth=0.6;ctx.strokeRect(cx,cy,cell,cell);if(trueRows.length&&(pv.ok!==tv.ok||pv.value!==tv.value)){ctx.strokeStyle=colors.wrong;ctx.lineWidth=Math.max(1,cell/8);ctx.beginPath();ctx.moveTo(cx+2,cy+2);ctx.lineTo(cx+cell-2,cy+cell-2);ctx.moveTo(cx+cell-2,cy+2);ctx.lineTo(cx+2,cy+cell-2);ctx.stroke();}}}if(rowCount*cell<maxH){ctx.strokeStyle=colors.border;ctx.strokeRect(startX,y,gridW,rowCount*cell);}}
function drawArcTaskCanvas(canvas,data,opts){const focus=opts&&opts.focus?opts.focus:'all';const cell=opts&&opts.cell?opts.cell:8;const fit=!(opts&&opts.full);const cols=arcTaskColumns(data,focus);const colors=arcThemeColors();const layout=arcCanvasLayout(cols.length?cols:[arcColumn('No task data',null,null)],cell);const dpr=window.devicePixelRatio||1;canvas.width=Math.ceil(layout.width*dpr);canvas.height=Math.ceil(layout.height*dpr);canvas.style.width=fit?'100%':layout.width+'px';canvas.style.height=fit?'auto':layout.height+'px';const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle=colors.bg;ctx.fillRect(0,0,layout.width,layout.height);let x=layout.pad;ctx.font='800 12px Segoe UI, sans-serif';cols.forEach((col,i)=>{const cw=layout.widths[i];ctx.fillStyle=colors.panel;ctx.fillRect(x-5,layout.pad-5,cw+10,layout.height-layout.pad*2+10);ctx.strokeStyle=colors.border;ctx.strokeRect(x-5,layout.pad-5,cw+10,layout.height-layout.pad*2+10);ctx.fillStyle=colors.text;ctx.font='800 12px Segoe UI, sans-serif';ctx.fillText(col.title,x,layout.pad+10);const topY=layout.pad+layout.titleH+layout.labelH;drawArcGridCanvas(ctx,col.top,x,topY,cw,layout.topH,cell,colors);const bottomY=topY+layout.topH+layout.innerGap+layout.labelH;drawArcGridCanvas(ctx,col.bottom,x,bottomY,cw,layout.bottomH,cell,colors);x+=cw+layout.gap;});if(!cols.length){ctx.fillStyle=colors.muted;ctx.font='14px Segoe UI, sans-serif';ctx.fillText('No task data available',layout.pad,layout.pad+24);}}
function redrawArcTaskRoot(root){if(!root||!root.__arcTaskData)return;const canvas=root.querySelector('.arc-task-canvas');if(!canvas)return;const card=root.closest('.task-card');const focus=card?card.getAttribute('data-active-item')||'all':'all';drawArcTaskCanvas(canvas,root.__arcTaskData,{cell:8,focus:focus});}
function redrawArcTaskCard(card){if(!card)return;const root=card.querySelector('.arc-task-render');redrawArcTaskRoot(root);}
window.redrawAllArcTaskCards=function(){document.querySelectorAll('.arc-task-render').forEach(root=>redrawArcTaskRoot(root));};
function ensureArcModal(){let modal=document.getElementById('arc-modal');if(modal)return modal;modal=document.createElement('div');modal.id='arc-modal';modal.className='arc-modal';modal.hidden=true;modal.innerHTML="<div class='arc-modal-panel'><div class='arc-modal-header'><span id='arc-modal-title'>Task overview</span><button type='button' id='arc-modal-close'>Close</button></div><div class='arc-modal-body'><canvas id='arc-modal-canvas'></canvas></div></div>";document.body.appendChild(modal);modal.addEventListener('click',ev=>{if(ev.target===modal)modal.hidden=true;});modal.querySelector('#arc-modal-close').addEventListener('click',()=>{modal.hidden=true;});return modal;}
function openArcTaskModal(root){if(!root||!root.__arcTaskData)return;const modal=ensureArcModal();const card=root.closest('.task-card');const focus=card?card.getAttribute('data-active-item')||'all':'all';const title=modal.querySelector('#arc-modal-title');if(title){title.textContent=(root.__arcTaskData.task_id||'Task')+(focus&&focus!=='all'?' - item '+focus:'');}drawArcTaskCanvas(modal.querySelector('#arc-modal-canvas'),root.__arcTaskData,{cell:16,focus:focus,full:true});modal.hidden=false;}
function renderArcTaskCards(){document.querySelectorAll('.arc-task-render').forEach(root=>{const target=root.querySelector('.arc-task-browser');const dataEl=root.querySelector('.arc-task-data');if(!target||!dataEl||root.dataset.rendered==='1')return;let data=null;try{data=JSON.parse(dataEl.textContent||'{}');}catch(e){target.innerHTML="<p class='arc-render-empty'>Could not parse task render data.</p>";return;}root.__arcTaskData=data;target.innerHTML="<p class='arc-render-note'>Rendered in the browser from embedded ARC grid data. No per-item PNGs are generated.</p><div class='arc-task-overview'><div class='arc-task-overview-header'><span>Scaled task overview</span><span>Click to expand</span></div><div class='arc-task-canvas-wrap'><canvas class='arc-task-canvas'></canvas></div></div>";const canvas=target.querySelector('.arc-task-canvas');canvas.addEventListener('click',()=>openArcTaskModal(root));root.dataset.rendered='1';redrawArcTaskRoot(root);});}
function initLeaderboardFilters(){const table=document.getElementById('leaderboard-table');if(!table)return;const tbody=table.querySelector('tbody');const modelSel=document.getElementById('leaderboard-model-filter');const dataSel=document.getElementById('leaderboard-dataset-filter');const countEl=document.getElementById('leaderboard-visible-count');const sortKeys=new Set(['date','top2','top1','topmax','pixel2','items','itemcoverage','tasks','taskcoverage','duration']);function applyFilters(){const m=modelSel?modelSel.value:'__all__';const d=dataSel?dataSel.value:'__all__';let visible=0;table.querySelectorAll('tbody tr').forEach(row=>{const ok=(m==='__all__'||row.dataset.model===m)&&(d==='__all__'||row.dataset.dataset===d);row.style.display=ok?'':'none';if(ok)visible++;});if(countEl)countEl.textContent=String(visible);}function sortValue(row,key){if(key==='date'){const t=Date.parse(row.dataset.date||'');return Number.isFinite(t)?t:0;}if(sortKeys.has(key)){const n=parseFloat(row.dataset[key]||'0');return Number.isFinite(n)?n:0;}return String(row.dataset[key]||'').toLowerCase();}function readSortLevels(){const levels=[];for(let i=1;i<=3;i++){const key=document.getElementById('leaderboard-sort-'+i);const dir=document.getElementById('leaderboard-sort-dir-'+i);if(key&&dir&&key.value&&key.value!=='none'){levels.push({key:key.value,dir:dir.value==='asc'?'asc':'desc'});}}return levels.length?levels:[{key:'top2',dir:'desc'},{key:'pixel2',dir:'desc'},{key:'date',dir:'desc'}];}function applySort(levels){if(!tbody)return;const rows=Array.from(tbody.querySelectorAll('tr'));rows.sort((a,b)=>{for(const level of levels){const av=sortValue(a,level.key);const bv=sortValue(b,level.key);let cmp=0;if(typeof av==='number'&&typeof bv==='number'){cmp=av===bv?0:(av<bv?-1:1);}else{cmp=String(av).localeCompare(String(bv));}if(cmp!==0)return level.dir==='asc'?cmp:-cmp;}return 0;});rows.forEach(row=>tbody.appendChild(row));table.querySelectorAll('th[data-sort-key]').forEach(th=>{const active=levels[0]&&th.dataset.sortKey===levels[0].key;th.classList.toggle('sort-active',!!active);if(active){th.setAttribute('data-sort-dir',levels[0].dir==='asc'?'↑':'↓');}else{th.removeAttribute('data-sort-dir');}});applyFilters();}if(modelSel)modelSel.addEventListener('change',applyFilters);if(dataSel)dataSel.addEventListener('change',applyFilters);const applyBtn=document.getElementById('leaderboard-apply-sort');if(applyBtn)applyBtn.addEventListener('click',()=>applySort(readSortLevels()));table.querySelectorAll('th[data-sort-key]').forEach(th=>{th.addEventListener('click',()=>{const key=th.dataset.sortKey;const dir=th.getAttribute('data-sort-dir')==='↓'?'asc':'desc';const s1=document.getElementById('leaderboard-sort-1');const d1=document.getElementById('leaderboard-sort-dir-1');if(s1)s1.value=key;if(d1)d1.value=dir;applySort(readSortLevels());});});applySort(readSortLevels());}
document.addEventListener('DOMContentLoaded',()=>{renderArcTaskCards();initLeaderboardFilters();document.querySelectorAll('.task-card[data-active-item]').forEach(card=>{const taskId=card.id?card.id.replace(/^task-/,''):'';if(taskId){filterPredictionCards(taskId);}});});
"""


def _html_shell(title: str, body_html: str, width_1600: bool = False) -> str:
    """Thin wrapper to assemble a full HTML page."""
    container_css = _COMMON_CSS if not width_1600 else _COMMON_CSS.replace("max-width:1400px", "max-width:1600px")
    head = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        f"<title>{title}</title><style>{container_css}</style>"
        f"<script>{_COMMON_JS}</script></head><body>"
    )
    return head + body_html + "</body></html>"


# ----------------------------- Tiny render helpers ----------------------------


def _nav_links() -> str:
    return (
        "<div class='navigation'>"
        "<a href='leaderboard.html'>🏆 Run Leaderboard</a>"
        "<a href='item_diff_explorer.html'>🧭 Item Diff Explorer</a>"
        "<a href='#run-summary'>⏱️ Run Progress Summary</a>"
        "<a href='#overall-stats'>📊 Overall Statistics</a>"
        "<a href='#augmentation-stats'>🔄 Augmentation Stats</a>"
        "<a href='#filtering-stats'>🔍 Filtering Stats</a>"
        "<a href='#position-stats'>📈 Position Statistics</a>"
        "<a href='#task-details'>🎨 Task Details</a>"
        "<button id='theme-toggle' class='theme-toggle' onclick='toggleTheme()'>🌙 Dark Mode</button>"
        "</div>"
    )


def _page_header(title: str, subtitle: str) -> str:
    return (
        "<div class='header'>"
        f"<h1>{title}</h1>"
        f"<p class='subtitle'>{subtitle}</p>"
        f"<p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>"
        "</div>"
    )


def _metric_row(label: str, value_html: str) -> str:
    return f"<div class='metric'><span class='label'>{label}</span><span class='value'>{value_html}</span></div>"


def _stats_card(title: str, metrics_html: str, extra_classes: str = "") -> str:
    cls = "stats-card" + (f" {extra_classes}" if extra_classes else "")
    return f"<div class='{cls}'><h3>{title}</h3>{metrics_html}</div>"


def _wrap_container(inner: str) -> str:
    return f"<div class='container'>{inner}</div>"


def _footer(note_html: str) -> str:
    return f"<div class='footer'>{note_html}</div>"


def _json_for_script(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str).replace("</", "<\\/")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return default


def _display_basename(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return Path(text).name or text
    except Exception:
        return text


def _clean_leaderboard_label(value: Any, *, fallback: str) -> str:
    text = str(value or "").strip()
    if not text:
        return fallback
    text = text.replace(".json", "")
    text = text.replace("_challenges", "").replace("_solutions", "")
    return text[:140]


def _infer_dataset_label_from_text(text: str, score: dict | None = None) -> str:
    import re

    t = text.lower()
    patterns = [
        (r"arc[-_ ]?1[._-]?5.*hard[-_ ]?11|arc15.*hard11", "ARC 1.5 hard 11"),
        (r"arc[-_ ]?2.*(?:holdout|eval|hard).*30|arc2.*(?:holdout|eval|hard).*30|arc2[_-]?30", "ARC 2 holdout 30"),
        (r"arc[-_ ]?hard[-_ ]?10|hard10", "ARC hard 10"),
        (r"arc[-_ ]?agi[-_ ]?2", "ARC-AGI-2"),
        (r"arc[-_ ]?agi[-_ ]?1", "ARC-AGI-1"),
    ]
    for pattern, label in patterns:
        if re.search(pattern, t):
            return label
    if score:
        total = score.get("total_tasks") or score.get("loaded_tasks")
        cases = score.get("num_test_cases") or score.get("attempted_tasks")
        if total or cases:
            return f"tasks {total or '?'} / items {cases or '?'}"
    return "Unknown dataset"


def _infer_run_model_label(log: dict, source_path: str = "") -> str:
    models = log.get("models")
    if isinstance(models, list) and models:
        names = []
        for model in models[:3]:
            if isinstance(model, dict):
                names.append(
                    model.get("model_basename")
                    or _display_basename(model.get("model_path"))
                    or _display_basename(model.get("path"))
                )
        names = [n for n in names if n]
        if names:
            suffix = f" +{len(models) - 3}" if len(models) > 3 else ""
            return " / ".join(names) + suffix
    for key in ("model_basename", "model_name", "model_path", "checkpoint"):
        if log.get(key):
            return _display_basename(log.get(key))
    title = log.get("run_title") or log.get("title")
    if title:
        return _clean_leaderboard_label(title, fallback="Unknown model")
    return _display_basename(source_path) or "Unknown model"


def _infer_run_dataset_label(log: dict, source_path: str = "", score: dict | None = None) -> str:
    for key in ("dataset", "dataset_name", "data_path", "challenges_path"):
        if log.get(key):
            return _infer_dataset_label_from_text(str(log.get(key)), score)
    cfg = log.get("config") or {}
    if isinstance(cfg, dict):
        for key in ("dataset", "dataset_name", "data_path", "DATA_PATH"):
            if cfg.get(key):
                return _infer_dataset_label_from_text(str(cfg.get(key)), score)
    text = " ".join(str(x or "") for x in (log.get("run_title"), log.get("title"), source_path))
    return _infer_dataset_label_from_text(text, score)


def _leaderboard_row_from_score(
    *,
    run_id: str,
    title: str,
    model: str,
    dataset: str,
    score: dict,
    status: str,
    duration: Any,
    generated: Any,
    source_path: str,
) -> dict[str, Any] | None:
    if not isinstance(score, dict):
        return None
    top2 = score.get("overall_top2_score", score.get("top2_score"))
    top1 = score.get("overall_top1_score", score.get("top1_score"))
    topmax = score.get("overall_top_max_score", score.get("top_max_score"))
    pix2 = score.get("overall_pixel_accuracy_top2", score.get("pixel_acc_top2"))
    pix1 = score.get("overall_pixel_accuracy_top1", score.get("pixel_acc_top1"))
    task_total = score.get("total_tasks") or score.get("loaded_tasks")
    task_attempted = score.get("attempted_tasks")
    item_total = score.get("total_items") or score.get("loaded_items") or score.get("num_test_cases")
    item_attempted = score.get("attempted_items") or score.get("num_test_cases")
    total = task_total or item_total
    attempted = task_attempted or item_attempted
    if top2 is None and top1 is None and topmax is None and pix2 is None:
        return None
    return {
        "run_id": str(run_id or _display_basename(source_path) or "unknown"),
        "title": _clean_leaderboard_label(title, fallback="Untitled run"),
        "model": _clean_leaderboard_label(model, fallback="Unknown model"),
        "dataset": _clean_leaderboard_label(dataset, fallback="Unknown dataset"),
        "top1": _safe_float(top1),
        "top2": _safe_float(top2),
        "top_max": _safe_float(topmax if topmax is not None else top2),
        "pixel_top1": _safe_float(pix1),
        "pixel_top2": _safe_float(pix2),
        "attempted": _safe_int(attempted),
        "total": _safe_int(total),
        "task_attempted": _safe_int(task_attempted),
        "task_total": _safe_int(task_total),
        "item_attempted": _safe_int(item_attempted),
        "item_total": _safe_int(item_total),
        "duration": _safe_float(duration),
        "status": str(status or "unknown"),
        "generated": str(generated or ""),
        "source_path": source_path,
    }


def _leaderboard_rows_from_run_log(log: dict, source_path: str = "") -> list[dict[str, Any]]:
    scoring = log.get("scoring_results") if isinstance(log.get("scoring_results"), dict) else {}
    stats = (scoring.get("overall_stats") if isinstance(scoring, dict) else None) or log.get("overall_stats") or {}
    model = _infer_run_model_label(log, source_path)
    dataset = _infer_run_dataset_label(log, source_path, stats)
    row = _leaderboard_row_from_score(
        run_id=log.get("run_id") or _display_basename(source_path),
        title=log.get("run_title") or log.get("title") or _display_basename(source_path),
        model=model,
        dataset=dataset,
        score=stats,
        status=log.get("status") or "unknown",
        duration=log.get("total_duration"),
        generated=log.get("end_time_formatted") or log.get("start_time_formatted"),
        source_path=source_path,
    )
    if row:
        return [row]

    rows: list[dict[str, Any]] = []
    for model_entry in log.get("models") or []:
        if not isinstance(model_entry, dict):
            continue
        model_name = model_entry.get("model_basename") or _display_basename(model_entry.get("model_path")) or model
        for run in model_entry.get("runs") or []:
            if not isinstance(run, dict):
                continue
            run_score = {
                "top2_score": run.get("final_score", run.get("score")),
                "top1_score": run.get("final_score", run.get("score")),
                "top_max_score": run.get("final_score", run.get("score")),
                "total_tasks": run.get("total_tasks"),
                "attempted_tasks": run.get("active_tasks_after") or run.get("total_tasks"),
            }
            row = _leaderboard_row_from_score(
                run_id=f"{log.get('run_id') or _display_basename(source_path)}:{run.get('run_number', len(rows) + 1)}",
                title=f"{log.get('run_title') or _display_basename(source_path)} run {run.get('run_number', len(rows) + 1)}",
                model=model_name,
                dataset=_infer_run_dataset_label(log, source_path, run_score),
                score=run_score,
                status=model_entry.get("status") or log.get("status") or "unknown",
                duration=run.get("duration"),
                generated=log.get("start_time_formatted"),
                source_path=source_path,
            )
            if row:
                rows.append(row)
    return rows


def _leaderboard_rows_from_grid_report(report: dict, source_path: str = "") -> list[dict[str, Any]]:
    title = report.get("title") or _display_basename(source_path)
    rows: list[dict[str, Any]] = []
    for combo in report.get("combinations") or []:
        if not isinstance(combo, dict):
            continue
        score = combo.get("score") if isinstance(combo.get("score"), dict) else {}
        combo_title = combo.get("run_title") or f"{title} combo {combo.get('combination_id', len(rows))}"
        model = _infer_run_model_label({"run_title": combo_title, "title": title}, source_path)
        dataset = _infer_dataset_label_from_text(" ".join(str(x or "") for x in (title, combo_title, source_path)), score)
        row = _leaderboard_row_from_score(
            run_id=combo.get("run_id") or f"{report.get('run_id') or _display_basename(source_path)}:{combo.get('combination_id', len(rows))}",
            title=combo_title,
            model=model,
            dataset=dataset,
            score=score,
            status=combo.get("status") or "unknown",
            duration=combo.get("duration_sec"),
            generated=report.get("generated") or report.get("generated_at"),
            source_path=source_path,
        )
        if row:
            rows.append(row)
    return rows


def _leaderboard_rows_from_result_file(path: Path) -> list[dict[str, Any]]:
    try:
        if path.stat().st_size > _safe_int(os.environ.get("ARC_LEADERBOARD_MAX_FILE_MB"), 50) * 1024 * 1024:
            return []
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    source = str(path)
    if isinstance(data, dict) and isinstance(data.get("combinations"), list):
        return _leaderboard_rows_from_grid_report(data, source)
    if isinstance(data, dict):
        return _leaderboard_rows_from_run_log(data, source)
    return []


def _leaderboard_candidate_files(output_dir: str) -> list[Path]:
    max_files = _safe_int(os.environ.get("ARC_LEADERBOARD_MAX_FILES"), 2000)
    seen: set[str] = set()
    files: list[Path] = []

    def add_path(path: Path) -> None:
        if len(files) >= max_files:
            return
        try:
            key = str(path.resolve())
        except Exception:
            key = str(path)
        if key in seen or not path.is_file():
            return
        seen.add(key)
        files.append(path)

    def add_glob(root: Path, pattern: str) -> None:
        if len(files) >= max_files or not root.exists():
            return
        try:
            matches = list(root.glob(pattern))
        except Exception:
            return
        matches.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        for p in matches:
            add_path(p)
            if len(files) >= max_files:
                break

    env_globs = os.environ.get("ARC_LEADERBOARD_RESULT_GLOBS", "")
    for raw in [p for p in env_globs.split(os.pathsep) if p.strip()]:
        pattern = raw.strip()
        try:
            import glob as _glob

            for match in sorted(_glob.glob(pattern, recursive=True), reverse=True):
                add_path(Path(match))
                if len(files) >= max_files:
                    break
        except Exception:
            continue

    cwd = Path.cwd()
    add_glob(cwd / "run_logs", "run_*.json")
    add_glob(cwd / "logs" / "run_logs", "run_*.json")
    add_glob(cwd / "benchmark_results", "**/logs/run_logs/run_*.json")
    add_glob(cwd / "artifacts", "**/logs/run_logs/run_*.json")
    add_glob(cwd / "test_reports", "*.json")

    out = Path(output_dir).resolve()
    for parent in [out, *list(out.parents)[:6]]:
        add_glob(parent / "logs" / "run_logs", "run_*.json")
        add_glob(parent / "run_logs", "run_*.json")
        add_glob(parent / "test_reports", "*.json")
    return files


def load_leaderboard_result_rows(output_dir: str, current_run_log_data: dict | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if current_run_log_data:
        rows.extend(_leaderboard_rows_from_run_log(current_run_log_data, "current_run"))
    for path in _leaderboard_candidate_files(output_dir):
        rows.extend(_leaderboard_rows_from_result_file(path))

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("run_id")), str(row.get("source_path")))
        existing = deduped.get(key)
        if not existing or _safe_float(row.get("top2")) >= _safe_float(existing.get("top2")):
            deduped[key] = row
    return sorted(
        deduped.values(),
        key=lambda r: (
            -_safe_float(r.get("top2")),
            -_safe_float(r.get("top_max")),
            -_safe_float(r.get("pixel_top2")),
            str(r.get("generated") or ""),
        ),
    )


# -------------------------- Leaderboard templates -----------------------------


def _render_run_card(rank: int, run_log: dict) -> str:
    run_id = run_log.get("run_id", "unknown")
    run_title = run_log.get("run_title", "Unknown Run")
    status = run_log.get("status", "unknown")
    start_time = run_log.get("start_time_formatted") or "Unknown"
    scoring = run_log.get("scoring_results") or {}
    stats = scoring.get("overall_stats", {}) if scoring else {}
    top2 = stats.get("overall_top2_score", 0.0)
    top1 = stats.get("overall_top1_score", 0.0)
    attempted = stats.get("attempted_tasks", 0)
    total = stats.get("total_tasks", 0)
    duration = run_log.get("total_duration", 0.0)
    duration_str = f"{duration / 60:.1f} min" if duration else "Unknown"
    env = (run_log.get("environment") or "unknown").title()
    test_mode = run_log.get("test_mode", False)
    model_names = [os.path.basename(m.get("model_path", "")) for m in run_log.get("models", [])]
    rank_cls = "rank-1" if rank == 1 else "rank-2" if rank == 2 else "rank-3" if rank == 3 else ""
    status_cls = f"status-{status}"

    models_html = (
        "".join(f"<span class='model-badge'>{n}</span>" for n in model_names) or "<span class='model-badge'>None</span>"
    )
    header = (
        f"<div class='run-header' onclick=\"window.open('run_details_{run_id}.html','_blank')\">"
        f"<div class='run-title'>Rank {rank}: {run_title}</div>"
        f"<div class='run-id'>ID: {run_id}</div>"
        f"<span style='float:right;'>📅 {start_time[:16] if start_time != 'Unknown' else 'Unknown'} | 🎯 {top2:.3f} | ⏱️ {duration_str}</span>"
        "</div>"
    )

    def stat(label: str, value: str) -> str:
        return (
            f"<div class='stat-item'><span class='stat-label'>{label}:</span>"
            f"<span class='stat-value'>{value}</span></div>"
        )
    stats_html = (
        "<div class='run-stats'>"
        + stat("Top-2 Score", f"{top2:.3f} ({top2 * 100:.1f}%)")
        + stat("Top-1 Score", f"{top1:.3f} ({top1 * 100:.1f}%)")
        + stat("Tasks Attempted", f"{attempted}/{total}")
        + stat("Status", status.title())
        + stat("Environment", f"{env} {'(Test Mode)' if test_mode else '(Production)'}")
        + stat("Duration", duration_str)
        + "</div>"
    )

    return (
        f"<div class='run-card {rank_cls} {status_cls}'>"
        f"{header}{stats_html}"
        f"<div style='padding:0 20px 20px;'><div class='model-list'><strong>Models:</strong> {models_html}</div></div>"
        f"</div>"
    )


def generate_leaderboard_html(run_logs_list: list[dict], output_dir: str) -> str | None:
    if not run_logs_list:
        print("⚠️ No run logs found for leaderboard generation")
        return None

    rows: list[dict[str, Any]] = []
    for entry in run_logs_list:
        if isinstance(entry, dict) and "top2" in entry and "model" in entry:
            rows.append(entry)
        elif isinstance(entry, dict):
            rows.extend(_leaderboard_rows_from_run_log(entry, "run_log"))
    if not rows:
        print("⚠️ No scored result rows found for leaderboard generation")
        return None

    rows = sorted(
        rows,
        key=lambda r: (
            -_safe_float(r.get("top2")),
            -_safe_float(r.get("top_max")),
            -_safe_float(r.get("pixel_top2")),
            str(r.get("generated") or ""),
        ),
    )
    models = sorted({str(r.get("model") or "Unknown model") for r in rows})
    datasets = sorted({str(r.get("dataset") or "Unknown dataset") for r in rows})
    best_by_model: dict[str, dict[str, Any]] = {}
    best_by_dataset: dict[str, dict[str, Any]] = {}
    for row in rows:
        model = str(row.get("model") or "Unknown model")
        dataset = str(row.get("dataset") or "Unknown dataset")
        if model not in best_by_model or _safe_float(row.get("top2")) > _safe_float(best_by_model[model].get("top2")):
            best_by_model[model] = row
        if dataset not in best_by_dataset or _safe_float(row.get("top2")) > _safe_float(best_by_dataset[dataset].get("top2")):
            best_by_dataset[dataset] = row

    def options(values: list[str]) -> str:
        return "<option value='__all__'>All</option>" + "".join(
            f"<option value='{html.escape(v, quote=True)}'>{html.escape(v)}</option>" for v in values
        )

    def fmt_time(seconds: Any) -> str:
        value = _safe_float(seconds)
        if value <= 0:
            return ""
        if value >= 3600:
            return f"{value / 3600:.2f} h"
        if value >= 60:
            return f"{value / 60:.1f} min"
        return f"{value:.1f} s"

    def fmt_date(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        return text.replace("T", " ")[:19]

    def ratio(attempted: int, total: int) -> float:
        return (attempted / total) if total else float(attempted)

    def table_row(rank: int, row: dict[str, Any]) -> str:
        model = str(row.get("model") or "Unknown model")
        dataset = str(row.get("dataset") or "Unknown dataset")
        task_attempted = _safe_int(row.get("task_attempted") or row.get("attempted"))
        task_total = _safe_int(row.get("task_total") or row.get("total"))
        item_attempted = _safe_int(row.get("item_attempted"))
        item_total = _safe_int(row.get("item_total"))
        task_coverage = f"{task_attempted}/{task_total}" if task_total else (str(task_attempted) if task_attempted else "")
        item_coverage = f"{item_attempted}/{item_total}" if item_total else (str(item_attempted) if item_attempted else "")
        generated = str(row.get("generated") or "")
        title = str(row.get("title") or "")
        return (
            f"<tr data-model='{html.escape(model, quote=True)}' data-dataset='{html.escape(dataset, quote=True)}' "
            f"data-title='{html.escape(title, quote=True)}' data-date='{html.escape(generated, quote=True)}' "
            f"data-top2='{_safe_float(row.get('top2')):.12f}' data-top1='{_safe_float(row.get('top1')):.12f}' "
            f"data-topmax='{_safe_float(row.get('top_max')):.12f}' data-pixel2='{_safe_float(row.get('pixel_top2')):.12f}' "
            f"data-tasks='{task_attempted}' data-taskcoverage='{ratio(task_attempted, task_total):.12f}' "
            f"data-items='{item_attempted}' data-itemcoverage='{ratio(item_attempted, item_total):.12f}' "
            f"data-duration='{_safe_float(row.get('duration')):.6f}'>"
            f"<td>{html.escape(fmt_date(generated))}</td>"
            f"<td>{rank}</td>"
            f"<td><strong>{_safe_float(row.get('top2')):.4f}</strong></td>"
            f"<td>{_safe_float(row.get('top1')):.4f}</td>"
            f"<td>{_safe_float(row.get('top_max')):.4f}</td>"
            f"<td>{_safe_float(row.get('pixel_top2')):.4f}</td>"
            f"<td>{item_coverage}</td>"
            f"<td>{task_coverage}</td>"
            f"<td>{html.escape(model)}</td>"
            f"<td>{html.escape(dataset)}</td>"
            f"<td>{html.escape(title)}</td>"
            f"<td>{html.escape(fmt_time(row.get('duration')))}</td>"
            f"<td>{html.escape(str(row.get('status') or ''))}</td>"
            f"<td class='leaderboard-source' title='{html.escape(str(row.get('source_path') or ''), quote=True)}'>{html.escape(_display_basename(row.get('source_path')))}</td>"
            "</tr>"
        )

    summary = (
        "<div class='leaderboard-summary'>"
        f"<div class='leaderboard-summary-card'><strong>{len(rows)}</strong><span>scored result rows</span></div>"
        f"<div class='leaderboard-summary-card'><strong>{len(models)}</strong><span>models</span></div>"
        f"<div class='leaderboard-summary-card'><strong>{len(datasets)}</strong><span>datasets</span></div>"
        f"<div class='leaderboard-summary-card'><strong>{_safe_float(rows[0].get('top2')):.4f}</strong><span>best Top-2</span></div>"
        "</div>"
    )
    model_cards = "".join(
        f"<div class='leaderboard-summary-card'><strong>{_safe_float(row.get('top2')):.4f}</strong><span>{html.escape(model)}</span></div>"
        for model, row in sorted(best_by_model.items(), key=lambda kv: -_safe_float(kv[1].get("top2")))[:12]
    )
    dataset_cards = "".join(
        f"<div class='leaderboard-summary-card'><strong>{_safe_float(row.get('top2')):.4f}</strong><span>{html.escape(dataset)}</span></div>"
        for dataset, row in sorted(best_by_dataset.items(), key=lambda kv: -_safe_float(kv[1].get("top2")))[:12]
    )

    header = _page_header("🏆 Run Leaderboard", "ARC Prize 2026 - result files sorted by Top-2 accuracy")
    nav = (
        "<div class='navigation'>"
        "<a href='#' onclick='location.reload()' class='nav-button'>🔄 Refresh</a>"
        "<a href='scoring_report.html' class='nav-button'>📊 Latest Run Details</a>"
        "</div>"
    )
    sort_columns = [
        ("date", "Date/time"),
        ("top2", "Top-2"),
        ("top1", "Top-1"),
        ("topmax", "Top-Max"),
        ("pixel2", "Pixel@2"),
        ("items", "Items covered"),
        ("itemcoverage", "Item coverage"),
        ("tasks", "Tasks covered"),
        ("taskcoverage", "Task coverage"),
        ("duration", "Duration"),
        ("model", "Model"),
        ("dataset", "Dataset"),
        ("title", "Run"),
    ]

    def sort_select(level: int, selected: str, direction: str) -> str:
        col_options = "<option value='none'>None</option>" + "".join(
            f"<option value='{key}' {'selected' if key == selected else ''}>{label}</option>"
            for key, label in sort_columns
        )
        return (
            f"<span class='leaderboard-sort-level'><label for='leaderboard-sort-{level}'>Sort {level}</label>"
            f"<select id='leaderboard-sort-{level}'>{col_options}</select>"
            f"<select id='leaderboard-sort-dir-{level}'>"
            f"<option value='desc' {'selected' if direction == 'desc' else ''}>Desc</option>"
            f"<option value='asc' {'selected' if direction == 'asc' else ''}>Asc</option>"
            "</select></span>"
        )

    tools = (
        "<div class='leaderboard-tools'>"
        "<label for='leaderboard-model-filter'>Model</label>"
        f"<select id='leaderboard-model-filter'>{options(models)}</select>"
        "<label for='leaderboard-dataset-filter'>Dataset</label>"
        f"<select id='leaderboard-dataset-filter'>{options(datasets)}</select>"
        + sort_select(1, "top2", "desc")
        + sort_select(2, "pixel2", "desc")
        + sort_select(3, "date", "desc")
        + "<button type='button' id='leaderboard-apply-sort'>Apply Sort</button>"
        f"<span><strong id='leaderboard-visible-count'>{len(rows)}</strong> visible</span>"
        "</div>"
    )
    table = (
        "<table id='leaderboard-table' class='leaderboard-table'><thead><tr>"
        "<th data-sort-key='date'>Date/Time</th><th>Rank</th><th data-sort-key='top2'>Top-2</th>"
        "<th data-sort-key='top1'>Top-1</th><th data-sort-key='topmax'>Top-Max</th>"
        "<th data-sort-key='pixel2'>Pixel@2</th><th data-sort-key='items'>Items</th>"
        "<th data-sort-key='tasks'>Tasks</th><th data-sort-key='model'>Model</th>"
        "<th data-sort-key='dataset'>Dataset</th><th data-sort-key='title'>Run</th>"
        "<th data-sort-key='duration'>Duration</th><th>Status</th><th>Source</th>"
        "</tr></thead><tbody>"
        + "".join(table_row(i + 1, row) for i, row in enumerate(rows))
        + "</tbody></table>"
    )
    body = (
        f"{header}{nav}"
        + summary
        + "<div class='summary-section'><h2>Best By Model</h2><div class='leaderboard-summary'>"
        + (model_cards or "<p>No model groups found.</p>")
        + "</div></div>"
        + "<div class='summary-section'><h2>Best By Dataset</h2><div class='leaderboard-summary'>"
        + (dataset_cards or "<p>No dataset groups found.</p>")
        + "</div></div>"
        + tools
        + table
        + _footer(
            "<p><strong>Run Leaderboard</strong><br><em>ARC Prize 2026 Solution</em><br>Built from local run logs and test report JSON files.</p>"
        )
    )
    html_doc = _html_shell("ARC Prize 2026 - Run Leaderboard", _wrap_container(body), width_1600=True)
    path = os.path.join(output_dir, "leaderboard.html")
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(html_doc)
        print(f"\n🏆 Leaderboard generated: {os.path.abspath(path)}")
        return path
    except Exception as e:
        print(f"\n⚠️ Failed to generate leaderboard: {e}")
        return None


# --------------------------- Report page templates ----------------------------


def _stats_section_overall(stats: dict) -> str:
    # Card 1: coverage
    cov = (
        _metric_row(
            "Challenge IDs with model outputs:",
            f"{stats['attempted_tasks']}/{stats['total_tasks']} ({stats['attempted_percentage']:.1f}%)",
        )
        + _metric_row(
            "Test items with model outputs:",
            f"{stats.get('attempted_items', 0)}/{stats.get('total_items', 0)} "
            f"({stats.get('attempted_item_percentage', 0.0):.1f}%)",
        )
    )
    # Card 2: attempted accuracy
    att = (
        _metric_row(
            "Top-1 Challenge Score:",
            f"{stats['attempted_top1_score']:.3f} ({stats['attempted_top1_score'] * 100:.1f}%) - {_score_count(stats['attempted_top1_score'], stats['attempted_tasks'])}/{stats['attempted_tasks']} challenge-points",
        )
        + _metric_row(
            "Top-2 Challenge Score:",
            f"{stats['attempted_top2_score']:.3f} ({stats['attempted_top2_score'] * 100:.1f}%) - {_score_count(stats['attempted_top2_score'], stats['attempted_tasks'])}/{stats['attempted_tasks']} challenge-points",
        )
        + _metric_row(
            "Top-Max Challenge Score:",
            f"{stats['attempted_top_max_score']:.3f} ({stats['attempted_top_max_score'] * 100:.1f}%) - {_score_count(stats['attempted_top_max_score'], stats['attempted_tasks'])}/{stats['attempted_tasks']} challenge-points (avg {stats['attempted_max_attempts_avg']:.1f} attempts)",
        )
        + _metric_row(
            "Top-1 Test Items:",
            f"{stats.get('attempted_item_top1_score', 0.0):.3f} ({stats.get('attempted_item_top1_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('attempted_item_top1_score', 0.0), stats.get('attempted_items', 0))}/{stats.get('attempted_items', 0)} items",
        )
        + _metric_row(
            "Top-2 Test Items:",
            f"{stats.get('attempted_item_top2_score', 0.0):.3f} ({stats.get('attempted_item_top2_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('attempted_item_top2_score', 0.0), stats.get('attempted_items', 0))}/{stats.get('attempted_items', 0)} items",
        )
        + _metric_row(
            "Top-Max Test Items:",
            f"{stats.get('attempted_item_top_max_score', 0.0):.3f} ({stats.get('attempted_item_top_max_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('attempted_item_top_max_score', 0.0), stats.get('attempted_items', 0))}/{stats.get('attempted_items', 0)} items",
        )
        + _metric_row(
            "Best Pixel Acc @1:",
            f"{stats['attempted_pixel_accuracy_top1']:.3f} ({stats['attempted_pixel_accuracy_top1'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @2:",
            f"{stats['attempted_pixel_accuracy_top2']:.3f} ({stats['attempted_pixel_accuracy_top2'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @3:",
            f"{stats['attempted_pixel_accuracy_top3']:.3f} ({stats['attempted_pixel_accuracy_top3'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @4:",
            f"{stats['attempted_pixel_accuracy_top4']:.3f} ({stats['attempted_pixel_accuracy_top4'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @5:",
            f"{stats['attempted_pixel_accuracy_top5']:.3f} ({stats['attempted_pixel_accuracy_top5'] * 100:.1f}%)",
        )
    )
    # Card 3: overall accuracy
    ov = (
        _metric_row(
            "Top-1 Challenge Score:",
            f"{stats['overall_top1_score']:.3f} ({stats['overall_top1_score'] * 100:.1f}%) - {_score_count(stats['overall_top1_score'], stats['total_tasks'])}/{stats['total_tasks']} challenge-points",
        )
        + _metric_row(
            "Top-2 Challenge Score:",
            f"{stats['overall_top2_score']:.3f} ({stats['overall_top2_score'] * 100:.1f}%) - {_score_count(stats['overall_top2_score'], stats['total_tasks'])}/{stats['total_tasks']} challenge-points",
        )
        + _metric_row(
            "Top-Max Challenge Score:",
            f"{stats['overall_top_max_score']:.3f} ({stats['overall_top_max_score'] * 100:.1f}%) - {_score_count(stats['overall_top_max_score'], stats['total_tasks'])}/{stats['total_tasks']} challenge-points (avg {stats['overall_max_attempts_avg']:.1f} attempts)",
        )
        + _metric_row(
            "Top-1 Test Items:",
            f"{stats.get('overall_item_top1_score', 0.0):.3f} ({stats.get('overall_item_top1_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('overall_item_top1_score', 0.0), stats.get('total_items', 0))}/{stats.get('total_items', 0)} items",
        )
        + _metric_row(
            "Top-2 Test Items:",
            f"{stats.get('overall_item_top2_score', 0.0):.3f} ({stats.get('overall_item_top2_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('overall_item_top2_score', 0.0), stats.get('total_items', 0))}/{stats.get('total_items', 0)} items",
        )
        + _metric_row(
            "Top-Max Test Items:",
            f"{stats.get('overall_item_top_max_score', 0.0):.3f} ({stats.get('overall_item_top_max_score', 0.0) * 100:.1f}%) - {_score_count(stats.get('overall_item_top_max_score', 0.0), stats.get('total_items', 0))}/{stats.get('total_items', 0)} items",
        )
        + _metric_row(
            "Best Pixel Acc @1:",
            f"{stats['overall_pixel_accuracy_top1']:.3f} ({stats['overall_pixel_accuracy_top1'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @2:",
            f"{stats['overall_pixel_accuracy_top2']:.3f} ({stats['overall_pixel_accuracy_top2'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @3:",
            f"{stats['overall_pixel_accuracy_top3']:.3f} ({stats['overall_pixel_accuracy_top3'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @4:",
            f"{stats['overall_pixel_accuracy_top4']:.3f} ({stats['overall_pixel_accuracy_top4'] * 100:.1f}%)",
        )
        + _metric_row(
            "Best Pixel Acc @5:",
            f"{stats['overall_pixel_accuracy_top5']:.3f} ({stats['overall_pixel_accuracy_top5'] * 100:.1f}%)",
        )
    )
    return f"<div id='overall-stats' class='stats-grid'>{_stats_card('📊 Model Output Coverage', cov)}{_stats_card('🎯 Model Output Accuracy', att)}{_stats_card('🌍 Overall Accuracy (All Tasks)', ov)}</div>"


def _run_summary_table(run_log_data: dict, scoring_results: dict) -> str:
    if not run_log_data or "models" not in run_log_data:
        return ""
    rows, cumulative_time = [], 0.0
    stats = scoring_results.get("overall_stats", {})
    prev_score, prev_solved = 0.0, 0

    for model in run_log_data["models"]:
        name = model.get("model_basename", "Unknown Model")
        for run in model.get("runs", []):
            duration = run.get("duration", 0.0)
            cumulative_time += duration
            score = run.get("final_score", run.get("score"))
            solved = run.get("final_solved", run.get("solved_tasks"))
            if score is None or solved is None:
                score = stats.get("overall_top2_score", 0.0)
                solved = sum(1 for t in scoring_results.get("task_results", []) if t.get("task_score", 0.0) > 0)
            s_delta = score - prev_score
            solved_delta = solved - prev_solved
            s_cls = "delta-positive" if s_delta > 0 else ("delta-negative" if s_delta < 0 else "delta-zero")
            so_cls = "delta-positive" if solved_delta > 0 else ("delta-negative" if solved_delta < 0 else "delta-zero")
            total_tasks = run.get("total_tasks", stats.get("total_tasks", 0))
            rows.append(
                f"<tr><td class='checkpoint-name'>Model {name} Run {run.get('run_number', '')}</td>"
                f"<td class='score-value'>{score:.3f}</td>"
                f"<td class='{s_cls}'>{'+' if s_delta >= 0 else ''}{s_delta:.3f}</td>"
                f"<td class='score-value'>{solved}/{total_tasks}</td>"
                f"<td class='{so_cls}'>{'+' if solved_delta >= 0 else ''}{solved_delta}</td>"
                f"<td>{run.get('active_tasks_after', 0)}</td>"
                f"<td>{run.get('ttt_items', 0)}</td>"
                f"<td>{run.get('inference_items', 0)}</td>"
                f"<td>{cumulative_time:.1f}</td></tr>"
            )
            prev_score, prev_solved = score, solved

    header = (
        "<div id='run-summary' class='summary-section'><h2>⏱️ Run Progress Summary</h2>"
        "<p>Progress summary showing model runs, scores, task completion, and processed items.</p>"
        "<table class='run-summary-table'><thead>"
        "<tr><th>Checkpoint</th><th>Score</th><th>Delta</th><th>Solved</th><th>Delta</th>"
        "<th>Active</th><th>TTT Items</th><th>Inference Items</th><th>Time (s)</th></tr>"
        "</thead><tbody>"
    )
    footer = (
        "</tbody></table>"
        f"<p style='font-size:.9em;color:#666;margin-top:10px;'>📊 Total Progress: Score {prev_score:.3f} | "
        f"Tasks solved {prev_solved}/{stats.get('total_tasks', 0)} | Time {cumulative_time:.1f}s</p></div>"
    )
    return header + "".join(rows) + footer


def _augmentation_section(augmentation_stats: dict) -> str:
    if not augmentation_stats:
        return ""
    total = augmentation_stats.get("total_augmentations_generated", 0)
    succ = augmentation_stats.get("successful_augmentations", 0)
    fail = augmentation_stats.get("failed_augmentations", 0)
    succ_pct = (succ / total * 100) if total else 0.0
    fail_pct = (fail / total * 100) if total else 0.0
    metrics = (
        _metric_row("Total Augmentations Generated:", str(total))
        + _metric_row("Successful Augmentations:", f"{succ} ({succ_pct:.1f}%)")
        + _metric_row("Failed Augmentations:", f"{fail} ({fail_pct:.1f}%)")
    )
    extra = ""
    breakdown = augmentation_stats.get("augmentation_type_breakdown", {})
    if breakdown:
        lines = "".join(
            _metric_row(
                k.replace("_", " ").title() + ":",
                f"{v.get('count', 0)} items ({v.get('success_rate', 0):.1f}% success)",
            )
            for k, v in breakdown.items()
        )
        extra = f"<div style='margin-top:15px;'><strong>By Augmentation Type:</strong>{lines}</div>"
    left = _stats_card("🔄 Augmentation Statistics", metrics + extra)

    # Filtering stats (optional)
    filt = augmentation_stats.get("filtering_stats", {})
    if filt.get("total_filtering_calls", 0) <= 0:
        return f"<div id='augmentation-stats' class='stats-grid'>{left}</div>"

    tc = filt.get("total_filtering_calls", 0)
    tf = filt.get("total_tasks_filtered", 0)
    tcf = filt.get("total_correct_filtered", 0)
    tr = filt.get("total_remaining_tasks", 0)
    tcr = filt.get("total_correct_remaining", 0)
    fa = (tcf / tf * 100) if tf else 0.0
    ra = (tcr / tr * 100) if tr else 0.0
    right_metrics = (
        _metric_row("Total Filtering Calls:", f"{tc}")
        + _metric_row("Tasks Filtered (Correct):", f"{tcf}/{tf} ({fa:.1f}%)")
        + _metric_row("Tasks Remaining (Correct):", f"{tcr}/{tr} ({ra:.1f}%)")
    )

    history = ""
    for e in filt.get("filtering_history", []):
        model = e.get("model", "Unknown")
        runn = e.get("run", 0)
        stage = e.get("stage", "Unknown")
        fcor, ftot = e.get("filtered_correct", 0), e.get("filtered_total", 0)
        rcor, rtot = e.get("remaining_correct", 0), e.get("remaining_total", 0)
        facc = (fcor / ftot * 100) if ftot else 0.0
        racc = (rcor / rtot * 100) if rtot else 0.0
        cur = e.get("current_threshold", 0.0)
        opt = e.get("optimal_threshold")
        opt_txt = (
            f"(optimal: {opt:.1f} - 100% CORRECT filtering achieved!)"
            if (opt is not None and ftot and fcor == ftot)
            else (f"(optimal: {opt:.1f})" if opt is not None else "(optimal: not determined)")
        )
        history += (
            "<div style='font-size:.9em;padding:8px;border-left:3px solid #4CAF50;margin:5px 0;background:#f8f9fa;'>"
            f"<strong>{model} Run {runn}</strong> ({stage})<br>"
            f"Filtered: {fcor}/{ftot} ({facc:.1f}%) | Remaining: {rcor}/{rtot} ({racc:.1f}%)<br>"
            f"Threshold: {cur:.1f} {opt_txt}</div>"
        )
    right = _stats_card(
        "🔍 Confidence Filtering Statistics",
        right_metrics
        + (
            f"<div style='margin-top:15px;'><strong>Filtering History:</strong><div style='max-height:400px;overflow-y:auto;margin-top:10px;'>{history}</div></div>"
            if history
            else ""
        ),
    )
    return f"<div id='augmentation-stats' class='stats-grid'>{left}{right}</div>"


def _position_stats_section(position_stats: dict) -> str:
    if not position_stats:
        return ""
    items = []
    for key in sorted(position_stats.keys(), key=lambda x: int(x.split("_")[1])):
        d = position_stats[key]
        pos = key.split("_")[1]
        items.append(
            _metric_row(
                f"Position {pos} ({d['count']} items):",
                f"Top-1: {d['top1_accuracy']:.3f} ({int(d['top1_accuracy'] * d['count'])}/{d['count']}) | "
                f"Top-2: {d['top2_accuracy']:.3f} ({int(d['top2_accuracy'] * d['count'])}/{d['count']})",
            )
        )
    return f"<div id='position-stats' class='stats-grid'>{_stats_card('📈 Accuracy by Test Item Position', ''.join(items), extra_classes='position-stats')}</div>"


def _quality_label(grid, correct):
    summary = _quality_summary(grid, correct)
    if summary["invalid"]:
        return "invalid"
    if summary["wrong_cells"] == 0 and summary["shape_match"]:
        return "correct"
    if not summary["shape_match"]:
        return "shape-off"
    wrong_cells = summary["wrong_cells"]
    if wrong_cells == 1:
        return "one-off"
    if wrong_cells == 2:
        return "two-off"
    few_threshold = max(5, math.ceil(summary["total_cells"] * 0.02))
    if wrong_cells <= few_threshold:
        return "few-off"
    return "many-off"


def _quality_summary(grid, correct) -> dict[str, Any]:
    pred_rows = _grid_rows(grid)
    true_rows = _grid_rows(correct)
    if not pred_rows or not true_rows:
        return {
            "invalid": True,
            "shape_match": False,
            "wrong_cells": 0,
            "total_cells": 0,
            "pixel_accuracy": 0.0,
            "detail": "invalid grid",
        }
    pred_shape = (len(pred_rows), tuple(len(row) for row in pred_rows))
    true_shape = (len(true_rows), tuple(len(row) for row in true_rows))
    rows = max(len(pred_rows), len(true_rows))
    total_cells = 0
    for r in range(rows):
        pred_width = len(pred_rows[r]) if r < len(pred_rows) else 0
        true_width = len(true_rows[r]) if r < len(true_rows) else 0
        total_cells += max(pred_width, true_width)
    wrong_cells = len(_grid_mismatch_positions(grid, correct))
    pixel_accuracy = rowwise_pixel_accuracy(grid, correct)
    shape_match = pred_shape == true_shape
    if wrong_cells == 0 and shape_match:
        detail = "exact"
    elif not shape_match:
        pred_h, pred_w = _grid_shape(grid)
        true_h, true_w = _grid_shape(correct)
        detail = f"{wrong_cells} wrong; shape {pred_h}x{pred_w} vs {true_h}x{true_w}"
    else:
        cell_word = "cell" if wrong_cells == 1 else "cells"
        detail = f"{wrong_cells} wrong {cell_word}"
    return {
        "invalid": False,
        "shape_match": shape_match,
        "wrong_cells": wrong_cells,
        "total_cells": total_cells,
        "pixel_accuracy": pixel_accuracy,
        "detail": detail,
    }


_ARC_MINI_COLORS = {
    0: "#000000",
    1: "#1f77b4",
    2: "#d62728",
    3: "#2ca02c",
    4: "#ffbf00",
    5: "#7f7f7f",
    6: "#9467bd",
    7: "#ff7f0e",
    8: "#17becf",
    9: "#8c564b",
}


def _mini_color(value: Any) -> str:
    try:
        ivalue = int(value)
    except Exception:
        return "#fafafa"
    return _ARC_MINI_COLORS.get(ivalue, "#fafafa")


def _prediction_grid_html(grid: Any, correct_grid: Any) -> str:
    pred_rows = _grid_rows(grid)
    true_rows = _grid_rows(correct_grid)
    rows = max(len(pred_rows), len(true_rows), 1)
    cols = max(_grid_shape(grid)[1], _grid_shape(correct_grid)[1], 1)
    cells: list[str] = []
    for r in range(rows):
        for c in range(cols):
            pred_ok, pred_val = _grid_value(pred_rows, r, c)
            true_ok, true_val = _grid_value(true_rows, r, c)
            classes = ["mini-arc-cell"]
            if not pred_ok:
                classes.append("missing")
            if (pred_ok != true_ok) or (pred_val != true_val):
                classes.append("wrong")
            title = (
                f"r{r} c{c}: pred={pred_val if pred_ok else 'missing'}"
                + (f", true={true_val if true_ok else 'missing'}" if true_rows else "")
            )
            style = "" if not pred_ok else f"background:{_mini_color(pred_val)}"
            cells.append(
                f"<span class='{' '.join(classes)}' style='{style}' title='{html.escape(title)}'></span>"
            )
    return (
        f"<div class='mini-arc-grid' style='grid-template-columns:repeat({cols},11px)'>"
        + "".join(cells)
        + "</div>"
    )


def _vote_badges(task_id: str, vote_metadata: dict, solutions_data: dict) -> str:
    # Build compact badges per test item (top vote).
    entries = []
    for idx in range(10):
        tk = f"{task_id}_{idx}"
        v = vote_metadata.get(tk)
        if not v:
            continue
        uniques, counts = (v.get("all_unique_grids") or []), (v.get("vote_counts") or {})
        total = v.get("total_predictions", 0)
        if not uniques or not counts:
            continue
        top_grid = max(uniques, key=lambda g: counts.get(str(g), 0))
        top_votes = counts.get(str(top_grid), 0)
        correct = solutions_data.get(task_id, [])
        correct = correct[idx] if idx < len(correct) else None
        q = _quality_label(top_grid, correct)
        summary = _quality_summary(top_grid, correct) if correct is not None else {"detail": "no solution"}
        entries.append(
            f"<span class='vote-badge {q}' data-item-index='{idx}' onclick=\"selectTaskItemFocus('{task_id}', '{idx}')\" "
            f"title='Item {idx}: {len(uniques)} unique, top {top_votes} votes, quality={q}, {html.escape(str(summary['detail']))}'>Item {idx}: {top_votes}/{total}</span>"
        )
    if not entries:
        return ""
    all_badge = (
        f"<span class='vote-badge all-items active' data-item-index='all' "
        f"onclick=\"selectTaskItemFocus('{task_id}', 'all')\" title='Show all test items'>All items</span>"
    )
    legend = (
        "<div style='margin-top:8px;font-size:.8em;color:#666;'><strong>Quality Legend:</strong>"
        "<span class='vote-badge correct' style='font-size:.7em;'>Correct</span>"
        "<span class='vote-badge one-off' style='font-size:.7em;'>1-off</span>"
        "<span class='vote-badge two-off' style='font-size:.7em;'>2-off</span>"
        "<span class='vote-badge few-off' style='font-size:.7em;'>Few-off</span>"
        "<span class='vote-badge many-off' style='font-size:.7em;'>Many-off</span>"
        "<span class='vote-badge shape-off' style='font-size:.7em;'>Shape</span>"
        "<span class='vote-badge invalid' style='font-size:.7em;'>Invalid</span></div>"
    )
    return (
        "<div class='vote-counts'><h4>🗳️ Prediction Vote Counts</h4>"
        f"<div class='vote-count-summary'>{all_badge}{''.join(entries)}</div>"
        f"{legend}"
        f"<button class='vote-expand-btn' id='vote-expand-btn-{task_id}' onclick=\"toggleVoteDetails('{task_id}')\">Show All Predictions</button>"
        f"<div class='vote-details' id='vote-details-{task_id}'><h5>Detailed Prediction Analysis</h5>"
        f"<div class='vote-detail-controls'><span class='vote-focus-label'>Viewing all test items</span>"
        f"<button class='vote-sort-btn active' data-sort='votes' onclick=\"sortPredictionCards('{task_id}', 'votes')\">Order by votes</button>"
        f"<button class='vote-sort-btn' data-sort='pixel' onclick=\"sortPredictionCards('{task_id}', 'pixel')\">Order by pixel acc</button></div>"
        "<div class='prediction-grid'>"
    )


def _vote_prediction_cards(task_id: str, vote_metadata: dict, solutions_data: dict) -> str:
    blocks = []
    for idx in range(10):
        tk = f"{task_id}_{idx}"
        v = vote_metadata.get(tk)
        if not v:
            continue
        uniques, counts = (v.get("all_unique_grids") or []), (v.get("vote_counts") or {})
        if not uniques or not counts:
            continue
        correct = solutions_data.get(task_id, [])
        correct = correct[idx] if idx < len(correct) else None
        ranked = sorted(
            uniques,
            key=lambda g: (-int(counts.get(str(g), 0) or 0), -rowwise_pixel_accuracy(g, correct) if correct is not None else 0.0),
        )
        for rank, grid in enumerate(ranked):
            votes = counts.get(str(grid), 0)
            pixel_acc = rowwise_pixel_accuracy(grid, correct) if correct is not None else 0.0
            q = _quality_label(grid, correct) if correct is not None else "unknown"
            summary = _quality_summary(grid, correct) if correct is not None else {"detail": "no solution", "wrong_cells": 0}
            grid_html = _prediction_grid_html(grid, correct)
            blocks.append(
                f"<div class='prediction-item' data-item-index='{idx}' data-votes='{int(votes or 0)}' "
                f"data-pixel='{pixel_acc:.12f}' data-rank='{rank + 1}' data-errors='{int(summary.get('wrong_cells') or 0)}'>"
                f"<div class='prediction-header'><span>Item {idx} - Rank {rank + 1} ({q} · {html.escape(str(summary['detail']))})</span>"
                f"<span class='prediction-votes'>{votes} votes</span></div>"
                f"<div class='prediction-grid-display'>{grid_html}</div>"
                f"<div class='prediction-meta'>Pixel acc: {pixel_acc:.3f} · {html.escape(str(summary['detail']))}</div></div>"
            )
    if not blocks:
        return ""
    return "".join(blocks) + "</div></div></div>"  # close .prediction-grid, .vote-details, .vote-counts


def _submission_predictions_for_task(submission_data: dict, task_id: str) -> list[Any]:
    if not isinstance(submission_data, dict):
        return []
    submission_key = task_id if task_id in submission_data else _base_task_id(task_id)
    predictions = submission_data.get(submission_key, [])
    return predictions if isinstance(predictions, list) else []


def _solutions_for_task(solutions_data: dict, task_id: str) -> list[Any]:
    if not isinstance(solutions_data, dict):
        return []
    solutions_key = task_id if task_id in solutions_data else _base_task_id(task_id)
    outputs = solutions_data.get(solutions_key, [])
    return outputs if isinstance(outputs, list) else []


def _task_render_payload(
    task_id: str,
    task_data: dict | None,
    submission_data: dict,
    solutions_data: dict,
    item_rows: list[dict] | None = None,
) -> dict[str, Any]:
    if not isinstance(task_data, dict):
        return {"task_id": task_id, "train": [], "test": []}

    predictions = _submission_predictions_for_task(submission_data, task_id)
    correct_outputs = _solutions_for_task(solutions_data, task_id)
    item_row_by_index: dict[int, dict] = {}
    for row in item_rows or []:
        try:
            item_row_by_index[int(row.get("item_index") or 0)] = row
        except Exception:
            continue

    train = []
    for ex in task_data.get("train") or []:
        if not isinstance(ex, dict):
            continue
        train.append({"input": ex.get("input"), "output": ex.get("output")})

    tests = []
    for idx, ex in enumerate(task_data.get("test") or []):
        if not isinstance(ex, dict):
            continue
        pred = predictions[idx] if idx < len(predictions) else {}
        correct = correct_outputs[idx] if idx < len(correct_outputs) else ex.get("output")
        attempts = []
        if isinstance(pred, dict):
            for attempt_idx in range(1, MAX_ATTEMPTS + 1):
                key = f"attempt_{attempt_idx}"
                grid = pred.get(key)
                if not grid:
                    continue
                summary = _quality_summary(grid, correct) if correct is not None else {}
                attempts.append(
                    {
                        "label": f"Attempt {attempt_idx}",
                        "grid": grid,
                        "quality": _quality_label(grid, correct) if correct is not None else "",
                        "detail": summary.get("detail", ""),
                        "pixel_accuracy": summary.get("pixel_accuracy"),
                    }
                )
        row = item_row_by_index.get(idx, {})
        status_bits = []
        if row:
            status_bits.append("top2 " + f"{_safe_float(row.get('top2_score')):.3f}")
            status_bits.append("pixel " + f"{_safe_float(row.get('pixel_accuracy_top2')):.3f}")
        tests.append(
            {
                "item_index": idx,
                "input": ex.get("input"),
                "expected": correct,
                "has_expected": correct is not None,
                "attempts": attempts,
                "status": " | ".join(status_bits),
            }
        )

    return {"task_id": task_id, "train": train, "test": tests}


def _browser_task_visual_html(
    task_id: str,
    task_data: dict | None,
    submission_data: dict,
    solutions_data: dict,
    item_rows: list[dict] | None = None,
) -> str:
    payload = _task_render_payload(task_id, task_data, submission_data, solutions_data, item_rows)
    payload_json = _json_for_script(payload)
    return (
        "<div class='arc-task-render' data-rendered='0'>"
        f"<script class='arc-task-data' type='application/json'>{payload_json}</script>"
        "<div class='arc-task-browser'></div>"
        "</div>"
    )


def _task_card(
    rank: int,
    tr: dict,
    plot_output_dir: str,
    vote_metadata: dict,
    solutions_data: dict,
    task_data: dict | None = None,
    submission_data: dict | None = None,
    item_rows: list[dict] | None = None,
) -> str:
    task_id = tr["task_id"]
    pix2 = tr["pixel_accuracy_top2"]
    pix1 = tr["pixel_accuracy_top1"]
    top1 = tr["top1_score"]
    top2 = tr["top2_score"]
    attempted = tr["attempted"]
    score_class = "score-high" if top2 >= 0.8 else "score-medium" if top2 >= 0.4 else "score-low"
    attempted_cls = "attempted" if attempted else "not-attempted"
    item_rows = item_rows or []
    stats_html = (
        "<div class='task-stats'>"
        f"<div class='stat'><span class='label'>Best Pixel Acc @2:</span><span class='value {score_class}'>{pix2:.3f}</span></div>"
        f"<div class='stat'><span class='label'>Best Pixel Acc @1:</span><span class='value'>{pix1:.3f}</span></div>"
        f"<div class='stat'><span class='label'>Top-1 Score:</span><span class='value'>{top1:.3f}</span></div>"
        f"<div class='stat'><span class='label'>Top-2 Score:</span><span class='value {score_class}'>{top2:.3f}</span></div>"
        + "</div>"
    )
    votes_block = ""
    if vote_metadata:
        start = _vote_badges(task_id, vote_metadata, solutions_data)
        details = _vote_prediction_cards(task_id, vote_metadata, solutions_data)
        votes_block = (start + details) if details else ""
    visual_html = _browser_task_visual_html(
        task_id,
        task_data,
        submission_data or {},
        solutions_data,
        item_rows=item_rows,
    )
    return (
        f"<div class='task-card' id='task-{task_id}' data-active-item='all'>"
        f"<div class='task-header {attempted_cls}'>Rank {rank}: {task_id}"
        f"<span style='float:right;'>{'✓ Model output' if attempted else '✗ No model output'}</span></div>"
        f"{stats_html}{votes_block}{visual_html}</div>"
    )


# --------------------------------- REPORT ------------------------------------


def generate_html_report(
    scoring_results: dict,
    data_path: str,
    submission_path: str,
    plot_output_dir: str,
    top_n: int = 10,
    run_log_data: dict | None = None,
) -> str | None:
    import time as _time

    html_start = _time.perf_counter()
    print("\n📊 Generating HTML report...")

    if "error" in scoring_results:
        print(f"❌ Cannot generate HTML report due to scoring error: {scoring_results['error']}")
        return None

    stats = scoring_results["overall_stats"]
    position_stats = scoring_results.get("position_stats", {})
    task_results = scoring_results["task_results"]
    vote_metadata = scoring_results.get("vote_metadata", {})

    # Data needed by browser-rendered task cards and vote-quality classification.
    print("   Loading challenge, submission, and solution data...")
    load_start = _time.perf_counter()
    challenges_data = {}
    try:
        with open(data_path) as f:
            challenges_data = json.load(f)
    except Exception as e:
        print(f"⚠️ Could not load challenges for browser report: {e}")

    solutions_data = {}
    sol_path = get_solutions_path(data_path)
    if sol_path:
        try:
            with open(sol_path) as f:
                solutions_data = json.load(f)
        except Exception as e:
            print(f"⚠️ Could not load solutions for quality classification: {e}")

    try:
        with open(submission_path) as f:
            submission_data = json.load(f)
    except Exception as e:
        print(f"⚠️ Could not load submission data for diff explorer: {e}")
        submission_data = {}
    print(f"   ⏱️ Data loading took {_time.perf_counter() - load_start:.2f}s")

    sorted_tasks = sorted(task_results, key=_task_report_sort_key)
    item_results_by_task = _item_results_by_task(scoring_results)

    print("   Building HTML sections...")
    sections_start = _time.perf_counter()
    header = _page_header(config.RUN_TITLE, "ARC Prize 2026 - Scoring Results")
    nav = _nav_links()
    run_summary = _run_summary_table(run_log_data, scoring_results)
    overall = _stats_section_overall(stats)
    augmentation = _augmentation_section(scoring_results.get("augmentation_stats", {}))
    pos_stats = _position_stats_section(position_stats)
    print(f"   ⏱️ HTML sections took {_time.perf_counter() - sections_start:.2f}s")

    intro = (
        "<div class='summary-section'>"
        f"<h2 id='task-details'>🎨 Top {min(top_n, len(sorted_tasks))} Tasks (Attempted First, Then Top-2 Score, Then Best Pixel Acc @2)</h2>"
        "<p>Task grids are rendered by the browser from embedded ARC grid data. Tasks are sorted by attempted status first, Top-2 exact score, then best pixel accuracy across the first two attempts.</p>"
        "</div>"
    )
    print(f"   Building {min(top_n, len(sorted_tasks))} task cards...")
    cards_start = _time.perf_counter()
    card_blocks = []
    for i, tr in enumerate(sorted_tasks[:top_n]):
        task_id = str(tr.get("task_id") or "")
        task_data = challenges_data.get(task_id) if isinstance(challenges_data, dict) else None
        if task_data is None:
            task_data = challenges_data.get(_base_task_id(task_id)) if isinstance(challenges_data, dict) else None
        card_blocks.append(
            _task_card(
                i + 1,
                tr,
                plot_output_dir,
                vote_metadata,
                solutions_data,
                task_data=task_data,
                submission_data=submission_data,
                item_rows=item_results_by_task.get(task_id, []),
            )
        )
    cards = "".join(card_blocks)
    print(f"   ⏱️ Task cards took {_time.perf_counter() - cards_start:.2f}s")
    tasks_grid = f"<div class='task-grid'>{cards}</div>"

    print("   Assembling final HTML...")
    assemble_start = _time.perf_counter()
    body = (
        header
        + nav
        + (run_summary or "")
        + overall
        + augmentation
        + pos_stats
        + intro
        + tasks_grid
        + _footer(
            f"<p><strong>{config.RUN_TITLE}</strong><br><em>ARC Prize 2026 Solution</em><br>"
            f"Data Path: {data_path}<br>Submission Path: {submission_path}<br>"
            f"Report Directory: {os.path.abspath(plot_output_dir)}</p>"
        )
    )
    html = _html_shell("ARC Prize 2026 - Scoring Results", _wrap_container(body))
    print(f"   ⏱️ HTML assembly took {_time.perf_counter() - assemble_start:.2f}s")
    out_path = os.path.join(plot_output_dir, "scoring_report.html")
    try:
        os.makedirs(plot_output_dir, exist_ok=True)
        print("   Writing HTML report to disk...")
        write_start = _time.perf_counter()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"   ⏱️ Write took {_time.perf_counter() - write_start:.2f}s")
        print(f"\n📄 HTML report generated: {os.path.abspath(out_path)}")
        print(f"⏱️ Total HTML report generation: {_time.perf_counter() - html_start:.2f}s", flush=True)
        disable_leaderboard = os.environ.get("ARC_DISABLE_LEADERBOARD", "").lower() in ("1", "true", "yes")
        if disable_leaderboard:
            print("⏩ Leaderboard generation skipped (ARC_DISABLE_LEADERBOARD=1)", flush=True)
        else:
            try:
                print("   Loading result files for leaderboard...", flush=True)
                runlogs_start = _time.perf_counter()
                run_logs = load_leaderboard_result_rows(plot_output_dir, current_run_log_data=run_log_data)
                print(
                    f"   ⏱️ Result-file scan took {_time.perf_counter() - runlogs_start:.2f}s "
                    f"({len(run_logs) if run_logs else 0} scored rows)",
                    flush=True,
                )
                if run_logs:
                    leaderboard_start = _time.perf_counter()
                    generate_leaderboard_html(run_logs, plot_output_dir)
                    print(
                        f"   ⏱️ Leaderboard generation took {_time.perf_counter() - leaderboard_start:.2f}s",
                        flush=True,
                    )
                else:
                    print("📊 No run logs found for leaderboard generation", flush=True)
            except Exception as e:
                print(f"⚠️ Failed to generate leaderboard: {e}", flush=True)
        try:
            print("   Generating item diff explorer...", flush=True)
            diff_start = _time.perf_counter()
            diff_path = generate_item_diff_explorer(
                scoring_results, solutions_data, vote_metadata or {}, submission_data, plot_output_dir
            )
            print(f"   ⏱️ Diff explorer took {_time.perf_counter() - diff_start:.2f}s", flush=True)
            if diff_path:
                print(f"🧭 Item diff explorer: {os.path.abspath(diff_path)}", flush=True)
        except Exception as e:
            print(f"⚠️ Failed to generate item diff explorer: {e}", flush=True)
        return out_path
    except Exception as e:
        print(f"\n⚠️ Failed to generate HTML report: {e}")
        return None


def _is_grid_like(grid: Any) -> bool:
    return isinstance(grid, list) and all(isinstance(row, list) for row in grid)


def _safe_cell_value(grid: Any, r: int, c: int) -> Any:
    if not _is_grid_like(grid):
        return None
    if r < 0 or r >= len(grid):
        return None
    row = grid[r]
    if not isinstance(row, list) or c < 0 or c >= len(row):
        return None
    return row[c]


def _rank_predictions(unique_grids: list, vote_counts: dict[str, int]) -> list[tuple[int, list, int]]:
    ranked: list[tuple[int, list, int]] = []
    for idx, grid in enumerate(unique_grids):
        votes_raw = vote_counts.get(str(grid))
        votes = int(votes_raw) if votes_raw is not None else 1
        ranked.append((idx, grid, votes if votes > 0 else 1))
    ranked.sort(key=lambda x: (-x[2], x[0]))
    return [(rank + 1, grid, votes) for rank, (_, grid, votes) in enumerate(ranked)]


def _compute_diff_map(correct_grid: Any, ranked_predictions: list[tuple[int, list, int]]) -> list[list[dict[str, Any]]]:
    if not _is_grid_like(correct_grid):
        return []
    max_cols = max((len(row) for row in correct_grid if isinstance(row, list)), default=0)
    num_rows = len(correct_grid)

    # Limit predictions to top N by votes to avoid O(n) explosion with thousands of predictions
    # Set ARC_DIFF_MAX_PREDICTIONS=0 to disable limit (process all predictions)
    max_preds = int(os.environ.get("ARC_DIFF_MAX_PREDICTIONS", "50"))
    if max_preds > 0 and len(ranked_predictions) > max_preds:
        limited_predictions = ranked_predictions[:max_preds]
    else:
        limited_predictions = ranked_predictions

    top_rank_grid = limited_predictions[0][1] if limited_predictions else None
    diff_rows: list[list[dict[str, Any]]] = []
    diff_counts: list[float] = []

    for r in range(num_rows):
        row = correct_grid[r]
        row_cells: list[dict[str, Any]] = []
        for c in range(max_cols):
            correct_val = row[c] if isinstance(row, list) and c < len(row) else None
            top_pred_val = _safe_cell_value(top_rank_grid, r, c) if top_rank_grid is not None else None
            diff_count = 0
            correct_votes = 0
            correct_best_rank: int | None = None
            color_votes: dict[Any, dict[str, Any]] = {}
            for rank, grid, votes in limited_predictions:
                pred_val = _safe_cell_value(grid, r, c)
                if pred_val == correct_val:
                    correct_votes += votes
                    if correct_best_rank is None or rank < correct_best_rank:
                        correct_best_rank = rank
                else:
                    diff_count += votes
                    entry = color_votes.setdefault(pred_val, {"color": pred_val, "votes": 0, "best_rank": rank})
                    entry["votes"] += votes
                    if rank < entry["best_rank"]:
                        entry["best_rank"] = rank
            all_variants = sorted(color_votes.values(), key=lambda x: (-x["votes"], x["best_rank"]))
            # Keep only the top variants in the payload; compute uncertainty over all colors.
            variants = all_variants[:8]
            total_votes = correct_votes + diff_count
            entropy = 0.0
            if total_votes > 0:
                for cnt in [correct_votes] + [v["votes"] for v in all_variants]:
                    if cnt > 0:
                        p = cnt / total_votes
                        entropy -= p * math.log2(p)
            ranked_color_votes: list[dict[str, Any]] = []
            ranked_color_votes.append(
                {
                    "color": correct_val,
                    "votes": correct_votes,
                    "rank": correct_best_rank,
                    "best_rank": correct_best_rank,
                    "correct": True,
                }
            )
            ranked_color_votes.extend({**v, "rank": v.get("best_rank"), "correct": False} for v in all_variants)
            ranked_color_votes.sort(
                key=lambda x: (
                    -int(x.get("votes") or 0),
                    int(x.get("best_rank") or 999999),
                    0 if x.get("correct") else 1,
                )
            )
            majority = ranked_color_votes[0] if ranked_color_votes else {}
            row_cells.append(
                {
                    "color": correct_val,
                    "diff_count": diff_count,
                    "variants": variants,
                    "wrong": top_pred_val != correct_val if top_rank_grid is not None else False,
                    "correct_votes": correct_votes,
                    "correct_best_rank": correct_best_rank,
                    "total_votes": total_votes,
                    "diff_z": 0.0,  # placeholder; fill after stats
                    "unique_colors_total": len(color_votes) + (1 if correct_votes > 0 else 0),
                    "entropy": entropy,
                    "correct_confidence": (correct_votes / total_votes) if total_votes else 0.0,
                    "wrong_confidence": (diff_count / total_votes) if total_votes else 0.0,
                    "majority_color": majority.get("color"),
                    "majority_votes": int(majority.get("votes") or 0) if majority else 0,
                    "majority_confidence": (float(majority.get("votes") or 0) / total_votes) if total_votes else 0.0,
                    "ranked_values": ranked_color_votes,
                }
            )
            diff_counts.append(float(diff_count))
        diff_rows.append(row_cells)
    if diff_counts:
        mean = sum(diff_counts) / len(diff_counts)
        var = sum((x - mean) ** 2 for x in diff_counts) / len(diff_counts)
        std = var ** 0.5
        if std > 1e-8:
            for row in diff_rows:
                for cell in row:
                    cell["diff_z"] = (cell["diff_count"] - mean) / std
    return diff_rows


def _fallback_predictions_from_submission(
    submission_data: dict, task_id: str, item_index: int
) -> tuple[list, dict[str, int], str]:
    preds_for_task = submission_data.get(task_id)
    if not isinstance(preds_for_task, list) or item_index >= len(preds_for_task):
        return [], {}, ""
    entry = preds_for_task[item_index]
    candidates: list = []
    if isinstance(entry, dict):
        for key in ("attempt_1", "attempt_2", "attempt_3", "attempt_4", "attempt_5"):
            grid = entry.get(key)
            if _is_grid_like(grid):
                candidates.append(grid)
    elif _is_grid_like(entry):
        candidates.append(entry)
    uniques: list = []
    for grid in candidates:
        if grid not in uniques:
            uniques.append(grid)
    if not uniques:
        return [], {}, ""
    vote_counts = {str(grid): 1 for grid in uniques}
    return uniques, vote_counts, "submission attempts"


def _build_item_diff_records(
    scoring_results: dict,
    solutions_data: dict,
    vote_metadata: dict,
    submission_data: dict,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    item_results = scoring_results.get("item_results", [])
    if not item_results:
        return records

    sorted_items = sorted(
        item_results,
        key=lambda x: (
            -float(x.get("top2_score") or 0.0),
            -float(x.get("pixel_accuracy_top2") or 0.0),
            -float(x.get("top1_score") or 0.0),
            -float(x.get("pixel_accuracy_top1") or 0.0),
            x.get("task_id", ""),
            x.get("item_index", 0),
        ),
    )

    for item in sorted_items:
        task_id = item.get("task_id", "")
        item_index = int(item.get("item_index", 0))
        task_key = f"{task_id}_{item_index}"
        solution_grid = None
        if isinstance(solutions_data, dict) and task_id in solutions_data:
            sols_for_task = solutions_data.get(task_id) or []
            if isinstance(sols_for_task, list) and item_index < len(sols_for_task):
                solution_grid = sols_for_task[item_index]

        vote_info = vote_metadata.get(task_key, {}) if vote_metadata else {}
        unique_grids = vote_info.get("all_unique_grids") or []
        vote_counts = vote_info.get("vote_counts") or {}
        vote_source = "vote metadata" if vote_metadata else "submission"
        if not unique_grids:
            unique_grids, vote_counts, fallback_source = _fallback_predictions_from_submission(
                submission_data, task_id, item_index
            )
            if fallback_source:
                vote_source = fallback_source

        ranked_predictions = _rank_predictions(unique_grids, vote_counts) if unique_grids else []
        diff_map = _compute_diff_map(solution_grid, ranked_predictions) if _is_grid_like(solution_grid) else []
        max_cols = (
            max((len(row) for row in solution_grid if isinstance(row, list)), default=0) if _is_grid_like(solution_grid) else 0
        )
        total_votes = sum(votes for _, _, votes in ranked_predictions)
        top_ranks = [{"rank": rank, "votes": votes} for rank, _, votes in ranked_predictions[:25]]

        status_msg = ""
        if not _is_grid_like(solution_grid):
            status_msg = "Solution grid unavailable for this item."
        elif not ranked_predictions:
            status_msg = "No vote metadata; showing zero difference counts."

        records.append(
            {
                "task_id": task_id,
                "item_index": item_index,
                "task_key": task_key,
                "attempted": bool(item.get("attempted", False)),
                "top1_score": float(item.get("top1_score", 0.0)),
                "top2_score": float(item.get("top2_score", 0.0)),
                "top_max_score": float(item.get("top_max_score", 0.0)),
                "pixel_accuracy_top1": float(item.get("pixel_accuracy_top1", 0.0)),
                "pixel_accuracy_top2": float(item.get("pixel_accuracy_top2", 0.0)),
                "rows": len(solution_grid) if _is_grid_like(solution_grid) else 0,
                "cols": max_cols,
                "diff_map": diff_map,
                "has_solution": _is_grid_like(solution_grid),
                "vote_summary": {
                    "total_votes": total_votes,
                    "unique_predictions": len(ranked_predictions),
                    "top_ranks": top_ranks,
                    "source": vote_source,
                },
                "status": status_msg,
            }
        )
    return records


def generate_item_diff_explorer(
    scoring_results: dict,
    solutions_data: dict,
    vote_metadata: dict,
    submission_data: dict,
    plot_output_dir: str,
) -> str | None:
    diff_records = _build_item_diff_records(scoring_results, solutions_data, vote_metadata, submission_data)
    if not diff_records:
        print("⚠️ Item diff explorer skipped: no item-level results available")
        return None

    data_path = os.path.join(plot_output_dir, "item_diff_data.json")
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(diff_records, f)

    # Inline copy as a fallback to avoid fetch issues when opened via file://.
    inline_data = json.dumps(diff_records).replace("</script", "<\\/script")

    header = _page_header("Item Diff Explorer", "Per-item vote-aware difference overlay (sorted by Top-2 score, then Top-2 pixel accuracy)")
    nav = (
        "<div class='navigation'>"
        "<a href='scoring_report.html'>⬅️ Back to Score Report</a>"
        "<a href='leaderboard.html'>🏆 Run Leaderboard</a>"
        "</div>"
    )
    explorer = f"""
<div class='summary-section'>
  <p>Browse every task item sorted by Top-2 exact score, then Top-2 pixel accuracy. Use the item arrows to move through the list and the Forward/Back controls to toggle the diff overlay. Hover over any pixel to see which vote ranks chose a different color.</p>
</div>
<div class='diff-explorer'>
  <div class='diff-controls'>
    <button id='prev-item' title='Previous item'>← Prev Item</button>
    <div class='control-label'>Item <span id='item-position'>1</span> of <span id='item-total'>{len(diff_records)}</span> • Sorted by Top-2 Score, then Best Pixel Acc @2</div>
    <button id='next-item' title='Next item'>Next Item →</button>
  </div>
  <div class='diff-controls depth-row'>
    <button id='view-back' title='Go up one level'>⬅️ Back</button>
    <div class='control-label'>View: <span id='view-label'>Diff Map</span></div>
    <button id='view-forward' title='Go deeper'>Forward ➡️</button>
  </div>
  <div class='diff-toolbar'>
    <label for='item-jump'>Jump to task/item:</label>
    <select id='item-jump'></select>
    <label for='metric-mode'>Metric:</label>
    <select id='metric-mode'>
      <option value='wrong_votes' selected>Wrong votes</option>
      <option value='unique_colors'>Unique colors</option>
      <option value='entropy'>Entropy</option>
    </select>
    <span class='diff-note'>Pixel detail v8. Badge labels: W=wrong votes, U=unique colors, H=entropy. Wrong cells are split left/right: shown prediction → correct answer. Hover/focus shows alternatives and confidence.</span>
  </div>
  <div id='diff-content' class='diff-card'></div>
</div>
<script id='inline-diff-data' type='application/json'>{inline_data}</script>
<script>
let diffItems = [];
let loaded = false;
(function() {{
  const palette = ["#000000","#1f77b4","#d62728","#2ca02c","#ffbf00","#7f7f7f","#9467bd","#ff7f0e","#17becf","#8c564b","#fafafa"];
  let items = [];
  let idx = 0;
  let depth = 1;
  const container = document.getElementById("diff-content");
  const posEl = document.getElementById("item-position");
  const totalEl = document.getElementById("item-total");
  const viewLabel = document.getElementById("view-label");
  const jump = document.getElementById("item-jump");
  const metricSelect = document.getElementById("metric-mode");
  let metricMode = "wrong_votes";

  function colorHex(val) {{
    if (val === null || val === undefined) return palette[10];
    const n = Number(val);
    return Number.isFinite(n) && n >= 0 && n < palette.length - 1 ? palette[n] : palette[10];
  }}
  function cellBackground(displayColor, correctColor) {{
    if (displayColor !== correctColor) {{
      return "linear-gradient(90deg, " + colorHex(displayColor) + " 0 50%, " + colorHex(correctColor) + " 50% 100%)";
    }}
    return colorHex(displayColor);
  }}
  function isMissingColor(val) {{
    return val === null || val === undefined;
  }}
  function colorLabel(val) {{
    return isMissingColor(val) ? "missing" : String(val);
  }}
  function escapeHtml(value) {{
    return String(value ?? "").replace(/[&<>"']/g, function(ch) {{
      return ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }})[ch] || ch;
    }});
  }}
  function swatchClass(val) {{
    return isMissingColor(val) ? " missing" : "";
  }}
  function renderCorrection(fromColor, toColor) {{
    return "<span class='corr-swatch" + swatchClass(fromColor) + "' style='background:" + colorHex(fromColor) + "' title='shown " + escapeHtml(colorLabel(fromColor)) + "'></span>" +
      "<span class='corr-arrow'>→</span>" +
      "<span class='corr-swatch" + swatchClass(toColor) + "' style='background:" + colorHex(toColor) + "' title='correct " + escapeHtml(colorLabel(toColor)) + "'></span>";
  }}
  function isFiniteRank(value) {{
    if (value === null || value === undefined || value === "") return false;
    const n = Number(value);
    return Number.isFinite(n) && n > 0 && n < 9999;
  }}
  function buildColorEntries(cell) {{
    if (!cell) return [];
    const total = Number(cell.total_votes || 0);
    const source = Array.isArray(cell.ranked_values) && cell.ranked_values.length ? cell.ranked_values : null;
    const entries = [];
    if (source) {{
      source.forEach((entry) => {{
        const rankRaw = entry.rank ?? entry.best_rank;
        entries.push({{
          color: entry.color,
          votes: Number(entry.votes || 0),
          rank: isFiniteRank(rankRaw) ? Number(rankRaw) : 9999,
          correct: !!entry.correct
        }});
      }});
    }} else {{
      const correctRank = isFiniteRank(cell.correct_best_rank) ? Number(cell.correct_best_rank) : 9999;
      entries.push({{ color: cell.color, votes: Number(cell.correct_votes || 0), rank: correctRank, correct: true }});
      const variants = Array.isArray(cell.variants) ? cell.variants : [];
      variants.forEach((v) => {{
        const rankRaw = v.rank ?? v.best_rank;
        entries.push({{
          color: v.color,
          votes: Number(v.votes || 0),
          rank: isFiniteRank(rankRaw) ? Number(rankRaw) : 9999,
          correct: false
        }});
      }});
    }}
    const filtered = entries.filter((entry) => entry.votes > 0 || entry.correct);
    filtered.sort((a, b) => (b.votes || 0) - (a.votes || 0) || (a.rank || 9999) - (b.rank || 9999) || (a.correct === b.correct ? 0 : (a.correct ? -1 : 1)));
    return filtered.map((entry) => ({{ ...entry, confidence: total > 0 ? (entry.votes || 0) / total : 0 }}));
  }}
  function pixelEntryKey(entry) {{
    return colorLabel(entry?.color) + "|" + (entry?.correct ? "1" : "0");
  }}
  function normalizeDisplayEntry(cell, entry, useCorrectLabel = false) {{
    const total = Number(cell?.total_votes || 0);
    if (useCorrectLabel || !entry) {{
      const votes = Number(cell?.correct_votes || 0);
      const rankRaw = cell?.correct_best_rank;
      return {{
        color: cell?.color,
        votes,
        rank: isFiniteRank(rankRaw) ? Number(rankRaw) : 9999,
        correct: true,
        confidence: total > 0 ? votes / total : 0
      }};
    }}
    const votes = Number(entry.votes || 0);
    const rankRaw = entry.rank ?? entry.best_rank;
    return {{
      color: entry.color,
      votes,
      rank: isFiniteRank(rankRaw) ? Number(rankRaw) : 9999,
      correct: !!entry.correct,
      confidence: total > 0 ? votes / total : 0
    }};
  }}
  function renderPixelChoice(entry, selected = false) {{
    const confidence = Number.isFinite(entry.confidence) ? entry.confidence : 0;
    const width = Math.max(2, Math.min(100, Math.round(confidence * 100)));
    const rankLabel = isFiniteRank(entry.rank) ? "#" + entry.rank : "n/a";
    const role = selected ? (entry.correct ? "shown correct" : "shown prediction") : (entry.correct ? "correct answer" : "candidate");
    const badge = entry.correct ? " <span class='pixel-badge correct-answer'>correct</span>" : "";
    return "<div class='pixel-choice " + (entry.correct ? "correct" : "wrong") + (selected ? " selected" : "") + "' data-entry-key='" + escapeHtml(pixelEntryKey(entry)) + "'>" +
      "<span class='pixel-swatch" + swatchClass(entry.color) + "' style='background:" + colorHex(entry.color) + "'></span>" +
      "<span><span class='pixel-choice-title'>" + escapeHtml(colorLabel(entry.color)) + " · " + role + badge + "</span><br>" +
      "<span class='pixel-choice-sub'>" + escapeHtml(rankLabel) + " · " + entry.votes + " vote" + (entry.votes === 1 ? "" : "s") + "</span></span>" +
      "<span class='pixel-confidence'>" + (confidence * 100).toFixed(1) + "%</span>" +
      "<span class='pixel-confidence-bar'><span style='width:" + width + "%'></span></span>" +
      "</div>";
  }}
  function updatePixelPopoverSelection(cellEl, cellData, entry, useCorrectLabel = false) {{
    const selectedEntry = normalizeDisplayEntry(cellData, entry, useCorrectLabel);
    const selectedInfo = cellEl.querySelector(".pixel-selected-info");
    if (selectedInfo) {{
      selectedInfo.innerHTML = "<div class='pixel-selected-title'>Currently shown</div>" + renderPixelChoice(selectedEntry, true);
    }}
    const selectedKey = pixelEntryKey(selectedEntry);
    cellEl.querySelectorAll(".pixel-popover > .pixel-choice").forEach((choiceEl) => {{
      choiceEl.classList.toggle("selected", choiceEl.getAttribute("data-entry-key") === selectedKey);
      choiceEl.classList.toggle("hidden-selected-duplicate", choiceEl.getAttribute("data-entry-key") === selectedKey);
    }});
  }}
  function buildPixelPopover(cell, rIdx, cIdx) {{
    if (!cell) return "";
    const total = Number(cell.total_votes || 0);
    const entropy = Number.isFinite(cell.entropy) ? cell.entropy : 0;
    const uniqueColors = Number(cell.unique_colors_total || 0);
    const majority = Object.prototype.hasOwnProperty.call(cell, "majority_color") ? colorLabel(cell.majority_color) : "n/a";
    const entries = buildColorEntries(cell).slice(0, 12);
    const choices = entries.map((entry) => {{
      return renderPixelChoice(entry);
    }}).join("");
    return "<div class='pixel-popover' role='tooltip'>" +
      "<div class='pixel-popover-header'><span>Pixel (" + rIdx + ", " + cIdx + ")</span><span>true " + escapeHtml(colorLabel(cell.color)) + "</span></div>" +
      "<div class='pixel-popover-meta'>" +
        "<span>Total votes: " + total + "</span><span>Unique: " + uniqueColors + "</span>" +
        "<span>Entropy: " + entropy.toFixed(2) + "</span><span>Majority: " + escapeHtml(majority) + "</span>" +
      "</div>" +
      "<div class='pixel-selected-info'></div>" +
      (choices || "<div class='diff-note'>No vote choices stored for this pixel.</div>") +
      "</div>";
  }}
  function buildTooltip(cell) {{
    if (!cell) {{
      return "No data for this pixel.";
    }}
    const correctVotes = cell.correct_votes || 0;
    const correctRank = cell.correct_best_rank;
    const diffCount = cell.diff_count || 0;
    const diffZ = Number.isFinite(cell.diff_z) ? cell.diff_z : 0;
    const uniqueColors = cell.unique_colors_total || 0;
    const entropy = Number.isFinite(cell.entropy) ? cell.entropy : 0;
    const variants = cell.variants || [];
    const lines = [];
    const correctLine = "Correct " + colorLabel(cell.color) + ": " + correctVotes + " vote" + (correctVotes === 1 ? "" : "s") + (Number.isFinite(correctRank) ? " (best #" + correctRank + ")" : "");
    lines.push(correctLine);
    if (variants.length) {{
      const wrongLines = variants.map(v => colorLabel(v.color) + ": " + v.votes + " vote" + (v.votes === 1 ? "" : "s") + " (best #" + v.best_rank + ")");
      lines.push("Wrong colors: " + wrongLines.join(" | "));
    }} else if (diffCount) {{
      lines.push("Wrong colors present but not listed.");
    }} else {{
      lines.push("No differing votes.");
    }}
    if (metricMode === "wrong_votes") {{
      lines.push("Metric (wrong votes): " + diffCount + " (z=" + diffZ.toFixed(2) + ")");
    }} else if (metricMode === "unique_colors") {{
      lines.push("Metric (unique colors): " + uniqueColors + " distinct values");
    }} else if (metricMode === "entropy") {{
      lines.push("Metric (entropy): " + entropy.toFixed(2) + " bits");
    }}
    return lines.join(" · ");
  }}
  function getRankEntries(cell) {{
    if (Array.isArray(cell?.ranked_values) && cell.ranked_values.length) {{
      const entries = cell.ranked_values.map((entry) => {{
        const rankRaw = entry.rank ?? entry.best_rank;
        return {{
          rank: isFiniteRank(rankRaw) ? Number(rankRaw) : 9999,
          color: entry.color,
          votes: Number(entry.votes || 0),
          correct: !!entry.correct
        }};
      }});
      entries.sort((a, b) => a.rank - b.rank || (b.votes ?? 0) - (a.votes ?? 0) || (a.correct === b.correct ? 0 : (a.correct ? -1 : 1)));
      return entries;
    }}
    const variants = Array.isArray(cell?.variants) ? cell.variants : [];
    const entries = variants.map(v => (({{
      rank: isFiniteRank(v.best_rank) ? Number(v.best_rank) : 9999,
      color: v.color,
      votes: v.votes ?? 0,
      correct: false
    }})));
    if (cell && Object.prototype.hasOwnProperty.call(cell, "color")) {{
      const correctRank = isFiniteRank(cell.correct_best_rank) ? Number(cell.correct_best_rank) : 9999;
      entries.push({{ rank: correctRank, color: cell.color, votes: cell.correct_votes ?? 0, correct: true }});
    }}
    entries.sort((a, b) => a.rank - b.rank || (b.votes ?? 0) - (a.votes ?? 0) || (a.correct === b.correct ? 0 : (a.correct ? -1 : 1)));
    return entries;
  }}
  function resolveEntryColor(entry, fallback) {{
    if (!entry || !Object.prototype.hasOwnProperty.call(entry, "color")) return fallback;
    return entry.color;
  }}
  function applyCellDisplay(cellEl, cellData, entry, metricText, opts = {{}}) {{
    const useCorrectLabel = !!opts.showCorrectLabel;
    const colorVal = resolveEntryColor(entry, cellData.color);
    const label = colorLabel(colorVal);
    cellEl.style.background = cellBackground(colorVal, cellData.color);
    const isCorrectShown = colorVal === cellData.color || useCorrectLabel;
    cellEl.classList.toggle("showing-correct", isCorrectShown);
    cellEl.classList.toggle("showing-wrong", !isCorrectShown);
    const colorEl = cellEl.querySelector(".cell-color");
    if (colorEl) colorEl.textContent = label;
    const correctionEl = cellEl.querySelector(".cell-correction");
    if (correctionEl) {{
      correctionEl.innerHTML = colorVal !== cellData.color ? renderCorrection(colorVal, cellData.color) : "";
    }}
    const countEl = cellEl.querySelector(".cell-count");
    if (countEl) {{
      countEl.textContent = metricText;
    }}
    updatePixelPopoverSelection(cellEl, cellData, entry, useCorrectLabel);
  }}
  function nextVoteIndex(cellData, currentIdx) {{
    const ranked = getRankEntries(cellData);
    if (!ranked.length) return null;
    const baseColor = cellData.color;
    let next = currentIdx;
    let guard = ranked.length;
    do {{
      next = (next + 1) % ranked.length;
      const entry = ranked[next];
      const colorVal = resolveEntryColor(entry, baseColor);
      if (colorVal !== baseColor || ranked.length === 1) return next;
      guard -= 1;
    }} while (guard > 0);
    return null;
  }}
  function attachGridInteractions(item) {{
    const gridEl = container.querySelector(".diff-grid");
    if (!gridEl || !item.diff_map) return;
    const rows = item.diff_map || [];
    gridEl.querySelectorAll(".diff-cell").forEach((cellEl) => {{
      const r = parseInt(cellEl.getAttribute("data-row") || "-1", 10);
      const c = parseInt(cellEl.getAttribute("data-col") || "-1", 10);
      if (Number.isNaN(r) || Number.isNaN(c)) return;
      const cellData = rows[r]?.[c];
      if (!cellData) return;
      const ranked = getRankEntries(cellData);
      const metricText = cellEl.getAttribute("data-metric") || "";
      const defaultEntry = cellData.wrong && ranked.length ? ranked[0] : null;
      cellEl.dataset.defaultIndex = defaultEntry ? "0" : "-1";
      cellEl.dataset.cycleIndex = "-1";
      cellEl.dataset.locked = "0";
      // ensure initial display matches default state
      applyCellDisplay(cellEl, cellData, defaultEntry, metricText);

      if (ranked.length > 1) {{
        cellEl.addEventListener("click", (ev) => {{
          if (ev && (ev.metaKey || ev.ctrlKey)) {{
            cellEl.dataset.cycleIndex = "-1";
            cellEl.dataset.locked = "0";
            applyCellDisplay(cellEl, cellData, defaultEntry, metricText);
            return;
          }}
          let currentIdx = parseInt(cellEl.dataset.cycleIndex || "-1", 10);
          const nextIdx = nextVoteIndex(cellData, Number.isNaN(currentIdx) ? -1 : currentIdx);
          if (nextIdx === null) {{
            cellEl.dataset.cycleIndex = "-1";
            cellEl.dataset.locked = "0";
            applyCellDisplay(cellEl, cellData, defaultEntry, metricText);
            return;
          }}
          cellEl.dataset.cycleIndex = String(nextIdx);
          cellEl.dataset.locked = "1";
          applyCellDisplay(cellEl, cellData, ranked[nextIdx], metricText);
        }});
      }}
    }});
  }}
  function renderOverviewVotes(voteSummary) {{
    if (!voteSummary || !voteSummary.top_ranks || !voteSummary.top_ranks.length) {{
      return "<p class='diff-note'>No vote data found; the diff map still shows the correct grid with zero diff counts.</p>";
    }}
    const rows = voteSummary.top_ranks.slice(0, 8).map(r => "<span class='item'>Rank " + r.rank + ": " + r.votes + " vote" + (r.votes === 1 ? "" : "s") + "</span>");
    return "<div class='diff-summary'>" + rows.join("") + "</div>";
  }}
  function renderGrid(item) {{
    if (!item.has_solution || !item.diff_map || !item.diff_map.length) {{
      return "<p class='diff-note'>Solution grid unavailable for this item.</p>";
    }}
    const cols = Math.max(item.cols || 0, item.diff_map[0] ? item.diff_map[0].length : 0, 1);
    let gridHtml = "<div class='diff-grid' style='grid-template-columns:repeat(" + cols + ", 30px);'>";
    item.diff_map.forEach((row, rIdx) => {{
      row.forEach((cell, cIdx) => {{
        const diff = cell.diff_count || 0;
        const wrong = !!cell.wrong;
        const totalVotes = cell.total_votes || 0;
        const uniqueColors = cell.unique_colors_total || 0;
        const entropy = Number.isFinite(cell.entropy) ? cell.entropy : 0;
        const allAgree = totalVotes > 0 && uniqueColors === 1;
        const uncertain = uniqueColors >= 3 || entropy >= 0.5;
        const aria = escapeHtml(buildTooltip(cell));
        const popover = buildPixelPopover(cell, rIdx, cIdx);
        let cls = "diff-cell";
        if (allAgree) cls += " agree";
        if (wrong) cls += " wrong";
        if (uncertain) cls += " uncertain";
        if (getRankEntries(cell).length > 1) cls += " toggleable";
        const wrongMark = wrong ? "<span class='cell-wrong'>×</span>" : "";
        let metricText;
        if (metricMode === "wrong_votes") {{
          metricText = "W" + String(diff);
        }} else if (metricMode === "unique_colors") {{
          const uniqueColors = cell.unique_colors_total || 0;
          metricText = "U" + String(uniqueColors);
        }} else {{
          const entropy = Number.isFinite(cell.entropy) ? cell.entropy : 0;
          metricText = "H" + (entropy ? entropy.toFixed(1) : "0.0");
        }}
        const ranked = getRankEntries(cell);
        const topEntry = ranked[0];
        const displayColor = wrong && topEntry ? resolveEntryColor(topEntry, cell.color) : cell.color;
        const metricAttr = String(metricText || "").replace(/\"/g, "&quot;");
        const countText = metricText;
        const showingCorrect = displayColor === cell.color;
        const showingClass = showingCorrect ? " showing-correct" : " showing-wrong";
        const correctionHtml = wrong && !showingCorrect ? renderCorrection(displayColor, cell.color) : "";
        gridHtml += '<div class=\"' + cls + showingClass + '\" tabindex=\"0\" aria-label=\"' + aria + '\" data-row=\"' + rIdx + '\" data-col=\"' + cIdx + '\" data-metric=\"' + metricAttr + '\" style=\"background:' + cellBackground(displayColor, cell.color) + ';\">' +
                    wrongMark +
                    "<span class='cell-correction'>" + correctionHtml + "</span>" +
                    \"<span class='cell-color'>\" + colorLabel(displayColor) + \"</span>\" +
                    \"<span class='cell-count'>\" + countText + \"</span>\" +
                    popover +
                    \"</div>\";
      }});
    }});
    gridHtml += "</div>";
    const legend = [
      "<strong>How to read:</strong>",
      "• Cell background = color for the current view (top vote by default).",
      "• Amber outline = high uncertainty (entropy ≥ 0.5 bits or at least 3 unique colors).",
      "• Red outline/× = top vote disagrees with the solution; split cell is shown prediction on the left, correct answer on the right.",
      "• Hover/focus a pixel for the currently shown value, color alternatives, vote count, confidence, and best rank.",
      "• The top-right badge always shows the selected metric: W=wrong votes, U=unique colors, H=entropy.",
      "• Click cycles through vote-ranked colors; Ctrl/Cmd-click resets. Metric number stays tied to your selected metric."
    ].join(" ");
    return "<div class='diff-grid-wrapper'><div class='diff-grid-label'>Correct grid with per-pixel metrics</div>" + gridHtml + "<div class='diff-legend'>" + legend + "</div></div>";
  }}
  function summarizePixelUncertainty(item) {{
    const stats = {{ variable: 0, highEntropy: 0, wrong: 0, wrongUncertain: 0, maxEntropy: 0, maxUnique: 0 }};
    const rows = item?.diff_map || [];
    rows.forEach((row) => {{
      (row || []).forEach((cell) => {{
        if (!cell) return;
        const uniqueColors = Number(cell.unique_colors_total || 0);
        const entropy = Number.isFinite(cell.entropy) ? cell.entropy : 0;
        const wrong = !!cell.wrong;
        if (uniqueColors > 1) stats.variable += 1;
        if (entropy >= 0.5) stats.highEntropy += 1;
        if (wrong) stats.wrong += 1;
        if (wrong && (uniqueColors >= 3 || entropy >= 0.5)) stats.wrongUncertain += 1;
        stats.maxEntropy = Math.max(stats.maxEntropy, entropy);
        stats.maxUnique = Math.max(stats.maxUnique, uniqueColors);
      }});
    }});
    return stats;
  }}
  function render() {{
    const item = items[idx];
    if (!item) {{
      container.innerHTML = "<p class='diff-note'>No item data available.</p>";
      return;
    }}
    posEl.textContent = idx + 1;
    totalEl.textContent = items.length;
    viewLabel.textContent = depth === 0 ? "Overview" : "Diff Map";
    jump.value = String(idx);
    const voteSummary = item.vote_summary || {{}};
    const pixelStats = summarizePixelUncertainty(item);
    const attemptedBadge =
      "<span class='diff-badge" + (item.attempted ? "" : " warning") + "'>" + (item.attempted ? "Model output" : "No model output") + "</span>";
    let html = "<div class='diff-card-header'><div><strong>" + item.task_id + "</strong> · Item " + item.item_index + "</div>" + attemptedBadge + "</div>";
    html += "<div class='diff-summary'>";
    html += "<span class='item'>Best Pixel Acc @1: <strong>" + (item.pixel_accuracy_top1 || 0).toFixed(3) + "</strong></span>";
    html += "<span class='item'>Best Pixel Acc @2: " + (item.pixel_accuracy_top2 || 0).toFixed(3) + "</span>";
    html += "<span class='item'>Unique Predictions: " + (voteSummary.unique_predictions || 0) + "</span>";
    html += "<span class='item'>Total Votes: " + (voteSummary.total_votes || 0) + "</span>";
    html += "<span class='item'>Source: " + (voteSummary.source || "unknown") + "</span>";
    html += "<span class='item'>Wrong Pixels: " + pixelStats.wrong + "</span>";
    html += "<span class='item'>Wrong+Uncertain: " + pixelStats.wrongUncertain + "</span>";
    html += "<span class='item'>Variable Pixels: " + pixelStats.variable + "</span>";
    html += "<span class='item'>High Entropy: " + pixelStats.highEntropy + "</span>";
    html += "<span class='item'>Max Entropy: " + pixelStats.maxEntropy.toFixed(2) + "</span>";
    html += "<span class='item'>Max Unique Colors: " + pixelStats.maxUnique + "</span>";
    html += "</div>";
    if (item.status) {{
      html += "<p class='diff-note'>" + item.status + "</p>";
    }}
    html += depth === 0 ? renderOverviewVotes(voteSummary) : renderGrid(item);
    container.innerHTML = html;
    if (depth === 1) {{
      attachGridInteractions(item);
    }}
  }}
  function rebuildJump() {{
    const opts = items.map((item, i) => "<option value='" + i + "'>" + item.task_id + " · item " + item.item_index + " (top2 " + (item.top2_score || 0).toFixed(3) + ", pix2 " + (item.pixel_accuracy_top2 || 0).toFixed(3) + ")</option>");
    jump.innerHTML = opts.join("");
  }}

  const prevBtn = document.getElementById("prev-item");
  const nextBtn = document.getElementById("next-item");
  const backBtn = document.getElementById("view-back");
  const forwardBtn = document.getElementById("view-forward");

  async function bootstrap() {{
    if (!container) return;
    try {{
      if (!loaded) {{
        const inlineEl = document.getElementById('inline-diff-data');
        let loadedFromInline = false;
        if (inlineEl && inlineEl.textContent) {{
          try {{
            const data = JSON.parse(inlineEl.textContent);
            diffItems = Array.isArray(data) ? data : [];
            items = diffItems;
            loaded = true;
            loadedFromInline = true;
          }} catch (e) {{
            console.warn('Inline diff data parse failed, will try fetch.', e);
          }}
        }}
        if (!loadedFromInline) {{
          const resp = await fetch('item_diff_data.json', {{ cache: 'no-cache' }});
          if (!resp.ok) throw new Error('Failed to load item_diff_data.json');
          const data = await resp.json();
          diffItems = Array.isArray(data) ? data : [];
          items = diffItems;
          loaded = true;
        }}
      }}
    }} catch (err) {{
      console.error('Diff explorer load failed', err);
      container.innerHTML = "<p class='diff-note'>Unable to load diff data: " + err + "</p>";
      return;
    }}

    if (!items.length) {{
      container.innerHTML = "<p class='diff-note'>No item-level records found.</p>";
      return;
    }}

    prevBtn.addEventListener("click", () => {{
      idx = (idx - 1 + items.length) % items.length;
      render();
    }});
    nextBtn.addEventListener("click", () => {{
      idx = (idx + 1) % items.length;
      render();
    }});
    backBtn.addEventListener("click", () => {{
      depth = Math.max(0, depth - 1);
      render();
    }});
    forwardBtn.addEventListener("click", () => {{
      depth = Math.min(1, depth + 1);
      render();
    }});
    jump.addEventListener("change", (e) => {{
      const val = parseInt(e.target.value, 10);
      if (!Number.isNaN(val)) {{
        idx = Math.min(Math.max(val, 0), items.length - 1);
        render();
      }}
    }});
    if (metricSelect) {{
      metricSelect.addEventListener("change", (e) => {{
        const val = String(e.target.value);
        if (["wrong_votes", "unique_colors", "entropy"].includes(val)) {{
          metricMode = val;
          render();
        }}
      }});
    }}

    try {{
      rebuildJump();
      render();
    }} catch (err) {{
      console.error("Diff explorer render failed", err);
      container.innerHTML = "<p class='diff-note'>Unable to render diff explorer: " + err + "</p>";
    }}
  }}

  bootstrap();
}})();
</script>
"""
    body = header + nav + explorer
    html = _html_shell("ARC Prize 2026 - Item Diff Explorer", _wrap_container(body), width_1600=True)
    out_path = os.path.join(plot_output_dir, "item_diff_explorer.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
