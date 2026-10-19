#!/usr/bin/env python3
"""Freeze and host-score a completed native CodeT5-large holdout30 run."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any


ATTEMPTS = ("attempt_1", "attempt_2")
EXPECTED_TASKS = 30
EXPECTED_QUERIES = 50
SCHEMA = "arc2026.codet5-large-holdout30-host-score.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: cannot read JSON from {path}: {exc}") from exc


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def valid_grid(value: Any) -> tuple[bool, str]:
    """Return whether value is a bounded rectangular ARC grid."""

    if not isinstance(value, list) or not value:
        return False, "grid is not a non-empty list"
    if len(value) > 30:
        return False, "grid has more than 30 rows"
    width: int | None = None
    for row_index, row in enumerate(value):
        if not isinstance(row, list) or not row:
            return False, f"row {row_index} is not a non-empty list"
        if len(row) > 30:
            return False, f"row {row_index} has more than 30 cells"
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False, "grid is not rectangular"
        for col_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                return False, f"cell {row_index},{col_index} is not an integer in [0, 9]"
    return True, "valid"


def _grid_shape(value: list[list[int]]) -> tuple[int, int]:
    return len(value), len(value[0])


def strict_pixel_accuracy(candidate: Any, gold: Any) -> float:
    """Return exact-shape pixel accuracy; malformed or wrong-shape is zero."""

    candidate_ok, _ = valid_grid(candidate)
    gold_ok, _ = valid_grid(gold)
    if not candidate_ok or not gold_ok:
        return 0.0
    if _grid_shape(candidate) != _grid_shape(gold):
        return 0.0
    pixels = len(gold) * len(gold[0])
    matches = sum(
        left == right
        for candidate_row, gold_row in zip(candidate, gold, strict=True)
        for left, right in zip(candidate_row, gold_row, strict=True)
    )
    return matches / pixels if pixels else 0.0


def _same_grid(left: Any, right: Any) -> bool:
    left_ok, _ = valid_grid(left)
    right_ok, _ = valid_grid(right)
    return bool(left_ok and right_ok and left == right)


def _finite_nonnegative(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def _challenge_contract(challenges: Any) -> tuple[list[str], dict[str, int], list[str]]:
    """Validate the input-only challenge panel and return ordered coverage."""

    issues: list[str] = []
    if not isinstance(challenges, dict):
        return [], {}, ["challenges root must be a JSON object"]
    task_ids = [str(task_id) for task_id in challenges]
    query_counts: dict[str, int] = {}
    for task_id in task_ids:
        task = challenges[task_id]
        if not isinstance(task, dict):
            issues.append(f"{task_id}: challenge task is not an object")
            query_counts[task_id] = 0
            continue
        train = task.get("train")
        if not isinstance(train, list) or not train:
            issues.append(f"{task_id}: train is missing or empty")
        else:
            for index, pair in enumerate(train):
                if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                    issues.append(f"{task_id}: train[{index}] must contain input/output")
                    continue
                for field in ("input", "output"):
                    valid, reason = valid_grid(pair.get(field))
                    if not valid:
                        issues.append(f"{task_id}: train[{index}].{field}: {reason}")
        tests = task.get("test")
        if not isinstance(tests, list) or not tests:
            issues.append(f"{task_id}: test is missing or empty")
            query_counts[task_id] = 0
            continue
        query_counts[task_id] = len(tests)
        for index, query in enumerate(tests):
            if not isinstance(query, dict) or set(query) != {"input"}:
                issues.append(f"{task_id}: test[{index}] must contain input only")
                continue
            valid, reason = valid_grid(query.get("input"))
            if not valid:
                issues.append(f"{task_id}: test[{index}].input: {reason}")
    return task_ids, query_counts, issues


def _freeze_clean_submission(
    raw: Any,
    task_ids: list[str],
    query_counts: dict[str, int],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Freeze deterministic sibling repair without consulting labels."""

    issues: list[str] = []
    repairs: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    clean: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(raw, dict):
        issues.append("submission root must be a JSON object")
        raw_tasks: dict[str, Any] = {}
    else:
        raw_tasks = raw

    expected = set(task_ids)
    extras = sorted(set(raw_tasks) - expected)
    if extras:
        issues.append(f"extra submission tasks: {extras}")

    for task_id in task_ids:
        raw_rows = raw_tasks.get(task_id)
        if not isinstance(raw_rows, list):
            issues.append(f"{task_id}: missing or non-list submission rows")
            raw_rows = []
        expected_count = query_counts.get(task_id, 0)
        if len(raw_rows) != expected_count:
            issues.append(
                f"{task_id}: submitted {len(raw_rows)} rows, expected {expected_count}"
            )
        rows: list[dict[str, Any]] = []
        for index in range(expected_count):
            raw_row = raw_rows[index] if index < len(raw_rows) else None
            row_issues: list[str] = []
            if not isinstance(raw_row, dict):
                row_issues.append("row is missing or not an object")
                values: dict[str, Any] = {name: None for name in ATTEMPTS}
                extra_keys: list[str] = []
            else:
                extra_keys = sorted(set(raw_row) - set(ATTEMPTS))
                if extra_keys:
                    row_issues.append(f"unexpected row fields: {extra_keys}")
                values = {name: raw_row.get(name) for name in ATTEMPTS}
                for name in ATTEMPTS:
                    if name not in raw_row:
                        row_issues.append(f"{name} is missing")

            statuses = {
                name: valid_grid(values[name]) for name in ATTEMPTS
            }
            first_valid = statuses[ATTEMPTS[0]][0]
            second_valid = statuses[ATTEMPTS[1]][0]
            if first_valid and not second_valid:
                values[ATTEMPTS[1]] = copy.deepcopy(values[ATTEMPTS[0]])
                repairs.append(
                    {
                        "task_id": task_id,
                        "query_index": index,
                        "copied_from": ATTEMPTS[0],
                        "copied_to": ATTEMPTS[1],
                        "reason": "sibling_valid_only",
                    }
                )
                statuses[ATTEMPTS[1]] = valid_grid(values[ATTEMPTS[1]])
            elif second_valid and not first_valid:
                values[ATTEMPTS[0]] = copy.deepcopy(values[ATTEMPTS[1]])
                repairs.append(
                    {
                        "task_id": task_id,
                        "query_index": index,
                        "copied_from": ATTEMPTS[1],
                        "copied_to": ATTEMPTS[0],
                        "reason": "sibling_valid_only",
                    }
                )
                statuses[ATTEMPTS[0]] = valid_grid(values[ATTEMPTS[0]])

            for name in ATTEMPTS:
                if not statuses[name][0]:
                    row_issues.append(f"{name}: {statuses[name][1]}")
            if row_issues:
                invalid.append(
                    {
                        "task_id": task_id,
                        "query_index": index,
                        "issues": row_issues,
                        "both_attempts_invalid": not any(
                            valid_grid(values[name])[0] for name in ATTEMPTS
                        ),
                    }
                )
            rows.append({name: values[name] for name in ATTEMPTS})
        clean[task_id] = rows

    coverage_complete = not issues
    return clean, {
        "schema": "arc2026.codet5-large-holdout30-repair-report.v1",
        "label_free_selection": True,
        "repair_policy": "copy the sole valid sibling attempt; never consult gold; never invent both-invalid grids",
        "expected_task_count": len(task_ids),
        "expected_query_count": sum(query_counts.values()),
        "coverage_complete": coverage_complete,
        "issues": issues,
        "repairs": repairs,
        "repair_count": len(repairs),
        "invalid_queries": invalid,
        "invalid_query_count": len(invalid),
        "both_attempts_invalid_count": sum(
            int(row["both_attempts_invalid"]) for row in invalid
        ),
    }


def _load_solutions(
    solutions: Any,
    task_ids: list[str],
    query_counts: dict[str, int],
) -> tuple[dict[str, list[Any]], list[str]]:
    issues: list[str] = []
    if not isinstance(solutions, dict):
        return {}, ["solutions root must be a JSON object"]
    expected = set(task_ids)
    extras = sorted(set(solutions) - expected)
    if extras:
        issues.append(f"extra solution tasks: {extras}")
    selected: dict[str, list[Any]] = {}
    for task_id in task_ids:
        values = solutions.get(task_id)
        if not isinstance(values, list):
            issues.append(f"{task_id}: solution rows are missing or not a list")
            selected[task_id] = []
            continue
        selected[task_id] = values
        expected_count = query_counts.get(task_id, 0)
        if len(values) != expected_count:
            issues.append(
                f"{task_id}: solutions contain {len(values)} rows, expected {expected_count}"
            )
        for index, grid in enumerate(values):
            valid, reason = valid_grid(grid)
            if not valid:
                issues.append(f"{task_id}: solution[{index}]: {reason}")
    return selected, issues


def _score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
    query_counts: dict[str, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_rows: list[dict[str, Any]] = []
    top1_outputs = top2_outputs = 0
    top1_pixel: list[float] = []
    top2_pixel: list[float] = []
    exact_top1_tasks: list[str] = []
    exact_top2_tasks: list[str] = []
    for task_id in task_ids:
        expected_count = query_counts.get(task_id, 0)
        rows = submission.get(task_id, [])
        gold_rows = solutions.get(task_id, [])
        query_rows: list[dict[str, Any]] = []
        task_top1 = task_top2 = 0
        for index in range(expected_count):
            row = rows[index] if index < len(rows) and isinstance(rows[index], dict) else {}
            gold = gold_rows[index] if index < len(gold_rows) else None
            attempt_1 = row.get(ATTEMPTS[0])
            attempt_2 = row.get(ATTEMPTS[1])
            exact_1 = _same_grid(attempt_1, gold)
            exact_2 = _same_grid(attempt_2, gold)
            pixel_1 = strict_pixel_accuracy(attempt_1, gold)
            pixel_2 = strict_pixel_accuracy(attempt_2, gold)
            top1 = int(exact_1)
            top2 = int(exact_1 or exact_2)
            task_top1 += top1
            task_top2 += top2
            top1_outputs += top1
            top2_outputs += top2
            top1_pixel.append(pixel_1)
            top2_pixel.append(max(pixel_1, pixel_2))
            query_rows.append(
                {
                    "query_index": index,
                    "attempt_1_valid": valid_grid(attempt_1)[0],
                    "attempt_2_valid": valid_grid(attempt_2)[0],
                    "attempt_1_strict_pixel_accuracy": pixel_1,
                    "attempt_2_strict_pixel_accuracy": pixel_2,
                    "top1_exact": bool(exact_1),
                    "top2_exact": bool(exact_1 or exact_2),
                }
            )
        task_top1_solved = expected_count > 0 and task_top1 == expected_count
        task_top2_solved = expected_count > 0 and task_top2 == expected_count
        if task_top1_solved:
            exact_top1_tasks.append(task_id)
        if task_top2_solved:
            exact_top2_tasks.append(task_id)
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": expected_count,
                "submitted_query_count": len(rows),
                "top1_exact_outputs": task_top1,
                "top2_exact_outputs": task_top2,
                "fully_solved_top1": task_top1_solved,
                "fully_solved_top2": task_top2_solved,
                "queries": query_rows,
            }
        )

    query_count = sum(query_counts.values())
    summary = {
        "task_count": len(task_ids),
        "query_count": query_count,
        "top1_exact_outputs": top1_outputs,
        "top2_exact_outputs": top2_outputs,
        "top1_exact_output_rate": top1_outputs / query_count if query_count else 0.0,
        "top2_exact_output_rate": top2_outputs / query_count if query_count else 0.0,
        "mean_query_strict_pixel_accuracy_top1": (
            sum(top1_pixel) / len(top1_pixel) if top1_pixel else 0.0
        ),
        "mean_query_strict_pixel_accuracy_top2": (
            sum(top2_pixel) / len(top2_pixel) if top2_pixel else 0.0
        ),
        "mean_per_query_strict_pixel_accuracy": (
            sum(top2_pixel) / len(top2_pixel) if top2_pixel else 0.0
        ),
        "fully_solved_tasks_top1": len(exact_top1_tasks),
        "fully_solved_tasks_top2": len(exact_top2_tasks),
        "exact_top1_task_ids": exact_top1_tasks,
        "exact_top2_task_ids": exact_top2_tasks,
    }
    return summary, task_rows


def _runtime(run_root: Path) -> dict[str, Any] | None:
    path = run_root / "timing.json"
    if not path.is_file():
        return None
    payload = load_json(path, "timing")
    if not isinstance(payload, dict):
        return {"path": str(path.resolve()), "sha256": sha256(path), "invalid": True}
    elapsed = _finite_nonnegative(payload.get("solver_wall_seconds"))
    if elapsed is None:
        started = _finite_nonnegative(payload.get("started_unix"))
        finished = _finite_nonnegative(payload.get("solver_finished_unix"))
        if started is not None and finished is not None and finished >= started:
            elapsed = finished - started
    result = {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "solver_wall_seconds": elapsed,
    }
    for key in ("started_unix", "solver_finished_unix"):
        if key in payload:
            result[key] = payload[key]
    return result


def _solver_exit_receipt(run_root: Path) -> dict[str, Any]:
    complete = run_root / "SOLVER_COMPLETE"
    running = run_root / "RUNNING"
    started = run_root / "STARTED"
    failed = run_root / "FAILED"
    if running.is_file():
        raise RuntimeError(f"solver is still marked running: {running}")
    if failed.is_file() and not complete.is_file():
        raise RuntimeError(f"solver failed before terminal completion: {failed}")
    if not complete.is_file():
        raise RuntimeError(f"solver exit marker is missing: {complete}")
    return {
        "solver_exit_verified": True,
        "marker": str(complete.resolve()),
        "marker_sha256": sha256(complete),
        "started_marker_present": started.is_file(),
        "failed_marker_present": failed.is_file(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    work = run_root / "work"
    raw_path = work / "submission.json"
    clean_path = run_root / "submission_clean.json"
    repair_path = run_root / "repair_report.json"
    score_path = run_root / "host_score.json"
    verified_path = run_root / "SCORE_VERIFIED"

    if not run_root.is_dir():
        raise SystemExit(f"run root does not exist: {run_root}")
    exit_receipt = _solver_exit_receipt(run_root)
    if not raw_path.is_file():
        raise SystemExit(f"raw submission is missing: {raw_path}")
    if not args.challenges.is_file():
        raise SystemExit(f"challenges file is missing: {args.challenges}")
    if not args.solutions.is_file():
        raise SystemExit(f"solutions file is missing: {args.solutions}")

    # The raw submission and challenges are the only inputs opened before the
    # label-free clean artifact is frozen.  In particular, do not hash/read
    # the solutions file in this phase.
    raw = load_json(raw_path, "submission")
    challenges = load_json(args.challenges, "challenges")
    task_ids, query_counts, challenge_issues = _challenge_contract(challenges)
    clean, repair = _freeze_clean_submission(raw, task_ids, query_counts)
    repair["raw_submission_path"] = str(raw_path.resolve())
    repair["raw_submission_sha256"] = sha256(raw_path)
    repair["challenges_path"] = str(args.challenges.resolve())
    repair["challenges_sha256"] = sha256(args.challenges)
    repair["challenge_issues"] = challenge_issues
    repair["coverage_complete"] = bool(
        repair["coverage_complete"] and not challenge_issues
    )
    repair["clean_submission_path"] = str(clean_path.resolve())
    write_json(clean_path, clean)
    repair["clean_submission_sha256"] = sha256(clean_path)
    repair["clean_submission_valid"] = bool(
        repair["coverage_complete"]
        and not repair["invalid_queries"]
        and len(task_ids) == EXPECTED_TASKS
        and sum(query_counts.values()) == EXPECTED_QUERIES
    )
    write_json(repair_path, repair)

    # Gold is opened only after submission_clean.json and repair_report.json
    # have been written and hashed.
    solutions = load_json(args.solutions, "solutions")
    selected_solutions, solution_issues = _load_solutions(
        solutions, task_ids, query_counts
    )
    summary, task_rows = _score(clean, selected_solutions, task_ids, query_counts)
    full_panel = (
        len(task_ids) == EXPECTED_TASKS
        and sum(query_counts.values()) == EXPECTED_QUERIES
        and not challenge_issues
        and not solution_issues
        and set(selected_solutions) == set(task_ids)
    )
    two_attempts_each = bool(repair["clean_submission_valid"])
    clean_ok = bool(repair["clean_submission_valid"] and full_panel)
    score_verified = bool(
        exit_receipt["solver_exit_verified"]
        and full_panel
        and clean_ok
        and two_attempts_each
    )
    runtime = _runtime(run_root)
    native_reports = sorted(
        path
        for path in (work / "test_reports").glob("codet5_large_holdout30_11250_3000*.json")
        if path.is_file()
    )
    native_logs = sorted(
        path for path in (work / "run_logs").glob("*") if path.is_file()
    )
    host_score: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "verified" if score_verified else "incomplete_or_unclean",
        "score_verified": score_verified,
        "solver_exit": exit_receipt,
        "provenance": {
            "run_root": str(run_root),
            "work_dir": str(work),
            "raw_submission": str(raw_path.resolve()),
            "clean_submission": str(clean_path.resolve()),
            "repair_report": str(repair_path.resolve()),
            "challenges": str(args.challenges.resolve()),
            "solutions": str(args.solutions.resolve()),
            "native_test_reports": [str(path.resolve()) for path in native_reports],
            "native_run_logs": [str(path.resolve()) for path in native_logs],
            "solutions_opened_after_clean_freeze": True,
            "selection_used_solution_labels": False,
            "repair_used_solution_labels": False,
            "scoring": "host-side strict exact-shape pixel scoring",
        },
        "hashes": {
            "raw_submission_sha256": sha256(raw_path),
            "clean_submission_sha256": sha256(clean_path),
            "repair_report_sha256": sha256(repair_path),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "timing_sha256": runtime.get("sha256") if runtime else None,
            "native_test_report_sha256": {
                str(path.resolve()): sha256(path) for path in native_reports
            },
            "native_run_log_sha256": {
                str(path.resolve()): sha256(path) for path in native_logs
            },
        },
        "coverage": {
            "expected_task_count": len(task_ids),
            "expected_query_count": sum(query_counts.values()),
            "expected_task_count_target": EXPECTED_TASKS,
            "expected_query_count_target": EXPECTED_QUERIES,
            "raw_submission_task_count": len(raw) if isinstance(raw, dict) else 0,
            "clean_submission_task_count": len(clean),
            "clean_submission_valid": repair["clean_submission_valid"],
            "full_panel": full_panel,
            "two_attempts_each": two_attempts_each,
        },
        "validation": {
            "challenge_issues": challenge_issues,
            "solution_issues": solution_issues,
            "repair_issues": repair["issues"],
            "invalid_query_count": repair["invalid_query_count"],
            "both_attempts_invalid_count": repair["both_attempts_invalid_count"],
        },
        "score": summary,
        "scores": summary,
        "taskwise": task_rows,
        "task_rows": task_rows,
        "runtime": runtime,
    }
    write_json(score_path, host_score)

    # Never leave a stale verification sentinel after a failed re-score.
    verified_path.unlink(missing_ok=True)
    if score_verified:
        verified_path.write_text("verified\n", encoding="utf-8")

    print(json.dumps(host_score, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
