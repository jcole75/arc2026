#!/usr/bin/env python3
"""Evaluate frozen shadow-screen forecasts against a host-only outcome ledger.

This is deliberately offline.  It reads a frozen panel manifest, completed
shadow-screen roots produced by ``run_arc_shadow_screen_20260909.py``, and a
separate host-only outcome ledger.  It never reads challenge solutions, query
outputs, model responses outside the screen receipts, or routing state.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

PANEL_SCHEMA = "opencode-triage-development-panel-v1"
SCREEN_SUMMARY_SCHEMA = "arc2-shadow-screen-summary-v1"
SCREEN_RECEIPT_SCHEMA = "arc2-shadow-screen-task-receipt-v1"
OUTCOME_SCHEMA = "arc2-shadow-screen-outcome-ledger-v1"
OUTPUT_SCHEMA = "arc2-shadow-screen-forecast-evaluation-v1"
OUTCOME_CLASSES = {
    "solved_within_budget",
    "not_solved_after_adequate_budget",
    "censored_or_insufficient_evidence",
    "infrastructure_invalid",
    "unknown",
}
FORECAST_STATUSES = {"complete", "abstain", "missing"}
FIXED_FALSE_NEGATIVE_THRESHOLD = 0.5


class EvaluationError(ValueError):
    """Raised for an unsafe, ambiguous, or schema-invalid evaluation input."""


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _nonnegative_number(value: Any, label: str) -> float:
    if not _finite_number(value) or float(value) < 0:
        raise EvaluationError(f"{label} must be a finite nonnegative number")
    return float(value)


def _nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise EvaluationError(f"{label} must be a nonnegative integer")
    return value


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise EvaluationError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"invalid {label}: {path}: {exc}") from exc


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        import os
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_panel_manifest(path: Path) -> dict[str, Any]:
    """Load only the frozen manifest metadata; never opens challenges/solutions."""
    path = Path(path).expanduser()
    if path.is_symlink():
        raise EvaluationError(f"panel manifest must not be a symlink: {path}")
    path = Path(os.path.abspath(path))
    manifest = _read_json(path, "panel manifest")
    if not isinstance(manifest, dict) or manifest.get("schema") != PANEL_SCHEMA:
        raise EvaluationError("unsupported panel manifest schema")
    task_ids = manifest.get("task_ids")
    if not isinstance(task_ids, list) or not task_ids or any(
        type(task_id) is not str or not task_id.strip() for task_id in task_ids
    ):
        raise EvaluationError("panel manifest task_ids must be a nonempty string list")
    if len(set(task_ids)) != len(task_ids):
        raise EvaluationError("panel manifest contains duplicate task IDs")
    if manifest.get("task_count") != len(task_ids):
        raise EvaluationError("panel manifest task_count does not match task_ids")
    expected_queries = manifest.get("expected_queries")
    if type(expected_queries) is not int or expected_queries < 0:
        raise EvaluationError("panel manifest expected_queries must be a nonnegative integer")
    challenge_sha = manifest.get("challenge_sha256")
    if type(challenge_sha) is not str or len(challenge_sha) != 64:
        raise EvaluationError("panel manifest challenge_sha256 is missing or malformed")
    manifest_sha = _sha256_file(path)
    return {
        "path": str(path),
        "manifest_sha256": manifest_sha,
        "challenge_sha256": challenge_sha,
        "schema": manifest["schema"],
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "expected_queries": expected_queries,
    }


def _validate_probability(value: Any, label: str) -> float:
    if not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
        raise EvaluationError(f"{label} must be finite and in [0,1]")
    return float(value)


def _validate_estimate(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvaluationError(f"{label} must be an object")
    required = {"solve_probability", "expected_seconds", "rule_hypothesis", "uncertainty"}
    if set(value) != required:
        raise EvaluationError(f"{label} must use the closed four-field screen schema")
    probability = _validate_probability(value["solve_probability"], f"{label}.solve_probability")
    seconds = value["expected_seconds"]
    if not _finite_number(seconds) or float(seconds) <= 0:
        raise EvaluationError(f"{label}.expected_seconds must be positive and finite")
    for key in ("rule_hypothesis", "uncertainty"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise EvaluationError(f"{label}.{key} must be a nonempty string")
    return {
        "solve_probability": probability,
        "expected_seconds": float(seconds),
        "rule_hypothesis": value["rule_hypothesis"],
        "uncertainty": value["uncertainty"],
    }


def _validate_summary_identity(summary: Mapping[str, Any], panel: Mapping[str, Any], path: Path) -> int:
    if summary.get("schema") != SCREEN_SUMMARY_SCHEMA:
        raise EvaluationError(f"unsupported forecast summary schema: {path}")
    if summary.get("status") != "complete":
        raise EvaluationError(f"forecast summary is not complete: {path}")
    seed = summary.get("seed")
    if type(seed) is not int:
        raise EvaluationError(f"forecast summary seed must be an integer: {path}")
    panel_hash = summary.get("panel_sha256")
    manifest_hash = summary.get("panel_manifest_sha256")
    # The real screen runner binds the challenge artifact.  Require that
    # binding, and validate any optional manifest binding independently so a
    # contradictory second hash cannot pass an ``or`` check.
    if panel_hash != panel["challenge_sha256"]:
        raise EvaluationError(f"forecast summary panel challenge hash mismatch: {path}")
    if manifest_hash is not None and manifest_hash != panel["manifest_sha256"]:
        raise EvaluationError(f"forecast summary panel manifest hash mismatch: {path}")
    task_budget = summary.get("task_budget_seconds")
    if not _finite_number(task_budget) or float(task_budget) <= 0:
        raise EvaluationError(f"forecast summary task_budget_seconds must be positive: {path}")
    task_order = summary.get("task_order")
    if task_order is not None and (
        not isinstance(task_order, list)
        or any(type(task_id) is not str for task_id in task_order)
    ):
        raise EvaluationError(f"forecast summary task_order must be a string list: {path}")
    for key, expected in (
        ("shadow_only", True),
        ("query_outputs_read", False),
        ("solver_code_executed", False),
        ("sorting_or_routing", False),
    ):
        if summary.get(key) is not expected:
            raise EvaluationError(f"forecast summary violates {key}: {path}")
    if summary.get("task_order") is not None and summary.get("task_order") != panel["task_ids"]:
        raise EvaluationError(f"forecast summary task order/panel mismatch: {path}")
    if summary.get("task_count") is not None and summary.get("task_count") != panel["task_count"]:
        raise EvaluationError(f"forecast summary task count/panel mismatch: {path}")
    return seed


def _validate_cost(
    summary: Mapping[str, Any],
    receipt_records: Mapping[str, Mapping[str, Any]],
    expected_task_count: int,
) -> dict[str, Any]:
    wall_present = "seconds" in summary and summary.get("seconds") is not None
    wall_seconds = (
        _nonnegative_number(summary["seconds"], "forecast summary seconds")
        if wall_present
        else None
    )
    task_seconds_values: list[float] = []
    task_seconds_missing_count = max(0, expected_task_count - len(receipt_records))
    for task_id, record in receipt_records.items():
        if "seconds" in record and record["seconds"] is not None:
            task_seconds_values.append(
                _nonnegative_number(record["seconds"], f"receipt {task_id} seconds")
            )
        else:
            task_seconds_missing_count += 1
    task_seconds_complete = (
        task_seconds_missing_count == 0 and len(receipt_records) == expected_task_count
    )
    raw_tokens = summary.get("full_token_lower_bounds")
    tokens: dict[str, int] = {}
    missing_token_fields: list[str] = []
    if isinstance(raw_tokens, Mapping):
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if key not in raw_tokens or raw_tokens.get(key) is None:
                missing_token_fields.append(key)
                continue
            tokens[key] = _nonnegative_int(raw_tokens[key], f"forecast {key}")
    else:
        missing_token_fields.extend(("prompt_tokens", "completion_tokens", "total_tokens"))
    return {
        "wall_seconds": wall_seconds,
        "wall_seconds_available": wall_present,
        "task_seconds_sum": sum(task_seconds_values) if task_seconds_complete else None,
        "task_seconds_sum_available": task_seconds_complete,
        "task_seconds_missing_count": task_seconds_missing_count,
        "prompt_tokens_lower_bound": tokens.get("prompt_tokens"),
        "completion_tokens_lower_bound": tokens.get("completion_tokens"),
        "total_tokens_lower_bound": tokens.get("total_tokens"),
        "token_lower_bounds_available": not missing_token_fields,
        "missing_token_fields": missing_token_fields,
    }


def load_forecast_root(root: Path, panel: Mapping[str, Any]) -> dict[str, Any]:
    """Load one completed v3 screen root and its task receipts."""
    root = Path(root).expanduser()
    if root.is_symlink():
        raise EvaluationError(f"forecast root must not be a symlink: {root}")
    root = Path(os.path.abspath(root))
    if not root.is_dir() or root.is_symlink():
        raise EvaluationError(f"forecast root must be a directory: {root}")
    summary_path = root / "SUMMARY.json"
    summary = _read_json(summary_path, "forecast summary")
    if not isinstance(summary, Mapping):
        raise EvaluationError(f"forecast summary must be an object: {summary_path}")
    seed = _validate_summary_identity(summary, panel, summary_path)
    task_order = summary.get("task_order", panel["task_ids"])
    if not isinstance(task_order, list) or any(type(task_id) is not str for task_id in task_order):
        raise EvaluationError(f"forecast task order must be a string list: {summary_path}")
    results = summary.get("results")
    if not isinstance(results, list):
        raise EvaluationError(f"forecast summary results must be a list: {summary_path}")
    summary_by_id: dict[str, dict[str, Any]] = {}
    for index, result in enumerate(results):
        if not isinstance(result, Mapping):
            raise EvaluationError(f"forecast result {index} is not an object: {summary_path}")
        task_id = result.get("task_id")
        if task_id not in panel["task_ids"]:
            raise EvaluationError(f"forecast result has task outside panel: {task_id!r}")
        if task_id in summary_by_id:
            raise EvaluationError(f"duplicate forecast task ID {task_id} in {summary_path}")
        status = result.get("status")
        if status not in {"complete", "abstain"}:
            raise EvaluationError(f"invalid forecast status for {task_id}: {status!r}")
        estimate = result.get("estimate")
        if status == "complete":
            estimate = _validate_estimate(estimate, f"forecast {task_id} estimate")
        elif estimate is not None:
            raise EvaluationError(f"abstain forecast must not contain estimate: {task_id}")
        summary_by_id[task_id] = {
            "task_id": task_id,
            "status": status,
            "estimate": estimate,
            "seconds": result.get("seconds"),
            "error": result.get("error"),
        }
    if set(task_order) != set(panel["task_ids"]) or len(task_order) != len(panel["task_ids"]):
        raise EvaluationError(f"forecast task order is not the full panel: {summary_path}")
    tasks_dir = root / "tasks"
    receipt_by_id: dict[str, dict[str, Any]] = {}
    if tasks_dir.exists():
        if not tasks_dir.is_dir() or tasks_dir.is_symlink():
            raise EvaluationError(f"forecast tasks path is not a directory: {tasks_dir}")
        for entry in tasks_dir.iterdir():
            if entry.name not in panel["task_ids"]:
                raise EvaluationError(f"forecast receipt has task outside panel: {entry.name}")
            receipt_path = entry / "RECEIPT.json"
            if not receipt_path.exists():
                continue
            receipt = _read_json(receipt_path, "task forecast receipt")
            if not isinstance(receipt, Mapping) or receipt.get("schema") != SCREEN_RECEIPT_SCHEMA:
                raise EvaluationError(f"unsupported task receipt schema: {receipt_path}")
            if receipt.get("task_id") != entry.name:
                raise EvaluationError(f"task receipt ID/path mismatch: {receipt_path}")
            if receipt.get("request_seed") != seed:
                raise EvaluationError(f"task receipt seed mismatch: {receipt_path}")
            if entry.name in receipt_by_id:
                raise EvaluationError(f"duplicate task receipt ID {entry.name}")
            status = receipt.get("status")
            if status not in {"complete", "abstain"}:
                raise EvaluationError(f"invalid task receipt status {status!r}: {receipt_path}")
            estimate = receipt.get("estimate")
            if status == "complete":
                estimate = _validate_estimate(estimate, f"task receipt {entry.name} estimate")
            elif estimate is not None:
                raise EvaluationError(f"abstain task receipt has estimate: {receipt_path}")
            receipt_by_id[entry.name] = {
                "task_id": entry.name,
                "status": status,
                "estimate": estimate,
                "seconds": receipt.get("seconds"),
                "error": receipt.get("error"),
            }
    records: dict[str, dict[str, Any]] = {}
    for task_id in panel["task_ids"]:
        summary_record = summary_by_id.get(task_id)
        receipt_record = receipt_by_id.get(task_id)
        if receipt_record is not None and summary_record is not None:
            if receipt_record["status"] != summary_record["status"]:
                raise EvaluationError(f"summary/receipt status mismatch for {task_id}: {root}")
            if receipt_record["estimate"] != summary_record["estimate"]:
                raise EvaluationError(f"summary/receipt estimate mismatch for {task_id}: {root}")
        # A task is available only when its immutable per-task receipt exists.
        # A summary-only entry remains a missing receipt for honest coverage.
        if receipt_record is None:
            records[task_id] = {"status": "missing", "estimate": None, "seconds": None, "error": "missing_task_receipt"}
        else:
            records[task_id] = receipt_record
    return {
        "root": str(root),
        "summary_path": str(summary_path),
        "summary_sha256": _sha256_file(summary_path),
        "seed": seed,
        "records": records,
        "cost": _validate_cost(summary, receipt_by_id, panel["task_count"]),
        "summary": {
            "model": summary.get("model"),
            "base_url": summary.get("base_url"),
            "concurrency": summary.get("concurrency"),
            "task_budget_seconds": summary.get("task_budget_seconds"),
        },
    }


def _validate_ledger_record(record: Mapping[str, Any], panel: Mapping[str, Any], budget: float) -> dict[str, Any]:
    task_id = record.get("task_id")
    if task_id not in panel["task_ids"]:
        raise EvaluationError(f"outcome ledger task is outside panel: {task_id!r}")
    seed = record.get("seed")
    if type(seed) is not int:
        raise EvaluationError(f"outcome ledger seed must be an integer for {task_id}")
    observed = record.get("observed_through_budget")
    if type(observed) is not bool:
        raise EvaluationError(f"observed_through_budget must be boolean for {task_id}/{seed}")
    elapsed = _nonnegative_number(record.get("elapsed_horizon_seconds"), f"elapsed horizon {task_id}/{seed}")
    outcome = record.get("outcome_class")
    if outcome not in OUTCOME_CLASSES:
        raise EvaluationError(f"invalid outcome class {outcome!r} for {task_id}/{seed}")
    credit = record.get("fractional_top2_credit")
    if credit is not None:
        credit = _validate_probability(credit, f"fractional_top2_credit {task_id}/{seed}")
    if observed:
        if elapsed + 1e-9 < budget:
            raise EvaluationError(f"observed-through-budget record ends before B: {task_id}/{seed}")
        if credit is None:
            raise EvaluationError(f"observed-through-budget record needs fractional credit: {task_id}/{seed}")
        if outcome == "solved_within_budget" and credit <= 0:
            raise EvaluationError(f"solved record needs positive top2 credit: {task_id}/{seed}")
        if outcome == "not_solved_after_adequate_budget" and credit != 0.0:
            raise EvaluationError(f"not-solved record needs zero top2 credit: {task_id}/{seed}")
        if outcome in {"censored_or_insufficient_evidence", "infrastructure_invalid", "unknown"}:
            raise EvaluationError(f"incomplete/invalid outcome cannot be observed-through-budget: {task_id}/{seed}")
    else:
        if credit is not None:
            raise EvaluationError(f"incomplete outcome must not carry a score: {task_id}/{seed}")
        if outcome in {"solved_within_budget", "not_solved_after_adequate_budget"}:
            raise EvaluationError(f"adequate outcome must be observed-through-budget: {task_id}/{seed}")
    return {
        "task_id": task_id,
        "seed": seed,
        "observed_through_budget": observed,
        "fractional_top2_credit": credit,
        "elapsed_horizon_seconds": elapsed,
        "outcome_class": outcome,
    }


def load_outcome_ledger(
    path: Path,
    panel: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    expected_budget: float | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load the explicitly host-only outcome ledger; no solution files are read."""
    path = Path(path).expanduser()
    if path.is_symlink():
        raise EvaluationError(f"host-only outcome ledger must not be a symlink: {path}")
    path = Path(os.path.abspath(path))
    ledger = _read_json(path, "host-only outcome ledger")
    if not isinstance(ledger, Mapping) or ledger.get("schema") != OUTCOME_SCHEMA:
        raise EvaluationError("unsupported host-only outcome ledger schema")
    panel_hash = ledger.get("panel_sha256")
    manifest_hash = ledger.get("panel_manifest_sha256")
    if panel_hash != panel["challenge_sha256"]:
        raise EvaluationError("outcome ledger panel challenge hash mismatch")
    if manifest_hash is not None and manifest_hash != panel["manifest_sha256"]:
        raise EvaluationError("outcome ledger panel manifest hash mismatch")
    budget = ledger.get("solver_budget_seconds")
    if not _finite_number(budget) or float(budget) <= 0:
        raise EvaluationError("outcome ledger solver_budget_seconds must be positive")
    if expected_budget is not None and abs(float(budget) - float(expected_budget)) > 1e-9:
        raise EvaluationError("outcome ledger solver_budget_seconds does not match the screen task budget")
    configured_seeds = ledger.get("seeds")
    if configured_seeds is not None:
        if (
            not isinstance(configured_seeds, list)
            or any(type(seed) is not int for seed in configured_seeds)
            or len(set(configured_seeds)) != len(configured_seeds)
        ):
            raise EvaluationError("outcome ledger seeds must be a unique integer list")
        if sorted(configured_seeds) != sorted(seeds):
            raise EvaluationError("outcome ledger seeds do not match forecast seeds")
    records = ledger.get("records")
    if not isinstance(records, list):
        raise EvaluationError("outcome ledger records must be a list")
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise EvaluationError(f"outcome ledger record {index} is not an object")
        record = _validate_ledger_record(raw, panel, float(budget))
        key = (record["task_id"], record["seed"])
        if key in indexed:
            raise EvaluationError(f"duplicate outcome ledger ID/seed: {key}")
        if record["seed"] not in seeds:
            raise EvaluationError(f"outcome ledger seed not present in forecasts: {record['seed']}")
        indexed[key] = record
    return indexed


def _rank(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        mean_rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[indexed[position][0]] = mean_rank
        start = end
    return ranks


def _spearman(predictions: Sequence[float], actuals: Sequence[float]) -> float | None:
    if len(predictions) < 2:
        return None
    x = _rank(predictions)
    y = _rank(actuals)
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denominator_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    denominator_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))
    if denominator_x == 0 or denominator_y == 0:
        return None
    return numerator / (denominator_x * denominator_y)


def _forecast_coverage(rows: Sequence[Mapping[str, Any]], denominator_tasks: int) -> dict[str, Any]:
    """Report forecast availability on the complete task denominator.

    ``forecast_status`` is deliberately kept separate from outcome eligibility:
    an abstention or a missing receipt is unavailable screen signal, not a
    negative solvability label.  These counts make it impossible to read the
    available-only ranking metrics as full-panel coverage.
    """
    counts = Counter(row.get("forecast_status") for row in rows)
    complete = counts["complete"]
    abstain = counts["abstain"]
    missing = counts["missing"]
    denominator = int(denominator_tasks)
    if denominator <= 0:
        raise EvaluationError("forecast coverage denominator must be positive")
    return {
        "denominator_tasks": denominator,
        "complete_count": complete,
        "complete_fraction": complete / denominator,
        "abstain_count": abstain,
        "abstain_fraction": abstain / denominator,
        "missing_count": missing,
        "missing_fraction": missing / denominator,
        "unavailable_count": abstain + missing,
        "unavailable_fraction": (abstain + missing) / denominator,
        "available_only_metrics": True,
    }


def _paired_task_metrics(
    per_seed: Sequence[Mapping[str, Any]],
    panel: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize the two seeded forecasts with task IDs as the unit.

    The first gate has two paired seeds over the same tasks.  Pooling their
    rows would make 15 tasks look like 30 independent examples, so this report
    keeps seed agreement and task-level mean prediction/credit separate.  It
    intentionally does not fit a calibrator or simulate routing.
    """
    base = {
        "independence_unit": "task_id",
        "task_count": panel["task_count"],
        "seed_count": len(per_seed),
        "pooled_task_seed_rows_are_not_independent": True,
    }
    if len(per_seed) != 2:
        return {
            **base,
            "status": "unavailable",
            "reason": "paired_metrics_require_exactly_two_forecast_seeds",
        }

    by_seed = []
    for metrics in per_seed:
        by_seed.append({row["task_id"]: row for row in metrics["rows"]})
    probability_pairs: list[tuple[float, float]] = []
    outcome_pairs: list[tuple[float, float]] = []
    eligible_task_rows: list[tuple[float, float]] = []
    for task_id in panel["task_ids"]:
        first = by_seed[0].get(task_id)
        second = by_seed[1].get(task_id)
        if first is None or second is None:
            continue
        first_probability = first.get("solve_probability")
        second_probability = second.get("solve_probability")
        if first_probability is not None and second_probability is not None:
            probability_pairs.append((float(first_probability), float(second_probability)))
        first_credit = first.get("fractional_top2_credit")
        second_credit = second.get("fractional_top2_credit")
        first_observed = first.get("observed_through_budget") and first.get("outcome_class") in {
            "solved_within_budget",
            "not_solved_after_adequate_budget",
        }
        second_observed = second.get("observed_through_budget") and second.get("outcome_class") in {
            "solved_within_budget",
            "not_solved_after_adequate_budget",
        }
        if first_observed and second_observed and first_credit is not None and second_credit is not None:
            outcome_pairs.append((float(first_credit), float(second_credit)))
            if first_probability is not None and second_probability is not None:
                eligible_task_rows.append(
                    (
                        (float(first_probability) + float(second_probability)) / 2.0,
                        (float(first_credit) + float(second_credit)) / 2.0,
                    )
                )

    probability_differences = [abs(first - second) for first, second in probability_pairs]
    outcome_agreement_count = sum(first == second for first, second in outcome_pairs)
    return {
        **base,
        "status": "available",
        "paired_forecast_task_count": len(probability_pairs),
        "rank_correlation_between_seed_forecasts": _spearman(
            [first for first, _second in probability_pairs],
            [second for _first, second in probability_pairs],
        ),
        "mean_absolute_probability_difference": (
            sum(probability_differences) / len(probability_differences)
            if probability_differences
            else None
        ),
        "paired_observed_outcome_task_count": len(outcome_pairs),
        "paired_outcome_agreement_count": outcome_agreement_count,
        "paired_outcome_disagreement_count": len(outcome_pairs) - outcome_agreement_count,
        "paired_outcome_agreement_fraction": (
            outcome_agreement_count / len(outcome_pairs) if outcome_pairs else None
        ),
        "paired_eligible_task_count": len(eligible_task_rows),
        "rank_correlation_task_mean_prediction_vs_task_mean_credit": _spearman(
            [prediction for prediction, _credit in eligible_task_rows],
            [credit for _prediction, credit in eligible_task_rows],
        ),
    }


def _metrics_for_seed(seed: int, panel: Mapping[str, Any], forecast: Mapping[str, Any], ledger: Mapping[tuple[str, int], Mapping[str, Any]], budget: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task_id in panel["task_ids"]:
        forecast_record = forecast["records"][task_id]
        outcome = ledger.get((task_id, seed))
        outcome_class = outcome["outcome_class"] if outcome else "unknown"
        observed = bool(outcome and outcome["observed_through_budget"])
        credit = outcome["fractional_top2_credit"] if observed else None
        available = forecast_record["status"] == "complete" and forecast_record["estimate"] is not None
        probability = forecast_record["estimate"]["solve_probability"] if available else None
        rows.append({
            "task_id": task_id,
            "forecast_status": forecast_record["status"],
            "solve_probability": probability,
            "outcome_record_present": outcome is not None,
            "observed_through_budget": observed,
            "outcome_class": outcome_class,
            "fractional_top2_credit": credit,
        })
    observed_rows = [row for row in rows if row["observed_through_budget"] and row["outcome_class"] in {"solved_within_budget", "not_solved_after_adequate_budget"}]
    eligible = [row for row in observed_rows if row["solve_probability"] is not None]
    squared_errors = [(row["solve_probability"] - row["fractional_top2_credit"]) ** 2 for row in eligible]
    uniform_squared_errors = [
        (0.5 - row["fractional_top2_credit"]) ** 2 for row in eligible
    ]
    rankable = sorted(eligible, key=lambda row: (-row["solve_probability"], row["task_id"]))
    ranks = {row["task_id"]: index + 1 for index, row in enumerate(rankable)}
    false_negatives = [
        {
            "task_id": row["task_id"],
            "solve_probability": row["solve_probability"],
            "fractional_top2_credit": row["fractional_top2_credit"],
            "reason": "fixed_midpoint_probability_below_0.5",
        }
        for row in eligible
        if row["fractional_top2_credit"] > 0 and row["solve_probability"] < FIXED_FALSE_NEGATIVE_THRESHOLD
    ]
    positive_missing = [
        row["task_id"] for row in observed_rows
        if row["fractional_top2_credit"] > 0 and row["solve_probability"] is None
    ]
    status_counts = Counter(row["forecast_status"] for row in rows)
    outcome_counts = Counter(row["outcome_class"] for row in rows if row["outcome_record_present"])
    known_outcome_count = len(observed_rows)
    incomplete_outcome_count = (
        sum((task_id, seed) not in ledger for task_id in panel["task_ids"])
        + outcome_counts["unknown"]
        + outcome_counts["censored_or_insufficient_evidence"]
        + outcome_counts["infrastructure_invalid"]
    )
    return {
        "seed": seed,
        "denominator_tasks": panel["task_count"],
        "observed_through_budget_count": sum(row["observed_through_budget"] for row in rows),
        "eligible_observed_through_budget_count": len(eligible),
        "forecast_available_count": sum(row["solve_probability"] is not None for row in rows),
        "forecast_available_observed_through_budget_count": len(eligible),
        "forecast_abstain_count": status_counts["abstain"],
        "forecast_missing_count": status_counts["missing"],
        "outcome_missing_count": sum((task_id, seed) not in ledger for task_id in panel["task_ids"]),
        "unknown_or_censored_count": outcome_counts["unknown"] + outcome_counts["censored_or_insufficient_evidence"],
        "infrastructure_invalid_count": outcome_counts["infrastructure_invalid"],
        "solved_within_budget_count": outcome_counts["solved_within_budget"],
        "not_solved_after_adequate_budget_count": outcome_counts["not_solved_after_adequate_budget"],
        "top2_credit_sum_full_denominator": sum((row["fractional_top2_credit"] or 0.0) for row in rows),
        "top2_credit_sum_status": "lower_bound_incomplete" if incomplete_outcome_count else "complete",
        "forecast_mse": (sum(squared_errors) / len(squared_errors)) if squared_errors else None,
        "uniform_probability_0_5_mse": (sum(uniform_squared_errors) / len(uniform_squared_errors)) if uniform_squared_errors else None,
        "ranking": {
            "rankable_count": len(rankable),
            "spearman_rank_correlation": _spearman(
                [row["solve_probability"] for row in rankable],
                [row["fractional_top2_credit"] for row in rankable],
            ),
            "ranked_tasks": [
                {
                    "rank": ranks[row["task_id"]],
                    "task_id": row["task_id"],
                    "solve_probability": row["solve_probability"],
                    "fractional_top2_credit": row["fractional_top2_credit"],
                }
                for row in rankable
            ],
        },
        "false_negatives": {
            "threshold_tuned": False,
            "fixed_probability_threshold": FIXED_FALSE_NEGATIVE_THRESHOLD,
            "available_forecast_count": len(false_negatives),
            "records": false_negatives,
            "positive_outcomes_missing_or_abstain": positive_missing,
        },
        "forecast_coverage": _forecast_coverage(rows, panel["task_count"]),
        "rows": rows,
        "known_outcome_count": known_outcome_count,
        "incomplete_outcome_count": incomplete_outcome_count,
        "solver_budget_seconds": budget,
    }


def evaluate(panel_manifest: Path, forecast_roots: Sequence[Path], outcome_ledger: Path) -> dict[str, Any]:
    if not forecast_roots:
        raise EvaluationError("at least one forecast root is required")
    panel = load_panel_manifest(panel_manifest)
    forecasts = [load_forecast_root(root, panel) for root in forecast_roots]
    seeds = [run["seed"] for run in forecasts]
    if len(set(seeds)) != len(seeds):
        raise EvaluationError(f"duplicate forecast seed: {seeds}")
    budget_values = [run["summary"].get("task_budget_seconds") for run in forecasts]
    if any(not _finite_number(value) or float(value) <= 0 for value in budget_values):
        raise EvaluationError("every forecast root must declare a positive task budget")
    budgets = [float(value) for value in budget_values]
    if max(budgets) - min(budgets) > 1e-9:
        raise EvaluationError("forecast roots use different task budgets")
    budget = budgets[0]
    ledger = load_outcome_ledger(outcome_ledger, panel, seeds, expected_budget=budget)
    per_seed = []
    for forecast in forecasts:
        per_seed.append(_metrics_for_seed(forecast["seed"], panel, forecast, ledger, budget))
    eligible_rows = [
        row
        for metrics in per_seed
        for row in metrics["rows"]
        if row["observed_through_budget"] and row["outcome_class"] in {"solved_within_budget", "not_solved_after_adequate_budget"} and row["solve_probability"] is not None
    ]
    squared_errors = [(row["solve_probability"] - row["fractional_top2_credit"]) ** 2 for row in eligible_rows]
    uniform_squared_errors = [(0.5 - row["fractional_top2_credit"]) ** 2 for row in eligible_rows]
    incomplete_outcome_count = sum(x["incomplete_outcome_count"] for x in per_seed)
    full_denominator_pairs = panel["task_count"] * len(seeds)
    forecast_complete_count = sum(
        metrics["forecast_coverage"]["complete_count"] for metrics in per_seed
    )
    forecast_abstain_count = sum(
        metrics["forecast_coverage"]["abstain_count"] for metrics in per_seed
    )
    forecast_missing_count = sum(
        metrics["forecast_coverage"]["missing_count"] for metrics in per_seed
    )
    aggregate = {
        "denominator_tasks": panel["task_count"],
        "forecast_seed_count": len(seeds),
        "full_denominator_task_seed_pairs": full_denominator_pairs,
        "observed_through_budget_count": sum(x["observed_through_budget_count"] for x in per_seed),
        "eligible_observed_through_budget_count": len(eligible_rows),
        "forecast_available_count": sum(x["forecast_available_count"] for x in per_seed),
        "forecast_available_observed_through_budget_count": sum(x["forecast_available_observed_through_budget_count"] for x in per_seed),
        "forecast_abstain_count": sum(x["forecast_abstain_count"] for x in per_seed),
        "forecast_missing_count": sum(x["forecast_missing_count"] for x in per_seed),
        "outcome_missing_count": sum(x["outcome_missing_count"] for x in per_seed),
        "unknown_or_censored_count": sum(x["unknown_or_censored_count"] for x in per_seed),
        "infrastructure_invalid_count": sum(x["infrastructure_invalid_count"] for x in per_seed),
        "solved_within_budget_count": sum(x["solved_within_budget_count"] for x in per_seed),
        "not_solved_after_adequate_budget_count": sum(x["not_solved_after_adequate_budget_count"] for x in per_seed),
        "top2_credit_sum_full_denominator": sum(x["top2_credit_sum_full_denominator"] for x in per_seed),
        "top2_credit_sum_status": "lower_bound_incomplete" if incomplete_outcome_count else "complete",
        "forecast_mse": (sum(squared_errors) / len(squared_errors)) if squared_errors else None,
        "uniform_probability_0_5_mse": (sum(uniform_squared_errors) / len(uniform_squared_errors)) if uniform_squared_errors else None,
        "coverage": {
            "observed_through_budget_fraction": sum(x["observed_through_budget_count"] for x in per_seed) / (panel["task_count"] * len(seeds)),
            "forecast_available_fraction": sum(x["forecast_available_count"] for x in per_seed) / (panel["task_count"] * len(seeds)),
            "eligible_forecast_fraction_of_full_denominator": len(eligible_rows) / (panel["task_count"] * len(seeds)),
            "eligible_forecast_fraction_of_observed": (len(eligible_rows) / sum(x["observed_through_budget_count"] for x in per_seed)) if sum(x["observed_through_budget_count"] for x in per_seed) else None,
        },
        "false_negative_threshold_tuned": False,
        "fixed_false_negative_probability_threshold": FIXED_FALSE_NEGATIVE_THRESHOLD,
        "false_negative_count": sum(len(x["false_negatives"]["records"]) for x in per_seed),
        "positive_outcomes_missing_or_abstain_count": sum(len(x["false_negatives"]["positive_outcomes_missing_or_abstain"]) for x in per_seed),
        "incomplete_outcome_count": incomplete_outcome_count,
        "forecast_coverage": {
            "denominator_task_seed_pairs": full_denominator_pairs,
            "complete_count": forecast_complete_count,
            "complete_fraction": forecast_complete_count / full_denominator_pairs,
            "abstain_count": forecast_abstain_count,
            "abstain_fraction": forecast_abstain_count / full_denominator_pairs,
            "missing_count": forecast_missing_count,
            "missing_fraction": forecast_missing_count / full_denominator_pairs,
            "unavailable_count": forecast_abstain_count + forecast_missing_count,
            "unavailable_fraction": (
                (forecast_abstain_count + forecast_missing_count) / full_denominator_pairs
            ),
            "available_only_metrics": True,
        },
    }
    def sum_cost_field(field: str, availability: str) -> tuple[float | int | None, bool]:
        complete = all(run["cost"].get(availability, False) for run in forecasts)
        values = [run["cost"].get(field) for run in forecasts]
        return (sum(values) if complete and all(value is not None for value in values) else None, complete)

    wall_seconds, wall_complete = sum_cost_field("wall_seconds", "wall_seconds_available")
    task_seconds, task_complete = sum_cost_field("task_seconds_sum", "task_seconds_sum_available")
    prompt_tokens, prompt_complete = sum_cost_field("prompt_tokens_lower_bound", "token_lower_bounds_available")
    completion_tokens, completion_complete = sum_cost_field("completion_tokens_lower_bound", "token_lower_bounds_available")
    total_tokens, total_complete = sum_cost_field("total_tokens_lower_bound", "token_lower_bounds_available")
    total_cost = {
        "wall_seconds": wall_seconds,
        "wall_seconds_available": wall_complete,
        "task_seconds_sum": task_seconds,
        "task_seconds_sum_available": task_complete,
        "task_seconds_missing_count": sum(run["cost"]["task_seconds_missing_count"] for run in forecasts),
        "prompt_tokens_lower_bound": prompt_tokens,
        "completion_tokens_lower_bound": completion_tokens,
        "total_tokens_lower_bound": total_tokens,
        "token_lower_bounds_available": prompt_complete and completion_complete and total_complete,
    }
    return {
        "schema": OUTPUT_SCHEMA,
        "status": "evaluated",
        "label_safety": {
            "query_solutions_read": False,
            "query_outputs_read": False,
            "routing_or_selection_performed": False,
            "outcomes_are_explicit_host_only_input": True,
        },
        "panel": {
            "manifest_path": panel["path"],
            "manifest_sha256": panel["manifest_sha256"],
            "challenge_sha256": panel["challenge_sha256"],
            "task_count": panel["task_count"],
            "task_ids": panel["task_ids"],
            "expected_queries": panel["expected_queries"],
        },
        "solver_budget_seconds": budget,
        "aggregate": aggregate,
        "paired_task_metrics": _paired_task_metrics(per_seed, panel),
        "screen_cost": total_cost,
        "per_seed": per_seed,
        "forecast_runs": [
            {
                "seed": run["seed"],
                "root": run["root"],
                "summary_path": run["summary_path"],
                "summary_sha256": run["summary_sha256"],
                "cost": run["cost"],
            }
            for run in forecasts
        ],
        "outcome_ledger": {
            "path": str(Path(outcome_ledger).expanduser().resolve()),
            "sha256": _sha256_file(Path(outcome_ledger).expanduser().resolve()),
        },
        "semantics": {
            "mse_target": "fractional task-macro official top2 credit",
            "slow_observed_zero_included": True,
            "earlier_incomplete_unknown_excluded_from_mse": True,
            "false_negative_rule": "descriptive fixed solve_probability < 0.5; no threshold tuning",
            "expected_seconds": (
                "conditional-success estimate from the screen; not validated as "
                "a scheduling cost or speed predictor in this evaluator"
            ),
            "paired_task_metrics": (
                "paired seed agreement and rank diagnostics use task_id as the "
                "independence unit; pooled task-seed rows are descriptive only"
            ),
            "forecast_coverage": (
                "complete, abstain, and missing screen statuses are reported on "
                "the full denominator; available-only metrics exclude abstain/missing"
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-manifest", required=True, type=Path)
    parser.add_argument("--forecast-root", required=True, action="append", type=Path, help="completed screen v3 root; repeat once per seed")
    parser.add_argument("--outcome-ledger", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="optional atomic JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = evaluate(args.panel_manifest, args.forecast_root, args.outcome_ledger)
    except EvaluationError as exc:
        print(f"ERROR: {exc}")
        return 2
    if args.output:
        _atomic_json(args.output.expanduser().resolve(), result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
