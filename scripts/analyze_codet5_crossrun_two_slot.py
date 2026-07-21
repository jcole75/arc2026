#!/usr/bin/env python3
"""Evaluate simple two-slot allocations across two saved CodeT5 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _key(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"))


def _old_occurrence_top2(diagnostics_dir: Path) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for index, path in enumerate(sorted(diagnostics_dir.glob("*.json")), start=1):
        payload = json.loads(path.read_text())
        task_key = str(payload.get("task_key") or path.stem)
        pool = payload.get("candidate_pool") or payload.get("ranked_candidates") or []
        rows = []
        seen: set[str] = set()
        for first_seen, raw in enumerate(pool):
            if not isinstance(raw, dict) or not isinstance(raw.get("grid"), list):
                continue
            grid_key = _key(raw["grid"])
            if grid_key in seen:
                continue
            seen.add(grid_key)
            rows.append(
                (
                    float(raw.get("occurrence_count") or 0.0),
                    float(raw.get("score") or 0.0),
                    float(raw.get("beam_logprob") or 0.0),
                    -first_seen,
                    grid_key,
                )
            )
        rows.sort(reverse=True)
        top = [row[-1] for row in rows[:2]]
        selected[task_key] = {
            "top": top,
            "ratio12": rows[0][0] / max(1.0, rows[1][0]) if len(rows) > 1 else float("inf"),
            "gap12": rows[0][0] - rows[1][0] if len(rows) > 1 else rows[0][0],
        }
        if index % 20 == 0:
            print(f"loaded {index} old-run diagnostics", flush=True)
    return selected


def _current_top2(sweep_path: Path) -> dict[str, list[str]]:
    payload = json.loads(sweep_path.read_text())
    votes = next(row for row in payload["results"] if row["name"] == "votes")
    return {str(key): list(values[:2]) for key, values in votes["selected"].items()}


def _distinct(*groups: list[str]) -> list[str]:
    out: list[str] = []
    for group in groups:
        for value in group:
            if value not in out:
                out.append(value)
    return out


def _strategies(old_record: dict[str, Any], current: list[str]) -> dict[str, list[str]]:
    old = list(old_record["top"])
    old1 = old[:1]
    old2 = old[:2]
    current1 = current[:1]
    current2 = current[:2]
    output = {
        "current_top2": current2,
        "old_top2": old2,
        "old1_current1": _distinct(old1, current1)[:2],
        "old1_current_best_distinct": _distinct(old1, current2)[:2],
        "current1_old_best_distinct": _distinct(current1, old2)[:2],
        "agree_then_current2_else_old1_current1": (
            _distinct(old1, current2)[:2]
            if old1 and current1 and old1[0] == current1[0]
            else _distinct(old1, current1)[:2]
        ),
        "agree_then_old2_else_old1_current1": (
            _distinct(old2)[:2]
            if old1 and current1 and old1[0] == current1[0]
            else _distinct(old1, current1)[:2]
        ),
    }
    ratio12 = float(old_record["ratio12"])
    for threshold in (1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 20.0):
        label = str(threshold).replace(".", "p")
        output[f"old1_if_ratio_gt_{label}_else_current_top2"] = (
            _distinct(old1, current2)[:2] if ratio12 > threshold else current2
        )
    return output


def _parts(task_key: str) -> tuple[str, int]:
    task_id, _, suffix = task_key.rpartition("_")
    return task_id, int(suffix)


def _evaluate(
    predictions: dict[str, dict[str, list[str]]],
    solutions: dict[str, Any],
    allowed_ids: set[str],
) -> dict[str, dict[str, Any]]:
    names = next(iter(predictions.values())).keys()
    output: dict[str, dict[str, Any]] = {}
    for name in names:
        top1_points = top2_points = 0.0
        top1_items = top2_items = 0
        top1_keys: list[str] = []
        top2_keys: list[str] = []
        for task_key, rows in predictions.items():
            task_id, item_index = _parts(task_key)
            if task_id not in allowed_ids:
                continue
            targets = solutions[task_id]
            target_key = _key(targets[item_index])
            weight = 1.0 / len(targets)
            selected = rows[name]
            if selected and selected[0] == target_key:
                top1_points += weight
                top1_items += 1
                top1_keys.append(task_key)
            if target_key in selected[:2]:
                top2_points += weight
                top2_items += 1
                top2_keys.append(task_key)
        denom = max(1, len(allowed_ids))
        output[name] = {
            "top1_points": top1_points,
            "top2_points": top2_points,
            "top1": top1_points / denom,
            "top2": top2_points / denom,
            "top1_items": top1_items,
            "top2_items": top2_items,
            "top1_keys": top1_keys,
            "top2_keys": top2_keys,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-diagnostics", type=Path, required=True)
    parser.add_argument("--current-sweep", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--holdout-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old = _old_occurrence_top2(args.old_diagnostics)
    current = _current_top2(args.current_sweep)
    shared = sorted(set(old) & set(current))
    predictions = {key: _strategies(old[key], current[key]) for key in shared}
    solutions = json.loads(args.solutions.read_text())
    all_ids = set(solutions)
    holdout_ids = set(args.holdout_ids.read_text().split())
    nonholdout_ids = all_ids - holdout_ids
    payload = {
        "old_diagnostics": str(args.old_diagnostics),
        "current_sweep": str(args.current_sweep),
        "shared_items": len(shared),
        "all": _evaluate(predictions, solutions, all_ids),
        "holdout30": _evaluate(predictions, solutions, holdout_ids),
        "nonholdout90": _evaluate(predictions, solutions, nonholdout_ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    for split in ("all", "holdout30", "nonholdout90"):
        print(split)
        for name, row in payload[split].items():
            print(name, row["top1_points"], row["top2_points"], row["top1_items"], row["top2_items"])


if __name__ == "__main__":
    main()
