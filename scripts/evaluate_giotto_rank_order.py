#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


Grid = list[list[int]]


def _is_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and value
        and all(isinstance(row, list) and row and all(isinstance(cell, int) for cell in row) for row in value)
    )


def _base_task_key(task_key: str) -> tuple[str, int]:
    head, sep, tail = str(task_key).rpartition("_")
    if sep and tail.isdigit():
        return head, int(tail)
    return str(task_key), 0


def _finite_float(value: Any, default: float = float("-inf")) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    return result if result == result else default


def _grid_equal(left: Any, right: Any) -> bool:
    return left == right


def _pixel_accuracy(pred: Any, correct: Any) -> float:
    if not isinstance(pred, list) or not isinstance(correct, list):
        return 0.0
    height = max(len(pred), len(correct))
    width = max(
        max((len(row) for row in pred if isinstance(row, list)), default=0),
        max((len(row) for row in correct if isinstance(row, list)), default=0),
    )
    if height <= 0 or width <= 0:
        return 0.0
    match = 0
    for row_idx in range(height):
        pred_row = pred[row_idx] if row_idx < len(pred) and isinstance(pred[row_idx], list) else []
        correct_row = correct[row_idx] if row_idx < len(correct) and isinstance(correct[row_idx], list) else []
        for col_idx in range(width):
            pred_cell = pred_row[col_idx] if col_idx < len(pred_row) else None
            correct_cell = correct_row[col_idx] if col_idx < len(correct_row) else None
            match += int(pred_cell == correct_cell)
    return match / float(height * width)


def _candidate_key(candidate: dict[str, Any], order: str) -> tuple[float, float, float]:
    occurrence = float(int(candidate.get("occurrence_count", 0) or 0))
    score = _finite_float(candidate.get("score"))
    beam = _finite_float(candidate.get("beam_logprob"), 0.0)
    if order == "score_first":
        return score, occurrence, beam
    if order == "occurrence_first":
        return occurrence, score, beam
    raise ValueError(f"Unsupported order: {order}")


def _select_top(candidates: list[dict[str, Any]], order: str, top_k: int = 2) -> list[dict[str, Any]]:
    ranked = sorted(candidates, key=lambda item: _candidate_key(item, order), reverse=True)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in ranked:
        grid = candidate.get("grid")
        if not _is_grid(grid):
            continue
        key = json.dumps(grid, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        selected.append(candidate)
        if len(selected) >= top_k:
            break
    return selected


def _candidate_pool(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = payload.get("ranked_candidates")
    if isinstance(candidates, list) and candidates:
        return [candidate for candidate in candidates if isinstance(candidate, dict)]
    candidates = payload.get("candidate_pool")
    if isinstance(candidates, list):
        return [candidate for candidate in candidates if isinstance(candidate, dict)]
    return []


def _evaluate_order(rows: list[dict[str, Any]], solutions: dict[str, Any], order: str) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    pixel1 = pixel2 = 0.0
    solved_top2: list[str] = []
    solved_topmax: list[str] = []
    correct_ranks: dict[str, int | None] = {}
    selected_by_key: dict[str, list[Grid]] = {}

    for payload in rows:
        task_key = str(payload.get("task_key") or "")
        base_key, item_idx = _base_task_key(task_key)
        if base_key not in solutions:
            continue
        expected_outputs = solutions[base_key]
        if item_idx >= len(expected_outputs):
            continue
        correct = expected_outputs[item_idx]
        candidates = _candidate_pool(payload)
        selected = _select_top(candidates, order, top_k=2)
        selected_grids = [candidate["grid"] for candidate in selected if _is_grid(candidate.get("grid"))]
        while len(selected_grids) < 2:
            selected_grids.append([])

        items += 1
        attempt1, attempt2 = selected_grids[:2]
        match1 = _grid_equal(attempt1, correct)
        match2 = match1 or _grid_equal(attempt2, correct)
        top1 += int(match1)
        top2 += int(match2)
        pixel1 += _pixel_accuracy(attempt1, correct)
        pixel2 += max(_pixel_accuracy(attempt1, correct), _pixel_accuracy(attempt2, correct))
        if match2:
            solved_top2.append(task_key)
        selected_by_key[task_key] = selected_grids[:2]

        ranked = sorted(candidates, key=lambda item: _candidate_key(item, order), reverse=True)
        rank = None
        for idx, candidate in enumerate(ranked, start=1):
            if _grid_equal(candidate.get("grid"), correct):
                rank = idx
                break
        correct_ranks[task_key] = rank
        if rank is not None:
            topmax += 1
            solved_topmax.append(task_key)

    return {
        "order": order,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "topmax_count": topmax,
        "top1": top1 / items if items else 0.0,
        "top2": top2 / items if items else 0.0,
        "topmax": topmax / items if items else 0.0,
        "pixel_top1": pixel1 / items if items else 0.0,
        "pixel_top2": pixel2 / items if items else 0.0,
        "top2_solved_keys": solved_top2,
        "topmax_solved_keys": solved_topmax,
        "correct_ranks": correct_ranks,
        "selected_by_key": selected_by_key,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Giotto score-first and occurrence-first rank orders.")
    parser.add_argument("diagnostics_dir", type=Path)
    parser.add_argument(
        "--solutions",
        type=Path,
        default=Path("data/arc-agi-1-5_eval_set_100_hard_solutions.json"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for path in sorted(args.diagnostics_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("task_key") and isinstance(payload.get("ranked_candidates"), list):
            rows.append(payload)
    if not rows:
        raise SystemExit(f"No diagnostics JSON files found in {args.diagnostics_dir}")

    solutions = json.loads(args.solutions.read_text())
    score_first = _evaluate_order(rows, solutions, "score_first")
    occurrence_first = _evaluate_order(rows, solutions, "occurrence_first")

    differing_top2 = []
    for task_key in sorted(set(score_first["selected_by_key"]) | set(occurrence_first["selected_by_key"])):
        if score_first["selected_by_key"].get(task_key) != occurrence_first["selected_by_key"].get(task_key):
            differing_top2.append(task_key)

    output = {
        "diagnostics_dir": str(args.diagnostics_dir),
        "diagnostic_files": len(rows),
        "score_first": {k: v for k, v in score_first.items() if k != "selected_by_key"},
        "occurrence_first": {k: v for k, v in occurrence_first.items() if k != "selected_by_key"},
        "differing_top2_keys": differing_top2,
    }
    text = json.dumps(output, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
