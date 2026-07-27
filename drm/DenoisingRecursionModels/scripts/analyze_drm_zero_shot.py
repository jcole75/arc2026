#!/usr/bin/env python3
"""Summarize raw-token and submitted-grid behavior for a DRM evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    if not grid or not grid[0]:
        return 0, 0
    return len(grid), len(grid[0])


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _raw_token_metrics(predictions_path: Path) -> dict[str, float | int]:
    payload = torch.load(predictions_path, map_location="cpu", weights_only=True)
    preds = payload["preds"].to(torch.long)
    labels = payload["labels"].to(torch.long)
    identifiers = payload["puzzle_identifiers"].reshape(-1).to(torch.long)
    real_rows = identifiers != 0
    preds = preds[real_rows]
    labels = labels[real_rows]

    valid = labels != -100
    eos_target = labels == 1
    color_target = labels >= 2
    pad_target = ~valid
    eos_pred = preds == 1
    pad_pred = preds == 0
    color_pred = (preds >= 2) & (preds <= 11)

    black_baseline_correct = (labels == 2) & valid
    return {
        "raw_rows": int(preds.shape[0]),
        "raw_valid_token_accuracy": _safe_ratio(
            int(((preds == labels) & valid).sum()), int(valid.sum())
        ),
        "raw_color_token_accuracy": _safe_ratio(
            int(((preds == labels) & color_target).sum()), int(color_target.sum())
        ),
        "always_black_valid_token_accuracy": _safe_ratio(
            int(black_baseline_correct.sum()), int(valid.sum())
        ),
        "target_eos_recall": _safe_ratio(
            int((eos_pred & eos_target).sum()), int(eos_target.sum())
        ),
        "predicted_eos_precision": _safe_ratio(
            int((eos_pred & eos_target).sum()), int(eos_pred.sum())
        ),
        "predicted_eos_rate": _safe_ratio(int(eos_pred.sum()), int(preds.numel())),
        "predicted_pad_rate": _safe_ratio(int(pad_pred.sum()), int(preds.numel())),
        "predicted_color_rate": _safe_ratio(
            int(color_pred.sum()), int(preds.numel())
        ),
        "padding_predicted_as_pad_rate": _safe_ratio(
            int((pad_pred & pad_target).sum()), int(pad_target.sum())
        ),
        "padding_predicted_as_eos_rate": _safe_ratio(
            int((eos_pred & pad_target).sum()), int(pad_target.sum())
        ),
        "padding_predicted_as_color_rate": _safe_ratio(
            int((color_pred & pad_target).sum()), int(pad_target.sum())
        ),
    }


def _submission_metrics(
    submission_path: Path,
    diagnostics_path: Path,
    test_puzzles_path: Path,
) -> dict[str, float | int]:
    submission = json.loads(submission_path.read_text())
    test_puzzles = json.loads(test_puzzles_path.read_text())
    count = 0
    invalid = 0
    shape_correct = 0
    full_canvas = 0
    for task_name, attempts in submission.items():
        for query_index, attempt in enumerate(attempts):
            prediction = attempt["attempt_1"]
            target = test_puzzles[task_name]["test"][query_index]["output"]
            count += 1
            prediction_shape = _grid_shape(prediction)
            invalid += prediction_shape == (0, 0)
            shape_correct += prediction_shape == _grid_shape(target)
            full_canvas += prediction_shape == (30, 30)

    diagnostics = json.loads(diagnostics_path.read_text())["queries"]
    top_votes = [query["ranked_candidates"][0]["vote_count"] for query in diagnostics]
    return {
        "submission_queries": count,
        "top1_shape_accuracy": _safe_ratio(shape_correct, count),
        "top1_full_30x30_rate": _safe_ratio(full_canvas, count),
        "top1_invalid_grid_rate": _safe_ratio(invalid, count),
        "candidate_count_min": min(query["candidate_count"] for query in diagnostics),
        "candidate_count_max": max(query["candidate_count"] for query in diagnostics),
        "top_vote_count_min": min(top_votes),
        "top_vote_count_max": max(top_votes),
    }


def main() -> int:
    args = _arguments()
    result_dir = args.result_dir.resolve()
    arc_dir = result_dir / "evaluators" / "ARC"
    report: dict[str, Any] = {
        "result_dir": str(result_dir),
        "metrics": json.loads((result_dir / "metrics.json").read_text())["metrics"],
    }
    report.update(
        _raw_token_metrics(result_dir / "predictions" / "all_preds.pt")
    )
    report.update(
        _submission_metrics(
            arc_dir / "submission.json",
            arc_dir / "candidate_diagnostics.json",
            args.data_dir.resolve() / "test_puzzles.json",
        )
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
