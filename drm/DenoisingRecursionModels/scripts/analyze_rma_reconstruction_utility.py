#!/usr/bin/env python3
"""Relate query-blind ARC support reconstruction to causal memory utility."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np


LOG_LOSS = re.compile(r"\bstep=(\d+)/(\d+)\b.*\blm_loss=([0-9.eE+-]+)")
SCORE_FIELDS = (
    "train_final_lm_loss",
    "train_tail4_lm_loss",
    "train_final_exact_accuracy",
)
UTILITY_FIELDS = ("shuffled_minus_correct", "no_read_minus_correct")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 3 or np.std(first) == 0 or np.std(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def parse_logged_losses(text: str) -> list[float]:
    return [float(match.group(3)) for match in LOG_LOSS.finditer(text)]


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"cells": len(rows), "correlations": {}}
    for score in SCORE_FIELDS:
        score_values = np.asarray([row[score] for row in rows], dtype=np.float64)
        output["correlations"][score] = {}
        for utility in UTILITY_FIELDS:
            utility_values = np.asarray(
                [row[utility] for row in rows], dtype=np.float64
            )
            pearson = _correlation(score_values, utility_values)
            spearman = _correlation(
                _average_ranks(score_values), _average_ranks(utility_values)
            )
            leave_one_out_pearson = []
            leave_one_out_spearman = []
            for index in range(len(rows)):
                reduced_score = np.delete(score_values, index)
                reduced_utility = np.delete(utility_values, index)
                reduced_pearson = _correlation(reduced_score, reduced_utility)
                reduced_spearman = _correlation(
                    _average_ranks(reduced_score),
                    _average_ranks(reduced_utility),
                )
                if reduced_pearson is not None:
                    leave_one_out_pearson.append(reduced_pearson)
                if reduced_spearman is not None:
                    leave_one_out_spearman.append(reduced_spearman)
            output["correlations"][score][utility] = {
                "pearson": pearson,
                "spearman": spearman,
                "leave_one_out_pearson_range": (
                    [min(leave_one_out_pearson), max(leave_one_out_pearson)]
                    if leave_one_out_pearson
                    else None
                ),
                "leave_one_out_spearman_range": (
                    [min(leave_one_out_spearman), max(leave_one_out_spearman)]
                    if leave_one_out_spearman
                    else None
                ),
            }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for summary_path in args.results_root.glob("rma_arc1_router*/summary.json"):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        evaluations = payload.get("evaluations", {})
        for arm, training in payload.get("training", {}).items():
            evaluation_names = {
                condition: f"{arm}_{condition}"
                for condition in ("correct", "shuffled", "no_read")
            }
            if not all(name in evaluations for name in evaluation_names.values()):
                continue
            checkpoint = Path(training["checkpoint"])
            report_path = checkpoint.parent / "finetune_report.json"
            log_path = summary_path.parent / arm / "train.log"
            if not report_path.exists() or not log_path.exists():
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            final_metrics = report["adaptation"]["last_train_metrics"]
            logged_losses = parse_logged_losses(log_path.read_text(encoding="utf-8"))
            if not logged_losses:
                continue
            correct_loss = evaluations[evaluation_names["correct"]]["lm_loss"]
            rows.append(
                {
                    "split": 2 if "split2" in summary_path.parent.name else 1,
                    "result": summary_path.parent.name,
                    "arm": arm,
                    "optimizer_steps": training["optimizer_steps"],
                    "train_final_lm_loss": final_metrics["train/lm_loss"],
                    "train_tail4_lm_loss": float(np.mean(logged_losses[-4:])),
                    "train_final_exact_accuracy": final_metrics[
                        "train/exact_accuracy"
                    ],
                    "shuffled_minus_correct": (
                        evaluations[evaluation_names["shuffled"]]["lm_loss"]
                        - correct_loss
                    ),
                    "no_read_minus_correct": (
                        evaluations[evaluation_names["no_read"]]["lm_loss"]
                        - correct_loss
                    ),
                    "report": str(report_path.resolve()),
                }
            )

    output = {
        "format_version": 1,
        "experiment": "rma_query_blind_reconstruction_utility_audit",
        "caveat": (
            "descriptive only: arms are selected and correlated, final minibatch "
            "loss is noisy, and repeated checkpoints are not independent"
        ),
        "rows": rows,
        "overall": summarize_rows(rows),
        "by_split": {
            str(split): summarize_rows(
                [row for row in rows if row["split"] == split]
            )
            for split in (1, 2)
        },
        "by_split_400_steps": {
            str(split): summarize_rows(
                [
                    row
                    for row in rows
                    if row["split"] == split and row["optimizer_steps"] == 400
                ]
            )
            for split in (1, 2)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(json.dumps(output["by_split"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
