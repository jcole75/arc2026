#!/usr/bin/env python3
"""Score query-blind ARC support reconstructions by edit signatures."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puzzle_dataset import _decode_arc_sequence
from scripts.analyze_rma_calibration_panel import seed_cohort


UTILITY_FIELDS = ("shuffled_minus_correct", "no_read_minus_correct")


def _safe_decode(tokens: torch.Tensor) -> np.ndarray | None:
    try:
        return _decode_arc_sequence(tokens.detach().cpu().numpy())
    except ValueError:
        return None


def _jaccard(first: set[int], second: set[int]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def _histogram_similarity(first: np.ndarray, second: np.ndarray) -> float:
    bins = max(10, int(first.max(initial=0)) + 1, int(second.max(initial=0)) + 1)
    first_hist = np.bincount(first.reshape(-1), minlength=bins).astype(np.float64)
    second_hist = np.bincount(second.reshape(-1), minlength=bins).astype(np.float64)
    first_hist /= first_hist.sum()
    second_hist /= second_hist.sum()
    return float(1.0 - 0.5 * np.abs(first_hist - second_hist).sum())


def _binary_f1(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.logical_and(first, second).sum())
    total = int(first.sum() + second.sum())
    return 2.0 * intersection / total if total else 1.0


def _transition_similarity(
    input_grid: np.ndarray, first: np.ndarray, second: np.ndarray
) -> float:
    output_bins = max(10, int(first.max(initial=0)) + 1, int(second.max(initial=0)) + 1)
    first_hist = np.bincount(
        (input_grid.astype(np.int64) * output_bins + first).reshape(-1),
        minlength=10 * output_bins,
    ).astype(np.float64)
    second_hist = np.bincount(
        (input_grid.astype(np.int64) * output_bins + second).reshape(-1),
        minlength=10 * output_bins,
    ).astype(np.float64)
    first_hist /= first_hist.sum()
    second_hist /= second_hist.sum()
    return float(1.0 - 0.5 * np.abs(first_hist - second_hist).sum())


def _supervised_output(
    label_tokens: torch.Tensor, prediction_tokens: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Crop the supervised output cells and score its learned EOS boundary.

    ARC train labels intentionally use IGNORE outside the output and its EOS
    edge, so raw predictions off that mask are unconstrained and undecodable.
    Token 10 below is an explicit invalid/non-color category for predictions.
    """
    labels = label_tokens.detach().cpu().numpy().reshape(30, 30)
    predictions = prediction_tokens.detach().cpu().numpy().reshape(30, 30)
    color_mask = (labels >= 2) & (labels <= 11)
    if not color_mask.any():
        raise ValueError("supervised ARC label contains no color cells")
    rows, columns = np.where(color_mask)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(columns.min()), int(columns.max()) + 1
    label_crop = labels[r0:r1, c0:c1]
    if not np.all((label_crop >= 2) & (label_crop <= 11)):
        raise ValueError("supervised ARC output is not rectangular")
    prediction_crop = predictions[r0:r1, c0:c1]
    predicted_grid = np.where(
        (prediction_crop >= 2) & (prediction_crop <= 11),
        prediction_crop - 2,
        10,
    ).astype(np.int64)
    boundary = labels == 1
    boundary_recall = float(np.mean(predictions[boundary] == 1))
    interior_non_eos = float(np.mean(prediction_crop != 1))
    boundary_signature = 0.5 * (boundary_recall + interior_non_eos)
    predicted_color_rate = float(np.mean(predicted_grid != 10))
    return label_crop.astype(np.int64) - 2, predicted_grid, boundary_signature, predicted_color_rate


def score_payload(payload: dict[str, torch.Tensor]) -> dict[str, float | int]:
    required = {"inputs", "labels", "preds"}
    if not required <= payload.keys():
        raise KeyError(f"prediction payload lacks {sorted(required - payload.keys())}")
    counts: dict[str, list[float]] = {
        "boundary_signature": [],
        "palette_signature": [],
        "color_histogram_similarity": [],
        "predicted_color_rate": [],
        "aligned_change_mask_f1": [],
        "aligned_transition_similarity": [],
    }
    aligned_examples = 0
    padded_examples = 0
    for input_tokens, label_tokens, prediction_tokens in zip(
        payload["inputs"], payload["labels"], payload["preds"], strict=True
    ):
        if bool((label_tokens == -100).all()):
            padded_examples += 1
            continue
        input_grid = _safe_decode(input_tokens)
        if input_grid is None:
            raise ValueError("input is not a rectangular ARC grid")
        label_grid, prediction_grid, boundary_score, color_rate = _supervised_output(
            label_tokens, prediction_tokens
        )
        counts["boundary_signature"].append(boundary_score)
        counts["predicted_color_rate"].append(color_rate)
        input_palette = set(map(int, np.unique(input_grid)))
        label_edit_palette = set(map(int, np.unique(label_grid))) ^ input_palette
        prediction_edit_palette = (
            set(map(int, np.unique(prediction_grid))) ^ input_palette
        )
        counts["palette_signature"].append(
            _jaccard(label_edit_palette, prediction_edit_palette)
        )
        counts["color_histogram_similarity"].append(
            _histogram_similarity(label_grid, prediction_grid)
        )
        if input_grid.shape == label_grid.shape == prediction_grid.shape:
            aligned_examples += 1
            true_change = input_grid != label_grid
            predicted_change = input_grid != prediction_grid
            counts["aligned_change_mask_f1"].append(
                _binary_f1(true_change, predicted_change)
            )
            counts["aligned_transition_similarity"].append(
                _transition_similarity(input_grid, label_grid, prediction_grid)
            )

    examples = len(payload["labels"]) - padded_examples
    metrics: dict[str, float | int] = {
        "examples": examples,
        "padded_examples": padded_examples,
        "aligned_examples": aligned_examples,
        "aligned_example_rate": aligned_examples / examples,
    }
    for name, values in counts.items():
        metrics[name] = float(np.mean(values)) if values else float("nan")
    # Frozen primary score: equally weight the three signatures defined for
    # every example. Aligned edit diagnostics are deliberately not folded in.
    metrics["edit_signature_score"] = float(
        np.mean(
            [
                metrics["boundary_signature"],
                metrics["palette_signature"],
                metrics["color_histogram_similarity"],
            ]
        )
    )
    return metrics


def selection_audit(
    rows: list[dict[str, Any]], score_field: str = "edit_signature_score"
) -> dict[str, Any]:
    pairs = {field: {"concordant": 0, "discordant": 0} for field in UTILITY_FIELDS}
    for index, first in enumerate(rows):
        for second in rows[index + 1 :]:
            score_delta = first[score_field] - second[score_field]
            if score_delta == 0:
                continue
            for field in UTILITY_FIELDS:
                utility_delta = first[field] - second[field]
                if utility_delta == 0:
                    continue
                key = "concordant" if score_delta * utility_delta > 0 else "discordant"
                pairs[field][key] += 1
    for counts in pairs.values():
        total = counts["concordant"] + counts["discordant"]
        counts["pairs"] = total
        counts["concordance"] = counts["concordant"] / total if total else None
    selected = max(rows, key=lambda row: row[score_field])
    selection = {
        "result": selected["result"],
        "arm": selected["arm"],
        "score_field": score_field,
        "score": selected[score_field],
    }
    for field in UTILITY_FIELDS:
        ordered = sorted(rows, key=lambda row: row[field], reverse=True)
        selection[field] = selected[field]
        selection[f"{field}_rank"] = ordered.index(selected) + 1
        selection[f"{field}_arms"] = len(rows)
    return {"cells": len(rows), "pairwise": pairs, "selected": selection}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for row in index["rows"]:
        predictions = (
            Path(row["metrics"]).parent / "predictions" / "all_preds.pt"
        )
        payload = torch.load(predictions, map_location="cpu", weights_only=True)
        rows.append({**row, **score_payload(payload), "predictions": str(predictions)})
    cohorts = sorted({seed_cohort(row) for row in rows})
    output = {
        "format_version": 1,
        "experiment": "rma_query_blind_edit_signature_screen",
        "source": str(args.index.resolve()),
        "primary_score": {
            "name": "edit_signature_score",
            "definition": "unweighted mean of EOS-boundary, edit-palette, and color-histogram signatures",
        },
        "rows": rows,
        "all": selection_audit(rows),
        "by_seed_cohort": {
            cohort: selection_audit(
                [row for row in rows if seed_cohort(row) == cohort]
            )
            for cohort in cohorts
        },
        "exploratory_component_audits": {
            score: {
                cohort: selection_audit(
                    [row for row in rows if seed_cohort(row) == cohort], score
                )
                for cohort in cohorts
            }
            for score in (
                "boundary_signature",
                "palette_signature",
                "color_histogram_similarity",
                "aligned_change_mask_f1",
                "aligned_transition_similarity",
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
