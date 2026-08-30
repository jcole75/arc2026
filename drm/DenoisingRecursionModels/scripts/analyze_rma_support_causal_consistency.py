#!/usr/bin/env python3
"""Test whether support-memory interventions help consistently across tasks."""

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

from scripts.analyze_rma_support_causal_calibration import (  # noqa: E402
    QUERY_FIELDS,
    selection_audit,
)


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["result"], row["arm"], row["report"]


def _payload(row: dict[str, Any]) -> dict[str, torch.Tensor]:
    path = Path(row["metrics"]).parent / "predictions" / "all_preds.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def gap_statistics(
    correct: dict[str, torch.Tensor], intervention: dict[str, torch.Tensor]
) -> dict[str, Any]:
    correct_ids = correct["puzzle_identifiers"].to(torch.int64)
    intervention_ids = intervention["puzzle_identifiers"].to(torch.int64)
    if not torch.equal(correct_ids, intervention_ids):
        raise ValueError("paired conditions have different puzzle identifier order")
    valid = correct_ids != 0
    identifiers = correct_ids[valid].numpy()
    gaps = (
        intervention["per_example_lm_loss"][valid]
        - correct["per_example_lm_loss"][valid]
    ).to(torch.float64).numpy()
    task_gaps = np.asarray(
        [np.mean(gaps[identifiers == task]) for task in np.unique(identifiers)]
    )
    return {
        "examples": int(len(gaps)),
        "identifier_variants": int(len(task_gaps)),
        "example_mean_gap": float(np.mean(gaps)),
        "example_median_gap": float(np.median(gaps)),
        "example_positive_fraction": float(np.mean(gaps > 0)),
        "task_mean_gap": float(np.mean(task_gaps)),
        "task_median_gap": float(np.median(task_gaps)),
        "task_q25_gap": float(np.quantile(task_gaps, 0.25)),
        "task_positive_fraction": float(np.mean(task_gaps > 0)),
        "task_gaps": task_gaps.tolist(),
    }


def combine_rows(
    correct_rows: list[dict[str, Any]],
    shuffled_rows: list[dict[str, Any]],
    no_read_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    shuffled = {_identity(row): row for row in shuffled_rows}
    no_read = {_identity(row): row for row in no_read_rows}
    output = []
    for row in correct_rows:
        identity = _identity(row)
        if identity not in shuffled or identity not in no_read:
            raise KeyError(f"missing paired condition for {identity}")
        correct_payload = _payload(row)
        shuffled_stats = gap_statistics(correct_payload, _payload(shuffled[identity]))
        no_read_stats = gap_statistics(correct_payload, _payload(no_read[identity]))
        output.append(
            {
                **row,
                "support_shuffled_consistency": shuffled_stats,
                "support_no_read_consistency": no_read_stats,
                # Frozen primary score: broad lower-tail benefit under both controls.
                "support_causal_consistency_score": min(
                    shuffled_stats["task_q25_gap"],
                    no_read_stats["task_q25_gap"],
                ),
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correct", type=Path, required=True)
    parser.add_argument("--shuffled", type=Path, required=True)
    parser.add_argument("--no-read", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.correct, args.shuffled, args.no_read)
    ]
    rows = combine_rows(*(index["rows"] for index in indices))
    score = "support_causal_consistency_score"
    output = {
        "format_version": 1,
        "experiment": "rma_support_causal_task_consistency",
        "primary_score": score,
        "primary_definition": "minimum shuffled/no-read 25th-percentile identifier-variant mean loss gap",
        "rows": rows,
        "selection_audit": selection_audit(rows, score),
        "query_fields": list(QUERY_FIELDS),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
