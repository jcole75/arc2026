#!/usr/bin/env python3
"""Apply a two-fold family-level causal-memory promotion gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


CONDITIONS = ("shuffled", "no_read")


def audit_folds(folds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    arms = sorted(
        {
            name.rsplit("_correct", 1)[0]
            for summary in folds.values()
            for name in summary["evaluations"]
            if name.endswith("_correct") and not name.startswith("source_")
        }
    )
    rows = []
    for arm in arms:
        gaps: dict[str, float] = {}
        exact_noninferior = True
        for fold, summary in folds.items():
            evaluations = summary["evaluations"]
            correct = evaluations[f"{arm}_correct"]
            correct_exact = len(correct.get("correct_candidates", []))
            for condition in CONDITIONS:
                intervention = evaluations[f"{arm}_{condition}"]
                gaps[f"fold_{fold}_{condition}_minus_correct"] = (
                    intervention["lm_loss"] - correct["lm_loss"]
                )
                exact_noninferior &= correct_exact >= len(
                    intervention.get("correct_candidates", [])
                )
        robust_min_gap = min(gaps.values())
        rows.append(
            {
                "arm": arm,
                **gaps,
                "robust_min_gap": robust_min_gap,
                "all_fold_control_gaps_positive": robust_min_gap > 0,
                "exact_noninferior_all_conditions": exact_noninferior,
                "promote": robust_min_gap > 0 and exact_noninferior,
            }
        )
    promoted = [row["arm"] for row in rows if row["promote"]]
    return {
        "rows": rows,
        "promoted_arms": promoted,
        "heldout_evaluation_authorized": len(promoted) == 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-a", type=Path, required=True)
    parser.add_argument("--fold-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fold_paths = {"a": args.fold_a, "b": args.fold_b}
    folds = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in fold_paths.items()
    }
    audit = audit_folds(folds)
    output = {
        "format_version": 1,
        "experiment": "rma_arc1_two_fold_family_cv",
        "sources": {name: str(path.resolve()) for name, path in fold_paths.items()},
        "gate": "positive shuffled and no-read LM gaps plus exact non-inferiority in both folds",
        **audit,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
