#!/usr/bin/env python3
"""Select whether the parent-clean historical NVARC pool enters pretraining."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


EXACT_KEYS = ("pass_at_2", "pass_at_10", "pass_at_1")
EXPECTED_TASKS = 27
V2_EXAMPLES = 3_989_387
ORIGINAL_CLEAN_EXAMPLES = 9_589
NVARC_TOTAL_WEIGHT = 0.72
CELL_GAIN_PER_SEED = 0.01
CELL_GAIN_MEAN = 0.015
MAX_LOSS_REGRESSION = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-v2", type=Path, required=True)
    parser.add_argument("--local-original", type=Path, required=True)
    parser.add_argument("--gh200-v2", type=Path, required=True)
    parser.add_argument("--gh200-original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path, arm: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"incomplete comparison artifact: {path}")
    if int(payload.get("evaluation_task_count", -1)) != EXPECTED_TASKS:
        raise ValueError(f"comparison is not the clean {EXPECTED_TASKS}-task endpoint: {path}")
    rows = payload.get("rows")
    if isinstance(rows, list):
        matches = [row for row in rows if row.get("arm") == arm]
        if len(matches) != 1:
            raise ValueError(f"expected one {arm} row in {path}")
        row = matches[0]
    else:
        row = payload
    required = {*EXACT_KEYS, "cell_accuracy", "lm_loss"}
    missing = required - row.keys()
    if missing:
        raise ValueError(f"missing metrics {sorted(missing)} in {path}")
    return {
        "path": str(path.resolve()),
        "training_seed": int(payload["training_seed"]),
        "evaluation_dataset": str(payload["evaluation_dataset"]),
        **{key: float(row[key]) for key in required},
    }


def _pair(v2: dict[str, Any], original: dict[str, Any], seed: int) -> dict[str, Any]:
    if v2["training_seed"] != original["training_seed"] or v2["training_seed"] != seed:
        raise ValueError(f"training-seed mismatch for paired seed {seed}")
    if Path(v2["evaluation_dataset"]).name != Path(original["evaluation_dataset"]).name:
        raise ValueError(f"evaluation dataset mismatch for paired seed {seed}")
    v2_exact = tuple(v2[key] for key in EXACT_KEYS)
    original_exact = tuple(original[key] for key in EXACT_KEYS)
    return {
        "training_seed": seed,
        "v2": v2,
        "original_parent_clean": original,
        "exact_rank_v2": list(v2_exact),
        "exact_rank_original": list(original_exact),
        "exact_not_worse": original_exact >= v2_exact,
        "exact_improved": original_exact > v2_exact,
        "cell_accuracy_gain": original["cell_accuracy"] - v2["cell_accuracy"],
        "lm_loss_gain": v2["lm_loss"] - original["lm_loss"],
    }


def select(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    mean_cell_gain = sum(row["cell_accuracy_gain"] for row in pairs) / len(pairs)
    exact_improved_both = all(row["exact_improved"] for row in pairs)
    dense_gate = (
        all(row["exact_not_worse"] for row in pairs)
        and all(row["cell_accuracy_gain"] >= CELL_GAIN_PER_SEED for row in pairs)
        and mean_cell_gain >= CELL_GAIN_MEAN
        and all(row["lm_loss_gain"] >= -MAX_LOSS_REGRESSION for row in pairs)
    )
    promote = exact_improved_both or dense_gate
    raw_original_weight = NVARC_TOTAL_WEIGHT * ORIGINAL_CLEAN_EXAMPLES / (V2_EXAMPLES + ORIGINAL_CLEAN_EXAMPLES)
    original_weight = round(raw_original_weight, 6) if promote else 0.0
    v2_weight = round(NVARC_TOTAL_WEIGHT - original_weight, 6)
    paths = ["nvarc_v2"]
    weights = [v2_weight]
    if promote:
        paths.append("nvarc_original_parent_clean")
        weights.append(original_weight)
    paths.extend(["arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"])
    weights.extend([0.135, 0.045, 0.10])
    if abs(sum(weights) - 1.0) > 1e-9:
        raise AssertionError(f"data weights do not sum to one: {weights}")
    return {
        "format_version": 1,
        "status": "complete",
        "lineage_policy": "parent-clean-encoder-clean-v1",
        "decision": "include_parent_clean_original" if promote else "retain_nvarc_v2_only",
        "original_nvarc_promoted": promote,
        "selection_gate": {
            "paired_training_seeds": [1, 2],
            "evaluation_tasks": EXPECTED_TASKS,
            "exact_rank_order": list(EXACT_KEYS),
            "exact_improved_on_both_seeds": exact_improved_both,
            "dense_gate_passed": dense_gate,
            "minimum_cell_gain_per_seed": CELL_GAIN_PER_SEED,
            "minimum_mean_cell_gain": CELL_GAIN_MEAN,
            "maximum_loss_regression_per_seed": MAX_LOSS_REGRESSION,
            "observed_mean_cell_gain": mean_cell_gain,
        },
        "inventory": {
            "nvarc_v2_examples": V2_EXAMPLES,
            "original_parent_clean_examples": ORIGINAL_CLEAN_EXAMPLES,
            "original_parent_clean_support_pairs": 43_150,
            "weight_basis": "equal exposure per serialized example within the 0.72 NVARC allocation",
            "unrounded_original_weight_if_promoted": raw_original_weight,
        },
        "pairs": pairs,
        "data_paths": paths,
        "data_sampling_weights": weights,
        "data_sampling_weight_unit": "example",
    }


def main() -> None:
    args = parse_args()
    pairs = [
        _pair(_load(args.local_v2, "nvarc_v2"), _load(args.local_original, "nvarc_original"), 1),
        _pair(_load(args.gh200_v2, "nvarc_v2"), _load(args.gh200_original, "nvarc_original"), 2),
    ]
    payload = select(pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
