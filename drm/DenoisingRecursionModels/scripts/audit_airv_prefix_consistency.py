#!/usr/bin/env python3
"""Audit whether standalone AIRV data is a prefix of a maximum-budget run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


GROUP_PREFIX = {
    "arc15_hard100": "ARC/arc15_hard100",
    "arc2_full120": "ARC/arc2_full120",
}


def audit_dataset_identifier_prefixes(
    standalone_data: Path, maximum_data: Path
) -> dict[str, Any]:
    """Compare per-task augmentation identifiers without opening query labels."""
    def load(root: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
        identifiers = json.loads((root / "identifiers.json").read_text())
        puzzle_ids = np.load(root / "test/all__puzzle_identifiers.npy")
        group_indices = np.load(root / "test/all__group_indices.npy")
        return identifiers, puzzle_ids, group_indices

    small_ids, small_puzzles, small_groups = load(standalone_data)
    large_ids, large_puzzles, large_groups = load(maximum_data)
    if len(small_groups) != len(large_groups):
        raise ValueError("AIRV datasets have different task-group counts")
    matches = []
    canonical_matches = []
    for group in range(len(small_groups) - 1):
        small = [
            small_ids[index]
            for index in small_puzzles[small_groups[group] : small_groups[group + 1]]
        ]
        large = [
            large_ids[index]
            for index in large_puzzles[large_groups[group] : large_groups[group + 1]]
        ]
        if len(large) < len(small):
            raise ValueError(f"maximum AIRV group {group} is shorter than standalone")
        matches.append(small == large[: len(small)])
        canonical_matches.append(bool(small and large and small[0] == large[0]))
    return {
        "task_groups": len(matches),
        "nested_prefix_groups": sum(matches),
        "canonical_view_match_groups": sum(canonical_matches),
        "is_nested_prefix": all(matches),
        "first_non_nested_groups": [i for i, match in enumerate(matches) if not match][
            :20
        ],
    }


def audit_prefix_consistency(
    replay: dict[str, Any],
    standalone_metrics: dict[str, Any],
    *,
    budget: int,
    pass_cutoffs: tuple[int, ...] = (1, 2, 5, 10, 32),
    dataset_prefix_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if replay.get("full_replay_validated") is not True:
        raise ValueError("maximum-budget raw-view replay was not fully validated")
    if replay.get("additional_model_forwards") != 0:
        raise ValueError("prefix audit must not run additional model forwards")
    rows = [row for row in replay.get("rows", ()) if row.get("airv_budget") == budget]
    if len(rows) != 1:
        raise ValueError(f"expected exactly one AIRV-{budget} replay row")
    row = rows[0]
    if row.get("task_count") != 220 or row.get("query_count") != 272:
        raise ValueError("replay coverage is not the complete 220-task suite")
    metrics = standalone_metrics.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("standalone metrics payload is missing metrics")

    comparisons: dict[str, Any] = {}
    scopes = {"combined": (row["pass"], "ARC")}
    for group, prefix in GROUP_PREFIX.items():
        group_row = row.get("groups", {}).get(group)
        if group_row is None:
            raise ValueError(f"replay lacks group {group}")
        scopes[group] = (group_row["pass"], prefix)
    for scope, (replayed, prefix) in scopes.items():
        comparisons[scope] = {}
        for cutoff in pass_cutoffs:
            key = f"pass@{cutoff}"
            observed = float(replayed[key])
            expected = float(metrics[f"{prefix}/{key}"])
            equal = math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12)
            if dataset_prefix_audit is None and not equal:
                raise ValueError(
                    f"AIRV-{budget} prefix mismatch for {scope} {key}: "
                    f"replay={observed} standalone={expected}"
                )
            comparisons[scope][key] = {
                "replay": observed,
                "standalone": expected,
                "delta": observed - expected,
                "equal": equal,
            }
    nested = dataset_prefix_audit is None or dataset_prefix_audit.get(
        "is_nested_prefix"
    ) is True
    if nested and any(
        not item["equal"]
        for scope in comparisons.values()
        for item in scope.values()
    ):
        raise ValueError("nested AIRV datasets produced inconsistent prefix metrics")
    return {
        "schema_version": 1,
        "status": "pass" if nested else "pass_non_nested",
        "budget": budget,
        "protocol": "AIRV maximum-budget replay versus standalone evaluation with dataset-prefix audit",
        "interpretation": (
            "nested_budget_reproduction"
            if nested
            else "standalone and maximum AIRV are independent stochastic evaluations; "
            "use the replay row for a nested budget curve"
        ),
        "dataset_prefix_audit": dataset_prefix_audit,
        "additional_model_forwards": 0,
        "task_count": 220,
        "query_count": 272,
        "comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--standalone-metrics", type=Path, required=True)
    parser.add_argument("--standalone-data", type=Path, required=True)
    parser.add_argument("--maximum-data", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset_audit = audit_dataset_identifier_prefixes(
        args.standalone_data, args.maximum_data
    )
    result = audit_prefix_consistency(
        json.loads(args.replay.read_text()),
        json.loads(args.standalone_metrics.read_text()),
        budget=args.budget,
        dataset_prefix_audit=dataset_audit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
