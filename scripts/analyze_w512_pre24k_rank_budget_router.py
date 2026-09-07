#!/usr/bin/env python3
"""Select a fixed-budget W512 uncertainty router on dev and audit confirmation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyze_w512_pre24k_label_free_router import (
    build_label_free_features,
    load,
    panel_metric,
    score_tasks,
    sha256,
    task_cost_seconds,
)


def uncertain_tasks(
    *,
    task_ids: list[str],
    features: dict[str, dict[str, float]],
    feature: str,
    count: int,
) -> set[str]:
    if "loss" in feature:
        ordered = sorted(task_ids, key=lambda task_id: (-features[task_id][feature], task_id))
    else:
        ordered = sorted(task_ids, key=lambda task_id: (features[task_id][feature], task_id))
    return set(ordered[:count])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    inputs = plan["inputs"]
    paths = {
        key: Path(inputs[key])
        for key in ("base_router_plan", "candidate_bank", "ranking_details", "split", "solutions")
    }
    for key, path in paths.items():
        if sha256(path) != inputs[f"{key}_sha256"]:
            raise ValueError(f"{key} SHA mismatch")
    pre24k_root = Path(inputs["pre24k_root"])
    if sha256(pre24k_root.parent / "SHA256SUMS") != inputs["pre24k_archive_sha256sums_sha256"]:
        raise ValueError("pre24K archive SHA256SUMS mismatch")

    bank = load(paths["candidate_bank"])
    details = load(paths["ranking_details"])
    split = load(paths["split"])
    solutions = load(paths["solutions"])
    if bank["selection_used_solution_labels"] is not False:
        raise ValueError("candidate bank is not label-free")
    if details["selection_used_solution_labels"] is not False:
        raise ValueError("ranking details are not label-free")
    if details["candidate_bank_sha256"] != sha256(paths["candidate_bank"]):
        raise ValueError("ranking details candidate-bank binding mismatch")

    primary_source = plan["sources"]["primary"]
    extra_source = plan["sources"]["complementary"]
    task_costs = {
        task_id: task_cost_seconds(pre24k_root, task_id)
        for task_id in bank["task_ids"]
    }
    features = build_label_free_features(
        bank=bank,
        details=details,
        primary_source=primary_source,
        task_costs=task_costs,
    )
    dev_ids = [str(task_id) for task_id in split["dev_task_ids"]]
    confirm_ids = [str(task_id) for task_id in split["confirm_task_ids"]]

    # Dev labels are the only labels available to budget and feature selection.
    dev_rows = score_tasks(
        task_ids=dev_ids,
        bank=bank,
        details=details,
        solutions=solutions,
        primary_source=primary_source,
        extra_source=extra_source,
    )
    dev_full = panel_metric(
        task_ids=dev_ids,
        task_rows=dev_rows,
        routed=set(dev_ids),
        features=features,
    )
    required_gain = (
        dev_full["additive_official_points"]
        * float(plan["router"]["minimum_dev_gain_fraction_of_full_pre24k"])
    )
    candidates: list[dict[str, Any]] = []
    for feature in plan["router"]["features"]:
        for count in range(1, len(dev_ids) + 1):
            routed = uncertain_tasks(
                task_ids=dev_ids,
                features=features,
                feature=feature,
                count=count,
            )
            candidates.append({
                "feature": feature,
                "count": count,
                "metric": panel_metric(
                    task_ids=dev_ids,
                    task_rows=dev_rows,
                    routed=routed,
                    features=features,
                ),
            })
    eligible = [
        row
        for row in candidates
        if row["metric"]["additive_official_points"] + 1e-12 >= required_gain
    ]
    if not eligible:
        raise ValueError("no rank-budget router satisfies the dev gain floor")
    selected = min(
        eligible,
        key=lambda row: (
            row["count"],
            row["metric"]["historical_pre24k_task_seconds"],
            -row["metric"]["official_points"],
            row["feature"],
        ),
    )
    route_fraction = selected["count"] / len(dev_ids)
    frozen_rule = {
        "feature": selected["feature"],
        "dev_routed_task_count": selected["count"],
        "routed_task_fraction": route_fraction,
        "ranking": "descending uncertainty",
        "tie_break": "task_id ascending",
    }

    # Confirmation labels are scored only after feature and budget are frozen.
    confirm_count = math.ceil(route_fraction * len(confirm_ids))
    confirm_routed = uncertain_tasks(
        task_ids=confirm_ids,
        features=features,
        feature=selected["feature"],
        count=confirm_count,
    )
    confirm_rows = score_tasks(
        task_ids=confirm_ids,
        bank=bank,
        details=details,
        solutions=solutions,
        primary_source=primary_source,
        extra_source=extra_source,
    )
    confirm_metric = panel_metric(
        task_ids=confirm_ids,
        task_rows=confirm_rows,
        routed=confirm_routed,
        features=features,
    )
    confirm_full = panel_metric(
        task_ids=confirm_ids,
        task_rows=confirm_rows,
        routed=set(confirm_ids),
        features=features,
    )
    gate = plan["promotion_gate"]
    promotion_pass = (
        confirm_metric["additive_official_points"] + 1e-12
        >= float(gate["confirm_additive_official_points_min"])
        and confirm_metric["historical_pre24k_task_seconds_fraction"]
        <= float(gate["confirm_pre24k_historical_task_seconds_fraction_max"])
        and confirm_metric["routed_task_count"] / len(confirm_ids)
        <= float(gate["confirm_routed_task_fraction_max"])
    )

    result = {
        "format_version": 1,
        "protocol": plan["protocol"],
        "status": "complete",
        "plan_sha256": sha256(args.plan),
        "selection_used_confirmation_labels": False,
        "inference_route_uses_query_labels": False,
        "frozen_rule": frozen_rule,
        "dev": {
            "required_additive_points": required_gain,
            "selected": selected["metric"],
            "full_pre24k": dev_full,
        },
        "confirm": {
            "selected": confirm_metric,
            "full_pre24k": confirm_full,
        },
        "promotion": {
            "passed_retrospective_gate": promotion_pass,
            "decision": "FRESH_DISJOINT_GATE_REQUIRED" if promotion_pass else "REJECT_ROUTER",
            "notebook_change_allowed": False,
        },
        "router_features": features,
        "dev_task_scores": dev_rows,
        "confirm_task_scores": confirm_rows,
        "top_dev_candidates": sorted(
            candidates,
            key=lambda row: (
                -row["metric"]["additive_official_points"],
                row["count"],
                row["metric"]["historical_pre24k_task_seconds"],
                row["feature"],
            ),
        )[:20],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "frozen_rule": frozen_rule,
        "dev": result["dev"],
        "confirm": result["confirm"],
        "promotion": result["promotion"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
