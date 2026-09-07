#!/usr/bin/env python3
"""Select a primary-only W512 confidence router on dev and audit confirmation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate["origins"]}


def records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    raise ValueError("unrecognized records payload")


def task_cost_seconds(root: Path, task_id: str) -> float:
    rows = records(load(root / task_id / "records.json"))
    seconds = [float(row.get("seconds") or 0.0) for row in rows]
    return max(seconds, default=0.0)


@dataclass(frozen=True)
class Rule:
    feature: str
    direction: str
    threshold: float

    @property
    def identity(self) -> str:
        return f"{self.feature}:{self.direction}:{self.threshold:.12g}"

    def routes(self, features: dict[str, float]) -> bool:
        if features["primary_missing_query_count"] > 0:
            return True
        value = features[self.feature]
        if self.direction == "le":
            return value <= self.threshold
        if self.direction == "ge":
            return value >= self.threshold
        raise ValueError(self.direction)


def aggregate(values: list[float], suffix: str) -> dict[str, float]:
    if not values:
        sentinel = -1.0 if "accuracy" in suffix else 1e9
        return {
            f"{suffix}_mean": sentinel,
            f"{suffix}_min": sentinel,
            f"{suffix}_max": sentinel,
        }
    return {
        f"{suffix}_mean": statistics.fmean(values),
        f"{suffix}_min": min(values),
        f"{suffix}_max": max(values),
    }


def build_label_free_features(
    *,
    bank: dict[str, Any],
    details: dict[str, Any],
    primary_source: str,
    task_costs: dict[str, float],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for task_id in bank["task_ids"]:
        input_accuracy: list[float] = []
        output_accuracy: list[float] = []
        losses: list[float] = []
        missing = 0
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            by_hash = {
                candidate["candidate_sha256"]: candidate
                for candidate in bank_query["candidates"]
            }
            primary_hash = next(
                (
                    candidate_hash
                    for candidate_hash, candidate in by_hash.items()
                    if primary_source in source_names(candidate)
                ),
                None,
            )
            if primary_hash is None:
                missing += 1
                continue
            detail_query = details["tasks"][task_id][query_index]
            ranked = {
                candidate["candidate_sha256"]: candidate
                for candidate in detail_query["ranking"]
            }
            if primary_hash not in ranked:
                raise ValueError(f"primary metric missing: {task_id}/{query_index}")
            metric = ranked[primary_hash]
            input_accuracy.append(float(metric["mean_input_masked_accuracy"]))
            output_accuracy.append(float(metric["mean_output_masked_accuracy"]))
            losses.append(float(metric["mean_reconstruction_loss"]))
        features: dict[str, float] = {
            "primary_missing_query_count": float(missing),
            "pre24k_historical_task_seconds": task_costs[task_id],
        }
        features.update(aggregate(input_accuracy, "primary_w512_input_accuracy"))
        features.update(aggregate(output_accuracy, "primary_w512_output_accuracy"))
        features.update(aggregate(losses, "primary_w512_reconstruction_loss"))
        result[task_id] = features
    return result


def score_tasks(
    *,
    task_ids: list[str],
    bank: dict[str, Any],
    details: dict[str, Any],
    solutions: dict[str, Any],
    primary_source: str,
    extra_source: str,
) -> dict[str, dict[str, int]]:
    task_rows: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        primary_hits = 0
        hybrid_hits = 0
        query_count = 0
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = bank_query["candidates"]
            by_hash = {
                candidate["candidate_sha256"]: candidate for candidate in candidates
            }
            primary = next(
                (
                    candidate
                    for candidate in candidates
                    if primary_source in source_names(candidate)
                ),
                None,
            )
            primary_grid = primary["grid"] if primary else bank_query["input"]
            ranking = details["tasks"][task_id][query_index]["ranking"]
            order = [candidate["candidate_sha256"] for candidate in ranking]
            if set(order) != set(by_hash):
                raise ValueError(f"candidate mismatch: {task_id}/{query_index}")
            allowed = {primary_source, extra_source}
            second = next(
                (
                    by_hash[candidate_hash]
                    for candidate_hash in order
                    if source_names(by_hash[candidate_hash]) & allowed
                    and by_hash[candidate_hash]["grid"] != primary_grid
                ),
                None,
            )
            second_grid = second["grid"] if second else primary_grid
            gold = solutions[task_id][query_index]
            primary_hits += int(primary_grid == gold)
            hybrid_hits += int(primary_grid == gold or second_grid == gold)
            query_count += 1
        task_rows[task_id] = {
            "primary_hits": primary_hits,
            "hybrid_hits": hybrid_hits,
            "query_count": query_count,
        }
    return task_rows


def panel_metric(
    *,
    task_ids: list[str],
    task_rows: dict[str, dict[str, int]],
    routed: set[str],
    features: dict[str, dict[str, float]],
) -> dict[str, Any]:
    points = 0.0
    primary_points = 0.0
    exact = 0
    primary_exact = 0
    hits = 0
    primary_hits = 0
    routed_seconds = 0.0
    total_seconds = sum(
        features[task_id]["pre24k_historical_task_seconds"] for task_id in task_ids
    )
    for task_id in task_ids:
        row = task_rows[task_id]
        count = row["query_count"]
        chosen_hits = row["hybrid_hits"] if task_id in routed else row["primary_hits"]
        points += chosen_hits / count
        primary_points += row["primary_hits"] / count
        exact += int(chosen_hits == count)
        primary_exact += int(row["primary_hits"] == count)
        hits += chosen_hits
        primary_hits += row["primary_hits"]
        if task_id in routed:
            routed_seconds += features[task_id]["pre24k_historical_task_seconds"]
    return {
        "official_points": points,
        "primary_official_points": primary_points,
        "additive_official_points": points - primary_points,
        "fully_solved_tasks": exact,
        "primary_fully_solved_tasks": primary_exact,
        "query_hits": hits,
        "primary_query_hits": primary_hits,
        "task_count": len(task_ids),
        "query_count": sum(task_rows[task_id]["query_count"] for task_id in task_ids),
        "routed_task_count": len(routed & set(task_ids)),
        "routed_task_ids": sorted(routed & set(task_ids)),
        "historical_pre24k_task_seconds": routed_seconds,
        "historical_pre24k_task_seconds_fraction": (
            routed_seconds / total_seconds if total_seconds else 0.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    inputs = plan["inputs"]
    paths = {
        key: Path(inputs[key])
        for key in ("candidate_bank", "ranking_details", "split", "solutions")
    }
    for key, path in paths.items():
        if sha256(path) != inputs[f"{key}_sha256"]:
            raise ValueError(f"{key} SHA mismatch")
    pre24k_root = Path(inputs["pre24k_root"])
    archive_sums = pre24k_root.parent / "SHA256SUMS"
    if sha256(archive_sums) != inputs["pre24k_archive_sha256sums_sha256"]:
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
    # Dev labels are the only labels available to rule selection.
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

    feature_names = [str(name) for name in plan["router"]["features"]]
    rules: list[Rule] = []
    for feature in feature_names:
        direction = "ge" if "loss" in feature else "le"
        thresholds = sorted({features[task_id][feature] for task_id in dev_ids})
        rules.extend(Rule(feature, direction, threshold) for threshold in thresholds)
    scored_rules = []
    for rule in rules:
        routed = {task_id for task_id in dev_ids if rule.routes(features[task_id])}
        metric = panel_metric(
            task_ids=dev_ids,
            task_rows=dev_rows,
            routed=routed,
            features=features,
        )
        scored_rules.append({"rule": rule, "metric": metric})
    eligible = [
        row
        for row in scored_rules
        if row["metric"]["additive_official_points"] + 1e-12 >= required_gain
    ]
    if not eligible:
        raise ValueError("no router satisfies the preregistered dev gain floor")
    selected = min(
        eligible,
        key=lambda row: (
            row["metric"]["historical_pre24k_task_seconds"],
            row["metric"]["routed_task_count"],
            -row["metric"]["official_points"],
            row["rule"].identity,
        ),
    )
    selected_rule: Rule = selected["rule"]
    frozen_rule = {
        "feature": selected_rule.feature,
        "direction": selected_rule.direction,
        "threshold": selected_rule.threshold,
        "identity": selected_rule.identity,
    }

    # Confirmation labels are scored only after the dev-selected rule is frozen.
    confirm_rows = score_tasks(
        task_ids=confirm_ids,
        bank=bank,
        details=details,
        solutions=solutions,
        primary_source=primary_source,
        extra_source=extra_source,
    )
    confirm_routed = {
        task_id for task_id in confirm_ids if selected_rule.routes(features[task_id])
    }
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
            "decision": (
                "FRESH_DISJOINT_GATE_REQUIRED" if promotion_pass else "REJECT_ROUTER"
            ),
            "notebook_change_allowed": False,
        },
        "router_features": features,
        "dev_task_scores": dev_rows,
        "confirm_task_scores": confirm_rows,
        "top_dev_rules": [
            {
                "rule": {
                    "feature": row["rule"].feature,
                    "direction": row["rule"].direction,
                    "threshold": row["rule"].threshold,
                    "identity": row["rule"].identity,
                },
                "metric": row["metric"],
            }
            for row in sorted(
                scored_rules,
                key=lambda row: (
                    -row["metric"]["additive_official_points"],
                    row["metric"]["historical_pre24k_task_seconds"],
                    row["rule"].identity,
                ),
            )[:20]
        ],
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
