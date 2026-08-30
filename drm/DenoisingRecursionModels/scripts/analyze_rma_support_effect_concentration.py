#!/usr/bin/env python3
"""Locate ARC base-task families that dominate support-memory effects."""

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


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["result"], row["arm"], row["report"]


def _payload(row: dict[str, Any]) -> dict[str, torch.Tensor]:
    path = Path(row["metrics"]).parent / "predictions" / "all_preds.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def identifier_base_mapping(report_path: Path) -> dict[int, str]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data_paths = report["adaptation"]["config"]["data_paths"]
    data_path = Path(data_paths[0] if isinstance(data_paths, list) else data_paths)
    identifiers = json.loads((data_path / "identifiers.json").read_text(encoding="utf-8"))
    return {
        index: name.split("|||", 1)[0].split("::")[-1]
        for index, name in enumerate(identifiers)
        if index > 0
    }


def arc_task_features(report_path: Path) -> dict[str, dict[str, float]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data_paths = report["adaptation"]["config"]["data_paths"]
    data_path = Path(data_paths[0] if isinstance(data_paths, list) else data_paths)
    source = data_path / "source" / "selected_arc1_training_challenges.json"
    challenges = json.loads(source.read_text(encoding="utf-8"))
    output: dict[str, dict[str, float]] = {}
    for task, puzzle in challenges.items():
        pairs = puzzle["train"]
        input_areas = [len(pair["input"]) * len(pair["input"][0]) for pair in pairs]
        output_areas = [len(pair["output"]) * len(pair["output"][0]) for pair in pairs]
        shape_changes = [
            (len(pair["input"]), len(pair["input"][0]))
            != (len(pair["output"]), len(pair["output"][0]))
            for pair in pairs
        ]
        aligned_edit_fractions = []
        for pair, shape_changed in zip(pairs, shape_changes, strict=True):
            if not shape_changed:
                first = np.asarray(pair["input"])
                second = np.asarray(pair["output"])
                aligned_edit_fractions.append(float(np.mean(first != second)))
        output[task] = {
            "train_examples": float(len(pairs)),
            "mean_input_area": float(np.mean(input_areas)),
            "mean_output_area": float(np.mean(output_areas)),
            "mean_area_ratio": float(np.mean(np.asarray(output_areas) / input_areas)),
            "shape_change_fraction": float(np.mean(shape_changes)),
            "mean_aligned_edit_fraction": float(np.mean(aligned_edit_fractions))
            if aligned_edit_fractions
            else 1.0,
        }
    return output


def base_family_statistics(
    correct: dict[str, torch.Tensor],
    intervention: dict[str, torch.Tensor],
    base_mapping: dict[int, str],
) -> dict[str, Any]:
    identifiers = correct["puzzle_identifiers"].to(torch.int64)
    if not torch.equal(identifiers, intervention["puzzle_identifiers"].to(torch.int64)):
        raise ValueError("paired conditions have different puzzle identifier order")
    valid = identifiers != 0
    ids = identifiers[valid].numpy()
    gaps = (
        intervention["per_example_lm_loss"][valid]
        - correct["per_example_lm_loss"][valid]
    ).to(torch.float64).numpy()
    grouped: dict[str, list[float]] = {}
    for identifier, gap in zip(ids, gaps, strict=True):
        grouped.setdefault(base_mapping[int(identifier)], []).append(float(gap))
    means = {name: float(np.mean(values)) for name, values in grouped.items()}
    ordered = sorted(means.items(), key=lambda item: item[1], reverse=True)
    positive_mass = sum(max(gap, 0.0) for gap in means.values())

    def top_share(count: int) -> float:
        mass = sum(max(gap, 0.0) for _, gap in ordered[:count])
        return mass / positive_mass if positive_mass > 0 else 0.0

    values = np.asarray(list(means.values()))
    return {
        "base_families": len(means),
        "mean_gap": float(np.mean(values)),
        "median_gap": float(np.median(values)),
        "q25_gap": float(np.quantile(values, 0.25)),
        "positive_fraction": float(np.mean(values > 0)),
        "top1_positive_mass_share": top_share(1),
        "top3_positive_mass_share": top_share(3),
        "ordered_base_family_gaps": [
            {"task": name, "mean_gap": gap} for name, gap in ordered
        ],
    }


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def arm_similarity(first: dict[str, Any], second: dict[str, Any]) -> dict[str, float]:
    first_map = {x["task"]: x["mean_gap"] for x in first["ordered_base_family_gaps"]}
    second_map = {x["task"]: x["mean_gap"] for x in second["ordered_base_family_gaps"]}
    names = sorted(first_map.keys() & second_map.keys())
    x = np.asarray([first_map[name] for name in names])
    y = np.asarray([second_map[name] for name in names])
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(np.corrcoef(_rank(x), _rank(y))[0, 1]),
        "top3_overlap": len(
            {item["task"] for item in first["ordered_base_family_gaps"][:3]}
            & {item["task"] for item in second["ordered_base_family_gaps"][:3]}
        ) / 3.0,
    }


def feature_correlations(
    statistics: dict[str, Any], features: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    gaps = {x["task"]: x["mean_gap"] for x in statistics["ordered_base_family_gaps"]}
    names = sorted(gaps.keys() & features.keys())
    y = np.asarray([gaps[name] for name in names])
    output = {}
    for feature in next(iter(features.values())).keys():
        x = np.asarray([features[name][feature] for name in names])
        if np.std(x) == 0 or np.std(y) == 0:
            output[feature] = {"pearson": float("nan"), "spearman": float("nan")}
        else:
            output[feature] = {
                "pearson": float(np.corrcoef(x, y)[0, 1]),
                "spearman": float(np.corrcoef(_rank(x), _rank(y))[0, 1]),
            }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correct", type=Path, required=True)
    parser.add_argument("--shuffled", type=Path, required=True)
    parser.add_argument("--no-read", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in (
            ("correct", args.correct),
            ("shuffled", args.shuffled),
            ("no_read", args.no_read),
        )
    }
    paired = {
        condition: {_identity(row): row for row in index["rows"]}
        for condition, index in indices.items()
        if condition != "correct"
    }
    rows = []
    features: dict[str, dict[str, float]] = {}
    for row in indices["correct"]["rows"]:
        identity = _identity(row)
        mapping = identifier_base_mapping(Path(row["report"]))
        if not features:
            features = arc_task_features(Path(row["report"]))
        correct_payload = _payload(row)
        condition_statistics = {
            "shuffled": base_family_statistics(
                correct_payload, _payload(paired["shuffled"][identity]), mapping
            ),
            "no_read": base_family_statistics(
                correct_payload, _payload(paired["no_read"][identity]), mapping
            ),
        }
        rows.append(
            {
                "result": row["result"],
                "arm": row["arm"],
                **condition_statistics,
                "feature_correlations": {
                    condition: feature_correlations(statistics, features)
                    for condition, statistics in condition_statistics.items()
                },
            }
        )
    similarities: dict[str, Any] = {}
    for index, first in enumerate(rows):
        for second in rows[index + 1 :]:
            key = f"{first['result']}__vs__{second['result']}"
            similarities[key] = {
                condition: arm_similarity(first[condition], second[condition])
                for condition in ("shuffled", "no_read")
            }
    output = {
        "format_version": 1,
        "experiment": "rma_support_effect_base_family_concentration",
        "rows": rows,
        "task_features": features,
        "pairwise_arm_similarity": similarities,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
