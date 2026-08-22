#!/usr/bin/env python3
"""Audit and summarize the matched 2x2 Holder-power by training-seed study."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any


MATCHED_TRAINING_FIELDS = (
    "source_config", "load_checkpoint", "data_path", "steps", "policy_epochs",
    "prompt_batch_size", "group_size", "augmentation_views",
    "augmentation_view_mode", "optimizer", "learning_rate", "sft_coef",
    "position_coef", "entropy_coef", "token_temperature",
    "position_temperature", "gradient_boundaries", "gspo_clip_low",
    "gspo_clip_high", "seed", "exact_reward_mode", "holder_p_schedule",
    "holder_p_switch_fraction", "generalization_advantage_coef",
    "generalization_minimum_weight", "generalization_consistency_weight",
    "local_advantage_coef", "max_grad_norm",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_metrics(path: Path, expected_checkpoint: Path, views: int) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    assert int(payload["step"]) == 50
    assert Path(payload["checkpoint"]).resolve() == expected_checkpoint.resolve()
    metrics = payload["metrics"]
    queries = json.loads(
        (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
    )["queries"]
    assert len(queries) == 272
    assert len({row["task_name"] for row in queries}) == 220
    assert Counter(row["task_group"] for row in queries) == {
        "arc15_hard100": 100,
        "arc2_full120": 172,
    }
    row: dict[str, Any] = {"checkpoint": str(expected_checkpoint), "airv": views}
    for group, prefix in (
        ("ARC", "combined"),
        ("ARC/arc15_hard100", "arc15"),
        ("ARC/arc2_full120", "arc2"),
    ):
        for cutoff in (1, 2, 5, 10, views):
            value = float(metrics[f"{group}/pass@{cutoff}"])
            assert math.isfinite(value)
            row[f"{prefix}_pass@{cutoff}"] = value
    row["cell_accuracy"] = float(metrics["all"]["accuracy"])
    row["shape_accuracy"] = float(metrics["all"]["shape_accuracy"])
    assert math.isfinite(row["cell_accuracy"]) and math.isfinite(row["shape_accuracy"])
    return row


def analyze(
    original: Path,
    static_replication: Path,
    geometric_replication: Path,
) -> dict[str, Any]:
    static_metadata = json.loads((static_replication / "arm/rl_run.json").read_text())
    geometric_metadata = json.loads((geometric_replication / "arm/rl_run.json").read_text())
    for field in MATCHED_TRAINING_FIELDS:
        assert static_metadata[field] == geometric_metadata[field], (
            field,
            static_metadata[field],
            geometric_metadata[field],
        )
    assert int(static_metadata["seed"]) == int(geometric_metadata["seed"]) == 820181
    assert static_metadata["holder_p_start"] == static_metadata["holder_p_end"] == 2.0
    assert geometric_metadata["holder_p_start"] == geometric_metadata["holder_p_end"] == 0.0

    rows: dict[str, dict[str, Any]] = {}
    for views in (32, 128):
        rows[f"seed820081_geometric_airv{views}"] = _load_metrics(
            original / f"evals/geometric_p0/airv{views}/step_50/metrics.json",
            original / "arms/geometric_p0/step_50",
            views,
        )
        rows[f"seed820081_static_airv{views}"] = _load_metrics(
            original / f"evals/static_p2/airv{views}/step_50/metrics.json",
            original / "arms/static_p2/step_50",
            views,
        )
        rows[f"seed820181_geometric_airv{views}"] = _load_metrics(
            geometric_replication / f"eval_airv{views}/step_50/metrics.json",
            geometric_replication / "arm/step_50",
            views,
        )
        rows[f"seed820181_static_airv{views}"] = _load_metrics(
            static_replication / f"eval_airv{views}/step_50/metrics.json",
            static_replication / "arm/step_50",
            views,
        )

    effects: dict[str, Any] = {}
    for views in (32, 128):
        first_g = rows[f"seed820081_geometric_airv{views}"]
        first_s = rows[f"seed820081_static_airv{views}"]
        second_g = rows[f"seed820181_geometric_airv{views}"]
        second_s = rows[f"seed820181_static_airv{views}"]
        keys = [
            key for key in first_g
            if "pass@" in key or key in {"cell_accuracy", "shape_accuracy"}
        ]
        first_effect = {key: first_s[key] - first_g[key] for key in keys}
        second_effect = {key: second_s[key] - second_g[key] for key in keys}
        effects[str(views)] = {
            "seed820081_static_minus_geometric": first_effect,
            "seed820181_static_minus_geometric": second_effect,
            "difference_in_differences": {
                key: second_effect[key] - first_effect[key] for key in keys
            },
        }

    reports: dict[str, Any] = {}
    for views in (32, 128):
        path = geometric_replication / f"analysis/geometric_vs_static_seed820181_airv{views}.json"
        report = json.loads(path.read_text())
        samples = report["paired_task_inference"]["by_pass_k"]["2"]["all"]["bootstrap_samples"]
        assert int(samples) == 100000
        reports[str(views)] = {"path": str(path), "sha256": _sha256(path)}

    prefix_audit_path = geometric_replication / "analysis/airv_prefix_consistency/audit.json"
    prefix_audit = json.loads(prefix_audit_path.read_text())
    assert prefix_audit["status"] == "pass_non_nested"
    assert prefix_audit["additional_model_forwards"] == 0
    assert prefix_audit["task_count"] == 220 and prefix_audit["query_count"] == 272

    training_health_path = (
        geometric_replication
        / "analysis/geometric_vs_static_seed820181_training_health.json"
    )
    training_health = json.loads(training_health_path.read_text())
    assert training_health["status"] == "pass"
    assert training_health["seed"] == 820181
    assert training_health["rollout_steps"] == 50
    assert training_health["optimizer_updates"] == 200
    assert "geometric-p0 versus static-p2" in training_health["protocol"]

    return {
        "schema_version": 1,
        "status": "complete",
        "protocol": "2x2 Holder p=0 versus p=2 by training seed; report-only matched causal replication",
        "selection_is_label_informed": False,
        "query_labels_used_for_training": False,
        "training_seeds": [820081, 820181],
        "evaluation_seed": 20260808,
        "matched_training_fields": list(MATCHED_TRAINING_FIELDS),
        "rows": rows,
        "effects": effects,
        "paired_seed820181_reports": reports,
        "airv_prefix_consistency": {
            "path": str(prefix_audit_path),
            "sha256": _sha256(prefix_audit_path),
            "standalone_airv32_is_nested": prefix_audit["dataset_prefix_audit"]["is_nested_prefix"],
            "nested_prefix_groups": prefix_audit["dataset_prefix_audit"]["nested_prefix_groups"],
            "additional_model_forwards": 0,
        },
        "matched_seed_training_health": {
            "path": str(training_health_path),
            "sha256": _sha256(training_health_path),
            "selection_uses_eval_labels": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--static-replication-run", type=Path, required=True)
    parser.add_argument("--geometric-replication-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(
        args.original_run,
        args.static_replication_run,
        args.geometric_replication_run,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
