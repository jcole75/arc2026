#!/usr/bin/env python3
"""Audit matched dOPSD verifier arms, including sparse decoded-exact credit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


def _checkpoint(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict") if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint lacks a nonempty model_state_dict: {path}")
    return payload, state


def audit_dopsd_verifier_arm(
    *,
    source_path: Path,
    checkpoint_path: Path,
    metadata_path: Path,
    metrics_path: Path,
    verifier: str,
    expected_checkpoint_step: int,
    expected_total_steps: int,
    frozen_key_fragment: str | None,
) -> dict[str, Any]:
    if verifier not in {"exact", "cell_validity", "none"}:
        raise ValueError(f"unsupported dOPSD verifier: {verifier}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("token_objective") != "dopsd":
        raise ValueError("metadata is not a dOPSD run")
    if metadata.get("exact_reward_mode") != "decoded":
        raise ValueError("dOPSD verifier comparison requires decoded-exact semantics")
    expected_semantics = {
        "exact": "exact_support_output",
        "cell_validity": "squared_cell_accuracy_times_spatial_validity",
        "none": "none_all_eligible_support_rows",
    }[verifier]
    if metadata.get("dopsd_verifier") != expected_semantics:
        raise ValueError("metadata dOPSD verifier does not match the requested arm")

    source_payload, source = _checkpoint(source_path)
    trained_payload, trained = _checkpoint(checkpoint_path)
    if set(source) != set(trained):
        raise ValueError("source and trained model-state keys differ")
    if int(trained_payload.get("step", -1)) != expected_checkpoint_step:
        raise ValueError("checkpoint optimizer step does not match")
    if int(trained_payload.get("total_steps", -1)) != expected_total_steps:
        raise ValueError("checkpoint total_steps does not match")

    frozen = sorted(
        key for key in source if frozen_key_fragment and frozen_key_fragment in key
    )
    if frozen_key_fragment and not frozen:
        raise ValueError("no frozen-fragment model tensors were found")
    drifted_frozen = [key for key in frozen if not torch.equal(source[key], trained[key])]
    if drifted_frozen:
        raise ValueError(f"frozen model tensors changed: {drifted_frozen[:3]}")
    changed = sorted(
        key
        for key, value in source.items()
        if key not in frozen
        and value.is_floating_point()
        and not torch.equal(value, trained[key])
    )

    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [row.get("step") for row in records] != list(range(1, expected_total_steps + 1)):
        raise ValueError("training metrics are incomplete, duplicated, or unordered")
    if int(records[-1].get("train/optimizer_updates", -1)) != expected_total_steps:
        raise ValueError("optimizer update count does not match the training budget")
    prefix = records[:expected_checkpoint_step]
    metric_keys = (
        "rl/dopsd_verified_row_fraction",
        "rl/dopsd_active_row_fraction",
        "rl/dopsd_eligible_cell_fraction",
    )
    activity: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        values = [float(row[key]) for row in prefix]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError(f"activity metric is invalid: {key}")
        activity[key] = {
            "mean": sum(values) / len(values),
            "max": max(values),
            "sum": sum(values),
        }
    grad_norms = [float(row["train/grad_norm"]) for row in prefix]
    if not all(math.isfinite(value) and value >= 0 for value in grad_norms):
        raise ValueError("gradient norms must be finite and nonnegative")

    active = activity["rl/dopsd_active_row_fraction"]["max"] > 0
    if active:
        if not changed or max(grad_norms) <= 0:
            raise ValueError("active dOPSD arm did not change the policy")
        status = "pass"
    else:
        if verifier != "exact":
            raise ValueError("dense dOPSD arm has no active rows")
        if changed or max(grad_norms) > 0:
            raise ValueError("inactive decoded-exact dOPSD arm unexpectedly changed the policy")
        status = "inactive_no_decoded_exact_rows"

    return {
        "schema_version": 1,
        "status": status,
        "verifier": verifier,
        "exact_reward_mode": "decoded",
        "source_checkpoint": str(source_path),
        "source_recorded_step": source_payload.get("step"),
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": expected_checkpoint_step,
        "expected_total_steps": expected_total_steps,
        "metric_records": len(records),
        "optimizer_updates": int(records[-1]["train/optimizer_updates"]),
        "activity": activity,
        "grad_norm_mean": sum(grad_norms) / len(grad_norms),
        "grad_norm_max": max(grad_norms),
        "changed_non_frozen_tensor_count": len(changed),
        "changed_non_frozen_tensor_examples": changed[:10],
        "frozen_key_fragment": frozen_key_fragment,
        "frozen_tensor_count": len(frozen),
        "frozen_tensors_unchanged": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--verifier", choices=("exact", "cell_validity", "none"), required=True)
    parser.add_argument("--expected-checkpoint-step", type=int, required=True)
    parser.add_argument("--expected-total-steps", type=int, required=True)
    parser.add_argument("--frozen-key-fragment")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_dopsd_verifier_arm(
        source_path=args.source,
        checkpoint_path=args.checkpoint,
        metadata_path=args.metadata,
        metrics_path=args.metrics,
        verifier=args.verifier,
        expected_checkpoint_step=args.expected_checkpoint_step,
        expected_total_steps=args.expected_total_steps,
        frozen_key_fragment=args.frozen_key_fragment,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
