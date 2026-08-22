#!/usr/bin/env python3
"""Fail-closed audit proving that a DRM post-training checkpoint learned."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


OBJECTIVE_ACTIVITY_METRICS = {
    "reinforce": (
        "rl/active_group_fraction",
    ),
    "topd": (
        "rl/topd_retained_actions",
        "rl/topd_trace_active_row_fraction",
    ),
    "dopsd": (
        "rl/dopsd_verified_row_fraction",
        "rl/dopsd_active_row_fraction",
        "rl/dopsd_eligible_cell_fraction",
    ),
    "holder": (
        "rl/holder_cell_log_ratio_std",
    ),
    "pmpo": (
        "rl/pmpo_p_mean",
        "rl/pmpo_achieved_ess_fraction",
    ),
    "psn": (
        "rl/psn_token_log_ratio_abs",
    ),
    "trafl": (
        "rl/trafl_active_fraction",
        "rl/trafl_residual_rms",
    ),
}

OBJECTIVE_TOKEN_OBJECTIVES = {
    "reinforce": "reinforce",
    "topd": "topd",
    "dopsd": "dopsd",
    "holder": "reinforce",
    "pmpo": "reinforce",
    "psn": "reinforce",
    "trafl": "trafl",
}


def _model_state(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"checkpoint lacks model_state_dict: {path}")
    state = payload["model_state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint has an empty model state: {path}")
    return payload, state


def audit_rl_training_activity(
    *,
    source_path: Path,
    checkpoint_path: Path,
    metadata_path: Path,
    metrics_path: Path,
    objective: str,
    expected_checkpoint_step: int,
    expected_total_steps: int,
    frozen_key_fragment: str | None,
    expected_optimizer_updates: int | None = None,
) -> dict[str, Any]:
    if objective not in OBJECTIVE_ACTIVITY_METRICS:
        raise ValueError(f"unsupported activity objective: {objective}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("token_objective") != OBJECTIVE_TOKEN_OBJECTIVES[objective]:
        raise ValueError("metadata token objective does not match the audit")
    if objective == "holder" and (
        metadata.get("holder_p_start") is None
        or metadata.get("holder_p_end") is None
        or int(metadata.get("policy_epochs", 0)) <= 1
    ):
        raise ValueError("Holder metadata does not describe repeated replay")
    if objective == "pmpo" and (
        metadata.get("pmpo_ess_clip_threshold") is None
        or int(metadata.get("policy_epochs", 0)) <= 1
    ):
        raise ValueError("PMPO metadata does not describe adaptive repeated replay")
    if objective == "psn" and (
        float(metadata.get("rollout_parameter_noise_relative_std", 0.0)) <= 0
        or float(metadata.get("psn_importance_cap", 0.0)) <= 1
        or int(metadata.get("policy_epochs", 0)) != 1
    ):
        raise ValueError("PSN metadata does not describe noisy corrected replay")

    source_payload, source = _model_state(source_path)
    trained_payload, trained = _model_state(checkpoint_path)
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
    drifted_frozen = [
        key for key in frozen if not torch.equal(source[key], trained[key])
    ]
    if drifted_frozen:
        raise ValueError(f"frozen model tensors changed: {drifted_frozen[:3]}")

    changed = sorted(
        key
        for key, value in source.items()
        if key not in frozen
        and value.is_floating_point()
        and not torch.equal(value, trained[key])
    )
    if not changed:
        raise ValueError("checkpoint has no changed non-frozen model tensor")

    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_steps = list(range(1, expected_total_steps + 1))
    if [row.get("step") for row in records] != expected_steps:
        raise ValueError("training metrics are incomplete, duplicated, or unordered")
    if expected_optimizer_updates is None:
        expected_optimizer_updates = expected_total_steps
    if (
        int(records[-1].get("train/optimizer_updates", -1))
        != expected_optimizer_updates
    ):
        raise ValueError("optimizer update count does not match the training budget")

    grad_norms = [float(row["train/grad_norm"]) for row in records]
    if not all(math.isfinite(value) and value >= 0 for value in grad_norms):
        raise ValueError("gradient norms must be finite and nonnegative")
    if max(grad_norms) <= 0:
        raise ValueError("all gradient norms are zero")

    activity: dict[str, dict[str, float]] = {}
    for key in OBJECTIVE_ACTIVITY_METRICS[objective]:
        values = [float(row[key]) for row in records]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError(f"activity metric is invalid: {key}")
        if max(values) <= 0:
            raise ValueError(f"activity metric is always zero: {key}")
        activity[key] = {
            "mean": sum(values) / len(values),
            "max": max(values),
            "sum": sum(values),
        }

    return {
        "schema_version": 1,
        "status": "pass",
        "objective": objective,
        "source_checkpoint": str(source_path),
        "source_recorded_step": source_payload.get("step"),
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": expected_checkpoint_step,
        "expected_total_steps": expected_total_steps,
        "metric_records": len(records),
        "optimizer_updates": int(records[-1]["train/optimizer_updates"]),
        "expected_optimizer_updates": expected_optimizer_updates,
        "grad_norm_mean": sum(grad_norms) / len(grad_norms),
        "grad_norm_max": max(grad_norms),
        "activity": activity,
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
    parser.add_argument("--objective", choices=sorted(OBJECTIVE_ACTIVITY_METRICS), required=True)
    parser.add_argument("--expected-checkpoint-step", type=int, required=True)
    parser.add_argument("--expected-total-steps", type=int, required=True)
    parser.add_argument("--expected-optimizer-updates", type=int)
    parser.add_argument("--frozen-key-fragment")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_rl_training_activity(
        source_path=args.source,
        checkpoint_path=args.checkpoint,
        metadata_path=args.metadata,
        metrics_path=args.metrics,
        objective=args.objective,
        expected_checkpoint_step=args.expected_checkpoint_step,
        expected_total_steps=args.expected_total_steps,
        expected_optimizer_updates=args.expected_optimizer_updates,
        frozen_key_fragment=args.frozen_key_fragment,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
