#!/usr/bin/env python3
"""Audit an exact factorized task/view-ID horizon extension without ARC labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from audit_nvarc_noid_horizon_prefix import (
    ALLOWED_CONFIG_DIFFERENCES,
    atomic_json,
    candidate_agreement,
    load_json,
    require,
    sha256,
)


def verified_factorized_arm(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    require((run_dir / "COMPLETE").is_file(), f"completion marker missing: {run_dir}")
    require(not (run_dir / "FAILED").exists(), f"failure marker exists: {run_dir}")
    config = load_json(run_dir / "config.json")
    result = load_json(run_dir / "result.json")
    submission = load_json(run_dir / "submission.json")
    audit = load_json(run_dir / "prediction_audit.json")
    require(audit.get("status") == "verified_prediction_only", f"prediction-only audit invalid: {run_dir}")
    require(audit.get("score_state") is None, f"prediction audit contains a score: {run_dir}")
    require(result.get("status") == "complete", f"result incomplete: {run_dir}")
    require(result.get("score") is None and result.get("score_receipt") is None, f"result was scored: {run_dir}")
    require(audit.get("config_sha256") == sha256(run_dir / "config.json"), f"config hash mismatch: {run_dir}")
    require(audit.get("result_sha256") == sha256(run_dir / "result.json"), f"result hash mismatch: {run_dir}")
    require(
        audit.get("submission_sha256") == sha256(run_dir / "submission.json"), f"submission hash mismatch: {run_dir}"
    )
    require(len(result.get("group_reports", [])) == 1, f"expected exactly one group: {run_dir}")
    require(result.get("prompt_enabled") is True, f"arm does not enable IDs: {run_dir}")
    require(result.get("mode") == "factorized", f"arm is not factorized-ID mode: {run_dir}")
    return config, result, submission


def audit(short_dir: Path, long_dir: Path) -> dict[str, Any]:
    short_dir, long_dir = short_dir.resolve(), long_dir.resolve()
    short_config, short_result, short_submission = verified_factorized_arm(short_dir)
    long_config, long_result, long_submission = verified_factorized_arm(long_dir)
    differences = {
        key: {"short": short_config.get(key), "long": long_config.get(key)}
        for key in sorted(set(short_config) | set(long_config))
        if short_config.get(key) != long_config.get(key)
    }
    require(set(differences) == ALLOWED_CONFIG_DIFFERENCES, f"unexpected config differences: {sorted(differences)}")
    short_steps = int(short_config["steps_per_group"])
    long_steps = int(long_config["steps_per_group"])
    require(0 < short_steps < long_steps, "horizons are not strictly increasing")
    require(short_config["training_examples_per_task"] == short_steps, "short example horizon mismatch")
    require(long_config["training_examples_per_task"] == long_steps, "long example horizon mismatch")
    prompt_steps = int(short_config["prompt_steps"])
    require(0 < prompt_steps <= short_steps, "invalid factorized-ID stopping point")

    short_group = short_result["group_reports"][0]
    long_group = long_result["group_reports"][0]
    short_losses, long_losses = short_group.get("losses"), long_group.get("losses")
    require(isinstance(short_losses, list) and len(short_losses) == short_steps, "short loss history mismatch")
    require(isinstance(long_losses, list) and len(long_losses) == long_steps, "long loss history mismatch")
    require(short_losses == long_losses[:short_steps], "loss prefix differs at full JSON precision")
    for field in ("group_seed", "initial_loss", "physical_batch_size", "prompt_optimizer_steps", "task_ids"):
        require(short_group.get(field) == long_group.get(field), f"group prefix contract differs: {field}")
    require(short_group.get("prompt_optimizer_steps") == prompt_steps, "factorized-ID update count mismatch")

    tail = long_losses[short_steps:]
    return {
        "schema": "nvarc-factorized-id-horizon-prefix-audit-v1",
        "status": "verified_exact_factorized_id_horizon_extension",
        "score_state": None,
        "short_run_dir": str(short_dir),
        "long_run_dir": str(long_dir),
        "short_steps": short_steps,
        "long_steps": long_steps,
        "prompt_steps": prompt_steps,
        "exact_loss_prefix_length": short_steps,
        "allowed_config_differences": differences,
        "tail": {
            "steps": len(tail),
            "mean_loss": fmean(tail),
            "min_loss": min(tail),
            "max_loss": max(tail),
            "final_loss": tail[-1],
        },
        "submission_agreement": candidate_agreement(short_submission, long_submission),
        "short": {
            name: sha256(short_dir / f"{name.removesuffix('_sha256')}.json")
            for name in ("config_sha256", "result_sha256", "submission_sha256")
        },
        "long": {
            name: sha256(long_dir / f"{name.removesuffix('_sha256')}.json")
            for name in ("config_sha256", "result_sha256", "submission_sha256")
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-dir", type=Path, required=True)
    parser.add_argument("--long-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    receipt = audit(args.short_dir, args.long_dir)
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
