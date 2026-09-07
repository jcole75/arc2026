#!/usr/bin/env python3
"""Verify an exact TTT data-schedule prefix while reporting GPU loss drift."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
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


def expected_usage(result: dict[str, Any], steps: int) -> dict[str, dict[str, dict[str, int]]]:
    group = result["group_reports"][0]
    task_ids = group["task_ids"]
    views = result["training_views"]
    pair_count = int(result["support_pairs_per_task"])
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for task_id in task_ids:
        task_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for update in range(steps):
            offset = update % (pair_count * len(views))
            view_index, pair_index = divmod(offset, pair_count)
            task_counts[str(views[view_index]["id"])][str(pair_index)] += 1
        counts[task_id] = {
            view: dict(sorted(rows.items(), key=lambda item: int(item[0])))
            for view, rows in sorted(task_counts.items(), key=lambda item: int(item[0]))
        }
    return counts


def verified_arm(run_dir: Path, prompt_enabled: bool) -> tuple[dict, dict, dict]:
    for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
        require((run_dir / name).is_file(), f"missing {name}: {run_dir}")
    require(not (run_dir / "FAILED").exists(), f"failure marker exists: {run_dir}")
    config, result = load_json(run_dir / "config.json"), load_json(run_dir / "result.json")
    audit, submission = load_json(run_dir / "prediction_audit.json"), load_json(run_dir / "submission.json")
    require(audit.get("status") == "verified_prediction_only", f"prediction audit invalid: {run_dir}")
    require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {run_dir}")
    require(result.get("prompt_enabled") is prompt_enabled, f"prompt-mode drift: {run_dir}")
    require(result.get("mode") == "factorized", f"mode drift: {run_dir}")
    require(result.get("status") == "complete", f"incomplete result: {run_dir}")
    if prompt_enabled:
        require(int(result.get("prompt_steps", -1)) > 0, f"missing prompt updates: {run_dir}")
    else:
        require(int(result.get("prompt_steps", -1)) == 0, f"unexpected prompt updates: {run_dir}")
    require(audit.get("config_sha256") == sha256(run_dir / "config.json"), f"config hash drift: {run_dir}")
    require(audit.get("result_sha256") == sha256(run_dir / "result.json"), f"result hash drift: {run_dir}")
    require(audit.get("submission_sha256") == sha256(run_dir / "submission.json"), f"submission hash drift: {run_dir}")
    require(len(result.get("group_reports", [])) == 1, f"expected one group: {run_dir}")
    return config, result, submission


def audit(short_dir: Path, long_dir: Path, prompt_enabled: bool) -> dict[str, Any]:
    short_dir, long_dir = short_dir.resolve(), long_dir.resolve()
    short_config, short_result, short_submission = verified_arm(short_dir, prompt_enabled)
    long_config, long_result, long_submission = verified_arm(long_dir, prompt_enabled)
    differences = {
        key: {"short": short_config.get(key), "long": long_config.get(key)}
        for key in sorted(set(short_config) | set(long_config))
        if short_config.get(key) != long_config.get(key)
    }
    require(set(differences) == ALLOWED_CONFIG_DIFFERENCES, f"unexpected config differences: {sorted(differences)}")
    short_steps, long_steps = int(short_config["steps_per_group"]), int(long_config["steps_per_group"])
    require(0 < short_steps < long_steps, "horizons are not strictly increasing")
    short_group, long_group = short_result["group_reports"][0], long_result["group_reports"][0]
    for label, result, group, steps in (
        ("short", short_result, short_group, short_steps),
        ("long", long_result, long_group, long_steps),
    ):
        require(group.get("task_view_pair_example_counts") == expected_usage(result, steps), f"{label} schedule receipt drift")
        require(int(group.get("optimizer_steps", -1)) == steps, f"{label} optimizer-step drift")
        require(int(group.get("training_examples_per_task", -1)) == steps, f"{label} example horizon drift")
    for field in ("group_seed", "physical_batch_size", "task_ids"):
        require(short_group.get(field) == long_group.get(field), f"group recipe differs: {field}")
    expected_prompt_steps = int(short_result["prompt_steps"]) if prompt_enabled else 0
    require(int(short_group.get("prompt_optimizer_steps", -1)) == expected_prompt_steps, "short prompt-step drift")
    require(int(long_group.get("prompt_optimizer_steps", -1)) == expected_prompt_steps, "long prompt-step drift")
    initial_delta = abs(float(short_group["initial_loss"]) - float(long_group["initial_loss"]))
    require(initial_delta <= 1e-5, "initial group losses are not numerically matched")
    short_losses, long_losses = short_group["losses"], long_group["losses"]
    require(len(short_losses) == short_steps and len(long_losses) == long_steps, "loss-history length drift")
    require(math.isclose(short_losses[0], long_losses[0], rel_tol=0.0, abs_tol=1e-5), "initial losses are not numerically matched")
    deltas = [abs(float(a) - float(b)) for a, b in zip(short_losses, long_losses, strict=False)]
    exact = sum(float(a) == float(b) for a, b in zip(short_losses, long_losses, strict=False))
    return {
        "schema": "nvarc-horizon-schedule-prefix-audit-v1",
        "status": "verified_exact_schedule_prefix",
        "prompt_enabled": prompt_enabled,
        "score_state": None,
        "short_run_dir": str(short_dir),
        "long_run_dir": str(long_dir),
        "short_steps": short_steps,
        "long_steps": long_steps,
        "exact_schedule_prefix_length": short_steps,
        "loss_diagnostics_only": {
            "bitwise_equal_steps": exact,
            "max_absolute_difference": max(deltas),
            "mean_absolute_difference": fmean(deltas),
            "initial_absolute_difference": deltas[0],
            "initial_group_loss_absolute_difference": initial_delta,
            "contract": "GPU optimizer trajectories are diagnostic, not the proof of data-schedule identity",
        },
        "allowed_config_differences": differences,
        "submission_agreement": candidate_agreement(short_submission, long_submission),
        "short_hashes": {name: sha256(short_dir / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")},
        "long_hashes": {name: sha256(long_dir / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-dir", type=Path, required=True)
    parser.add_argument("--long-dir", type=Path, required=True)
    parser.add_argument("--prompt-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = audit(args.short_dir, args.long_dir, args.prompt_enabled)
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
