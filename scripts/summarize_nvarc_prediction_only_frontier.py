#!/usr/bin/env python3
"""Summarize audited NVARC frontier arms without reading solution labels."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from typing import Any

from nvarc_qwen_task_aug_embedding_ttt import atomic_json, sha256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def candidate_set(output: dict[str, Any]) -> set[str]:
    return {
        json.dumps(output[name], separators=(",", ":"), sort_keys=True)
        for name in ("attempt_1", "attempt_2")
    }


def summarize(root: Path) -> dict[str, Any]:
    root = root.resolve()
    prereg_path = root / "frontier_config.json"
    require(prereg_path.is_file(), "frontier configuration is missing")
    prereg = json.loads(prereg_path.read_text())
    recipes = set(prereg.get("recipes", {}))
    require(bool(recipes), "frontier recipes are missing")
    records: list[dict[str, Any]] = []
    submissions: dict[str, dict[str, Any]] = {}
    for arm in sorted(recipes):
        arm_root = root / arm
        if not (arm_root / "COMPLETE").is_file():
            continue
        require(not (arm_root / "FAILED").exists(), f"completed arm has failure marker: {arm}")
        paths = {
            name: arm_root / name
            for name in (
                "config.json",
                "result.json",
                "submission.json",
                "prediction_audit.json",
            )
        }
        for name, path in paths.items():
            require(path.is_file(), f"audited arm is missing {name}: {arm}")
        result = json.loads(paths["result.json"].read_text())
        audit = json.loads(paths["prediction_audit.json"].read_text())
        submission = json.loads(paths["submission.json"].read_text())
        require(result.get("score") is None and result.get("score_receipt") is None, f"scored arm: {arm}")
        require(audit.get("status") == "verified_prediction_only", f"invalid audit status: {arm}")
        require(audit.get("score_state") is None, f"audit contains score state: {arm}")
        require(audit.get("config_sha256") == sha256(paths["config.json"]), f"config hash mismatch: {arm}")
        require(audit.get("result_sha256") == sha256(paths["result.json"]), f"result hash mismatch: {arm}")
        require(audit.get("submission_sha256") == sha256(paths["submission.json"]), f"submission hash mismatch: {arm}")
        group = result["group_reports"][0]
        requested = int(audit["requested_decode_views"])
        valid = int(audit["valid_decode_views"])
        records.append(
            {
                "arm": arm,
                "mode": "none" if not result["prompt_enabled"] else result["mode"],
                "optimizer_steps": int(group["optimizer_steps"]),
                "prompt_optimizer_steps": int(group["prompt_optimizer_steps"]),
                "training_examples": int(group["training_examples"]),
                "ttt_seconds": float(group["ttt_seconds"]),
                "decode_seconds": float(group["decode_seconds"]),
                "elapsed_seconds": float(result["elapsed_seconds"]),
                "ttt_examples_per_second": int(group["training_examples"])
                / float(group["ttt_seconds"]),
                "requested_decode_attempts": requested,
                "valid_decode_attempts": valid,
                "valid_decode_fraction": valid / requested,
                "ttt_peak_allocated_bytes": int(group["ttt_peak_allocated_bytes"]),
                "decode_peak_allocated_bytes": int(group["decode_peak_allocated_bytes"]),
                "result_sha256": audit["result_sha256"],
                "submission_sha256": audit["submission_sha256"],
                "prediction_audit_sha256": sha256(paths["prediction_audit.json"]),
                "score": None,
            }
        )
        submissions[arm] = submission
    comparisons: list[dict[str, Any]] = []
    for left, right in combinations(sorted(submissions), 2):
        require(set(submissions[left]) == set(submissions[right]), "comparison task coverage mismatch")
        queries = first_equal = record_equal = any_overlap = 0
        for task_id in submissions[left]:
            left_outputs = submissions[left][task_id]
            right_outputs = submissions[right][task_id]
            require(len(left_outputs) == len(right_outputs), "comparison query coverage mismatch")
            for left_output, right_output in zip(
                left_outputs, right_outputs, strict=True
            ):
                queries += 1
                first_equal += left_output["attempt_1"] == right_output["attempt_1"]
                record_equal += left_output == right_output
                any_overlap += bool(candidate_set(left_output) & candidate_set(right_output))
        comparisons.append(
            {
                "left": left,
                "right": right,
                "query_count": queries,
                "attempt_1_identical": first_equal,
                "two_attempt_record_identical": record_equal,
                "any_candidate_overlap": any_overlap,
            }
        )
    return {
        "schema": "arc2026.nvarc-prediction-only-frontier-progress.v1",
        "status": "prediction_only_in_progress" if len(records) < len(recipes) else "all_predictions_audited",
        "run_root": str(root),
        "frontier_config_sha256": sha256(prereg_path),
        "expected_arm_count": len(recipes),
        "audited_arm_count": len(records),
        "pending_arms": sorted(recipes - {row["arm"] for row in records}),
        "records": records,
        "pairwise_prediction_agreement": comparisons,
        "solutions_argument_supported": False,
        "solutions_opened": False,
        "score_state": None,
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    receipt = summarize(args.root)
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
