#!/usr/bin/env python3
"""Independently verify matched no-ID/factorized-ID TTT batch frontiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_nvarc_qwen2b_taskid_long_continue import atomic_json, digest, independent_score, load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--kind", choices=("fixed_examples", "update_matched"), required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not (root / "FRONTIER_COMPLETE").is_file():
        raise FileNotFoundError(root / "FRONTIER_COMPLETE")
    batches = (1, 4, 8, 16) if args.kind == "fixed_examples" else (4, 8, 16)
    suffix = "" if args.kind == "fixed_examples" else "_u64"
    expected = {f"{mode}_b{batch}{suffix}" for mode in ("no_id", "factorized") for batch in batches}
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != expected:
        raise ValueError(f"frontier arm mismatch: {actual ^ expected}")
    for arm in expected:
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (root / arm / name).is_file():
                raise FileNotFoundError(root / arm / name)

    solutions_path = args.solutions.resolve()
    solutions = load(solutions_path)
    solutions_sha256 = digest(solutions_path)
    records = []
    by_batch = {}
    for arm in sorted(expected):
        arm_root = root / arm
        result = load(arm_root / "result.json")
        config = load(arm_root / "config.json")
        submission_path = arm_root / "submission.json"
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if result["status"] != "complete" or digest(submission_path) != result["submission_sha256"]:
            raise ValueError(f"result/submission receipt drift: {arm}")
        batch = int(result["train_batch_size"])
        reports = result["task_reports"]
        expected_examples = 64 if args.kind == "fixed_examples" else 64 * batch
        expected_updates = 64 // batch if args.kind == "fixed_examples" else 64
        if any(int(row["training_examples"]) != expected_examples for row in reports):
            raise ValueError(f"example-count mismatch: {arm}")
        if any(int(row["optimizer_steps"]) != expected_updates for row in reports):
            raise ValueError(f"optimizer-update mismatch: {arm}")
        prompt_enabled = bool(result["prompt_enabled"])
        if prompt_enabled != arm.startswith("factorized_"):
            raise ValueError(f"conditioning-arm identity drift: {arm}")
        receipt = result.get("score_receipt")
        if receipt is not None and (
            not receipt["scored_after_submission_was_finalized"]
            or receipt["solutions_sha256"] != solutions_sha256
        ):
            raise ValueError(f"post-submission score receipt drift: {arm}")
        score = independent_score(load(submission_path), solutions, result["task_ids"])
        if result.get("score") is not None:
            for key in ("task_hits", "total_tasks", "query_hits", "total_queries"):
                if int(score[key]) != int(result["score"][key]):
                    raise ValueError(f"independent score mismatch: {arm} {key}")
        record = {
            "arm": arm,
            "batch_size": batch,
            "prompt_enabled": prompt_enabled,
            "examples_per_task": expected_examples,
            "updates_per_task": expected_updates,
            **score,
            "submission_sha256": result["submission_sha256"],
            "ttt_seconds": sum(float(row["ttt_seconds"]) for row in reports),
            "ttt_examples_per_second": sum(int(row["training_examples"]) for row in reports)
            / sum(float(row["ttt_seconds"]) for row in reports),
            "max_ttt_peak_allocated_bytes": max(int(row["ttt_peak_allocated_bytes"]) for row in reports),
        }
        records.append(record)
        by_batch.setdefault(batch, {})["factorized" if prompt_enabled else "no_id"] = (result, record)

    matched_keys = ("model", "challenge_sha256", "task_ids", "views", "virtual_tokens", "steps", "train_batch_size", "train_examples", "decode_batch_size", "lora_learning_rate", "lora_r", "lora_alpha", "seed", "injection")
    for batch, modes in by_batch.items():
        if set(modes) != {"no_id", "factorized"}:
            raise ValueError(f"batch {batch} lacks a matched pair")
        no_id, factorized = modes["no_id"][0], modes["factorized"][0]
        drift = [key for key in matched_keys if no_id.get(key) != factorized.get(key)]
        if drift:
            raise ValueError(f"matched recipe drift at batch {batch}: {drift}")
        for left, right in zip(no_id["task_reports"], factorized["task_reports"], strict=True):
            if left["task_id"] != right["task_id"] or abs(float(left["initial_loss"]) - float(right["initial_loss"])) > 1e-6:
                raise ValueError(f"zero-init matched-loss drift at batch {batch}")
    verification = {
        "status": "verified_complete",
        "kind": args.kind,
        "root": str(root),
        "solutions_sha256": solutions_sha256,
        "matched_recipe_keys": list(matched_keys),
        "records": records,
    }
    atomic_json(root / "verification.json", verification)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
