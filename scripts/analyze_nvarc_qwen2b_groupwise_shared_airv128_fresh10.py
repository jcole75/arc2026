#!/usr/bin/env python3
"""Score the sealed tasks31-40 selected no-ID/shared-ID AIRV128 comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission, sha256
from nvarc_qwen_task_aug_embedding_ttt import atomic_json


LABEL_SAFETY = {
    "grouping_uses_labels": False,
    "predictions_finalized_before_external_scoring": True,
    "solutions_argument_supported": False,
    "test_outputs_read": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    marker = root / "FRONTIER_COMPLETE"
    if not marker.is_file():
        raise FileNotFoundError("refusing to open labels before FRONTIER_COMPLETE")

    frozen: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, str]]] = []
    for arm in ("selected_no_id", "selected_shared"):
        arm_root = root / arm
        paths = {
            name: arm_root / name
            for name in ("config.json", "result.json", "submission.json", "COMPLETE")
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        if (arm_root / "FAILED").exists():
            raise ValueError(f"failed prediction arm: {arm}")
        result = json.loads(paths["result.json"].read_text(encoding="utf-8"))
        config = json.loads(paths["config.json"].read_text(encoding="utf-8"))
        if (
            "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
        ):
            raise ValueError(f"labels entered prediction arm: {arm}")
        submission = json.loads(paths["submission.json"].read_text(encoding="utf-8"))
        if sha256(paths["submission.json"]) != result.get("submission_sha256"):
            raise ValueError(f"submission hash mismatch: {arm}")
        if max(path.stat().st_mtime_ns for path in paths.values()) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        frozen.append(
            (
                arm,
                result,
                submission,
                {
                    "config_sha256": sha256(paths["config.json"]),
                    "result_sha256": sha256(paths["result.json"]),
                    "submission_sha256": sha256(paths["submission.json"]),
                },
            )
        )

    # This is intentionally the first solutions read in this process.
    solutions_path = args.solutions.resolve()
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    task_ids = frozen[0][1]["task_ids"]
    records = []
    for arm, result, submission, hashes in frozen:
        if result["task_ids"] != task_ids or set(submission) != set(task_ids):
            raise ValueError(f"task coverage/order drift: {arm}")
        group = result["group_reports"][0]
        records.append(
            {
                "arm": arm,
                "mode": "none" if arm == "selected_no_id" else "shared",
                "prompt_enabled": result["prompt_enabled"],
                "total_steps": result["steps_per_group"],
                "prompt_steps": result["prompt_steps"],
                "lora_learning_rate": result["lora_learning_rate"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "training_examples": int(group["training_examples"]),
                "ttt_seconds": float(group["ttt_seconds"]),
                "decode_seconds": float(group["decode_seconds"]),
                "peak_ttt_allocated_bytes": int(group["ttt_peak_allocated_bytes"]),
                "peak_decode_allocated_bytes": int(group["decode_peak_allocated_bytes"]),
                "score": score_submission(submission, solutions, task_ids),
                "hashes": hashes,
            }
        )
    summary = {
        "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-analysis-v1",
        "status": "complete",
        "run_root": str(root),
        "solutions": str(solutions_path),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "task_ids": task_ids,
        "records": records,
    }
    atomic_json(root / "analysis.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
