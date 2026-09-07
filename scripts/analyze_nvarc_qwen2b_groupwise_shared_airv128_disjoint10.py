#!/usr/bin/env python3
"""Score the prediction-only disjoint group-10 AIRV128 frontier host-side."""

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
    for result_path in sorted(root.glob("*/result.json")):
        arm_root = result_path.parent
        config_path = arm_root / "config.json"
        submission_path = arm_root / "submission.json"
        complete_path = arm_root / "COMPLETE"
        for path in (config_path, submission_path, complete_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if (arm_root / "FAILED").exists():
            raise ValueError(f"failed prediction arm: {arm_root.name}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
        ):
            raise ValueError(f"labels entered prediction arm: {arm_root.name}")
        if sha256(submission_path) != result.get("submission_sha256"):
            raise ValueError(f"submission hash mismatch: {arm_root.name}")
        if max(
            result_path.stat().st_mtime_ns,
            config_path.stat().st_mtime_ns,
            submission_path.stat().st_mtime_ns,
            complete_path.stat().st_mtime_ns,
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm_root.name}")
        frozen.append(
            (
                arm_root.name,
                result,
                json.loads(submission_path.read_text(encoding="utf-8")),
                {
                    "config_sha256": sha256(config_path),
                    "result_sha256": sha256(result_path),
                    "submission_sha256": sha256(submission_path),
                },
            )
        )
    if not frozen:
        raise ValueError("no finalized prediction arms")

    # This is intentionally the first solutions read in this process.
    solutions_path = args.solutions.resolve()
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    task_ids = frozen[0][1]["task_ids"]
    records = []
    for arm, result, submission, hashes in frozen:
        if result["task_ids"] != task_ids or set(submission) != set(task_ids):
            raise ValueError(f"task coverage/order drift: {arm}")
        groups = result["group_reports"]
        if len(groups) != 1:
            raise ValueError(f"expected one group: {arm}")
        group = groups[0]
        training_examples = int(group["training_examples"])
        ttt_seconds = float(group["ttt_seconds"])
        records.append(
            {
                "arm": arm,
                "mode": result["mode"],
                "prompt_enabled": result["prompt_enabled"],
                "task_group_size": result["task_group_size"],
                "physical_batch_size_full_group": result[
                    "physical_batch_size_full_group"
                ],
                "group_count": 1,
                "steps_per_group": result["steps_per_group"],
                "global_optimizer_updates": int(group["optimizer_steps"]),
                "task_update_contributions": int(group["optimizer_steps"])
                * len(group["task_ids"]),
                "training_examples": training_examples,
                "training_examples_per_task": result["training_examples_per_task"],
                "training_view_count": result["training_view_count"],
                "decode_view_count": result["decode_view_count"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": result["prompt_steps"],
                "lora_learning_rate": result["lora_learning_rate"],
                "ttt_seconds": ttt_seconds,
                "ttt_examples_per_second": training_examples / ttt_seconds,
                "decode_seconds": float(group["decode_seconds"]),
                "peak_ttt_allocated_bytes": int(group["ttt_peak_allocated_bytes"]),
                "peak_decode_allocated_bytes": int(group["decode_peak_allocated_bytes"]),
                "score": score_submission(submission, solutions, task_ids),
                "hashes": hashes,
            }
        )
    summary = {
        "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-analysis-v1",
        "status": "complete",
        "run_root": str(root),
        "solutions": str(solutions_path),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "task_ids": task_ids,
        "records": records,
    }
    atomic_json(root / "analysis.json", summary)
    lines = [
        "# NVARC Qwen 2B groupwise shared-ID AIRV128 disjoint-10 frontier",
        "",
        "All arms use one group of ten tasks. ID arms use 64 LoRA updates; no-ID controls use 64 and 128. Labels were opened only after all predictions finalized.",
        "",
        "| Arm | Prompt | ID steps | Exact | Macro cell | TTT s | Decode s | Ex/s | TTT peak GiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        score = record["score"]
        lines.append(
            f"| {record['arm']} | {'yes' if record['prompt_enabled'] else 'no'} | "
            f"{record['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{record['ttt_seconds']:.2f} | {record['decode_seconds']:.2f} | "
            f"{record['ttt_examples_per_second']:.2f} | "
            f"{record['peak_ttt_allocated_bytes'] / 2**30:.2f} |"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
