#!/usr/bin/env python3
"""Score the prediction-only group-30 AIRV128 frontier host-side."""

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
        paths = {
            "config": arm_root / "config.json",
            "submission": arm_root / "submission.json",
            "complete": arm_root / "COMPLETE",
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        if (arm_root / "FAILED").exists():
            raise ValueError(f"failed prediction arm: {arm_root.name}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        config = json.loads(paths["config"].read_text(encoding="utf-8"))
        if (
            "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
        ):
            raise ValueError(f"labels entered prediction arm: {arm_root.name}")
        if sha256(paths["submission"]) != result.get("submission_sha256"):
            raise ValueError(f"submission hash mismatch: {arm_root.name}")
        if max(path.stat().st_mtime_ns for path in (*paths.values(), result_path)) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm_root.name}")
        frozen.append(
            (
                arm_root.name,
                result,
                json.loads(paths["submission"].read_text(encoding="utf-8")),
                {
                    "config_sha256": sha256(paths["config"]),
                    "result_sha256": sha256(result_path),
                    "submission_sha256": sha256(paths["submission"]),
                },
            )
        )
    if not frozen:
        raise ValueError("no finalized prediction arms")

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
        examples = int(group["training_examples"])
        ttt_seconds = float(group["ttt_seconds"])
        records.append(
            {
                "arm": arm,
                "mode": "none" if not result["prompt_enabled"] else result["mode"],
                "prompt_enabled": result["prompt_enabled"],
                "task_group_size": result["task_group_size"],
                "physical_batch_size_full_group": result["physical_batch_size_full_group"],
                "steps_per_group": result["steps_per_group"],
                "global_optimizer_updates": int(group["optimizer_steps"]),
                "training_examples": examples,
                "training_examples_per_task": result["training_examples_per_task"],
                "training_view_count": result["training_view_count"],
                "decode_view_count": result["decode_view_count"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": result["prompt_steps"],
                "lora_learning_rate": result["lora_learning_rate"],
                "ttt_seconds": ttt_seconds,
                "ttt_examples_per_second": examples / ttt_seconds,
                "decode_seconds": float(group["decode_seconds"]),
                "peak_ttt_allocated_bytes": int(group["ttt_peak_allocated_bytes"]),
                "peak_decode_allocated_bytes": int(group["decode_peak_allocated_bytes"]),
                "score": score_submission(submission, solutions, task_ids),
                "hashes": hashes,
            }
        )
    summary = {
        "schema": "nvarc-qwen2b-groupwise-shared-airv128-group30-analysis-v1",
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
        "# NVARC Qwen 2B group-30 shared-ID AIRV128 frontier",
        "",
        "All 30 development tasks share one LoRA. Labels were opened only after every prediction finalized.",
        "",
        "| Arm | Mode | Updates | ID updates | Exact | Macro cell | TTT s | Decode s | Ex/s | Peak GiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in records:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {row['mode']} | {row['global_optimizer_updates']} | "
            f"{row['prompt_steps']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.2f} | {row['decode_seconds']:.2f} | "
            f"{row['ttt_examples_per_second']:.2f} | "
            f"{row['peak_ttt_allocated_bytes'] / 2**30:.2f} |"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
