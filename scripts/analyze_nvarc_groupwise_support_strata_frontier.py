#!/usr/bin/env python3
"""Score a frozen support-stratified groupwise frontier after completion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission
from nvarc_qwen_task_aug_embedding_ttt import atomic_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def analyze(root: Path, solutions_path: Path) -> dict[str, Any]:
    root, solutions_path = root.resolve(), solutions_path.resolve()
    prereg_path = root / "frontier_config.json"
    marker = root / "FRONTIER_COMPLETE"
    require(prereg_path.is_file(), "frontier preregistration is missing")
    require(marker.is_file(), "refusing to open solutions before FRONTIER_COMPLETE")
    prereg = load(prereg_path)
    expected = set(prereg.get("recipes", {}))
    require(bool(expected), "preregistered recipes are missing")
    frozen: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    hashes: dict[str, dict[str, str]] = {}
    task_ids: list[str] | None = None

    # Freeze and validate every prediction before the first solution read.
    for arm in sorted(expected):
        arm_root = root / arm
        require((arm_root / "COMPLETE").is_file(), f"incomplete arm: {arm}")
        require(not (arm_root / "FAILED").exists(), f"failed arm: {arm}")
        paths = {name: arm_root / name for name in ("result.json", "submission.json", "prediction_audit.json")}
        for path in paths.values():
            require(path.is_file(), f"missing frozen artifact: {path}")
        result, submission, audit = (load(paths[name]) for name in paths)
        require(result.get("schema") == "nvarc-groupwise-support-strata-merged-v1", f"schema drift: {arm}")
        require(result.get("status") == "complete", f"incomplete result: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only", f"audit failed: {arm}")
        require(audit.get("score_state") is None, f"audit contains score: {arm}")
        require(audit.get("result_sha256") == sha256(paths["result.json"]), f"result hash drift: {arm}")
        require(audit.get("submission_sha256") == sha256(paths["submission.json"]), f"submission hash drift: {arm}")
        require(
            result.get("submission_sha256") == sha256(paths["submission.json"]), f"result submission hash drift: {arm}"
        )
        current_tasks = result.get("task_ids")
        require(isinstance(current_tasks, list) and current_tasks, f"task IDs missing: {arm}")
        if task_ids is None:
            task_ids = current_tasks
        require(current_tasks == task_ids, f"task panel drift: {arm}")
        require(set(submission) == set(task_ids), f"submission coverage drift: {arm}")
        frozen[arm] = (result, submission)
        hashes[arm] = {
            "result_sha256": sha256(paths["result.json"]),
            "submission_sha256": sha256(paths["submission.json"]),
            "prediction_audit_sha256": sha256(paths["prediction_audit.json"]),
        }

    require(set(frozen) == expected, "prediction arm coverage drift")
    require(task_ids is not None, "no frozen tasks")
    # This is intentionally the first solution-file read in this process.
    solutions = load(solutions_path)
    require(set(task_ids) <= set(solutions), "solutions do not cover frozen tasks")
    records = []
    for arm in sorted(frozen):
        result, submission = frozen[arm]
        score = score_submission(submission, solutions, task_ids)
        recipe = result["matched_recipe"]
        records.append(
            {
                "arm": arm,
                "model": recipe.get("model"),
                "mode": "none" if not recipe.get("prompt_enabled") else recipe.get("mode"),
                "conditioning_checkpoint_sha256": recipe.get("conditioning_checkpoint_sha256"),
                "steps_per_stratum": recipe.get("steps_per_group"),
                "prompt_steps": recipe.get("prompt_steps"),
                "stratum_learning_rates": result["stratum_learning_rates"],
                "global_optimizer_updates": result["global_optimizer_updates"],
                "task_update_contributions": result["task_update_contributions"],
                "training_examples": result["training_examples"],
                "ttt_seconds": result["ttt_seconds"],
                "decode_seconds": result["decode_seconds"],
                "peak_ttt_allocated_bytes": result["peak_ttt_allocated_bytes"],
                "peak_decode_allocated_bytes": result["peak_decode_allocated_bytes"],
                "score": score,
                "hashes": hashes[arm],
            }
        )
    selected = min(
        records,
        key=lambda row: (
            -row["score"]["exact_task_count"],
            -row["score"]["macro_best_attempt_cell_accuracy"],
            float(row["ttt_seconds"]),
            row["arm"],
        ),
    )["arm"]
    analysis = {
        "schema": "nvarc-groupwise-support-strata-frontier-analysis-v1",
        "status": "complete",
        "run_root": str(root),
        "task_ids": task_ids,
        "solutions": str(solutions_path),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "prediction_only_required": True,
        "preregistration_sha256": sha256(prereg_path),
        "selected_arm": selected,
        "selection_policy": "exact tasks, macro cell accuracy, TTT seconds",
        "records": records,
    }
    atomic_json(root / "analysis.json", analysis)
    lines = [
        "# Support-stratified grouped TTT frontier",
        "",
        "Solutions were opened only after every merged prediction arm was hash-frozen.",
        "",
        "| Arm | Exact | Macro cell | TTT s | Decode s | Task updates |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in records:
        score = row["score"]
        lines.append(
            f"| {row['arm']} | {score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.1f} | {row['decode_seconds']:.1f} | "
            f"{row['task_update_contributions']} |"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    args = parser.parse_args()
    analysis = analyze(args.root, args.solutions)
    print(json.dumps(analysis, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
