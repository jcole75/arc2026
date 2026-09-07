#!/usr/bin/env python3
"""Verify that a completed mdlARC TTT run used every support pair every step."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_dir, evaluator = args.run_dir.resolve(), args.evaluator.resolve()
    for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
        require((run_dir / name).is_file(), f"missing {name}")
    require(not (run_dir / "FAILED").exists(), "run has FAILED marker")
    result = load(run_dir / "result.json")
    challenges_path = Path(result["challenges"]).resolve()
    challenges = load(challenges_path)
    require(result.get("status") == "complete", "result incomplete")
    require(int(result.get("ttt_steps_per_task", -1)) == 1000, "TTT horizon drift")
    require(int(result.get("ttt_complete_task_batch_cap", -1)) == 32, "complete-task batch cap drift")
    require(result.get("unseen_task_embedding_init") == "mean_pretrained_task_embedding", "fresh embedding initialization drift")
    require(int(result.get("new_task_count", -1)) == len(challenges) == 30, "fresh task count drift")
    for task_id, task in challenges.items():
        require(task.get("train"), f"{task_id}: no supports")
        require(all("output" in pair for pair in task["train"]), f"{task_id}: unlabeled support")
        require(all(set(pair) == {"input"} for pair in task.get("test", [])), f"{task_id}: test output exposed")
    receipts = {row["task_id"]: row for row in result.get("task_receipts", [])}
    require(set(receipts) == set(challenges), "task receipt coverage drift")
    per_task = {}
    total_supports = 0
    for task_id in sorted(challenges):
        expected = len(challenges[task_id]["train"])
        row = receipts[task_id]
        require(int(row.get("support_examples", -1)) == expected, f"{task_id}: support count drift")
        require(int(row.get("ttt_steps", -1)) == 1000, f"{task_id}: step drift")
        require(expected <= 32, f"{task_id}: supports exceed complete-task cap")
        total_supports += expected
        per_task[task_id] = {
            "support_pairs": expected,
            "optimizer_steps": 1000,
            "support_pair_presentations": expected * 1000,
        }
    source = evaluator.read_text(encoding="utf-8")
    required_source_contracts = (
        "Subset(dataset, support_indices)",
        "batch_size=len(support_indices)",
        "steps_per_epoch=len(support_loader)",
        "for step in range(cli.ttt_steps):",
        "len(support_indices) > cli.ttt_batch_size",
        "model.load_state_dict(base_state, strict=True)",
    )
    missing = [value for value in required_source_contracts if value not in source]
    require(not missing, f"evaluator complete-support implementation drift: {missing}")
    receipt = {
        "schema": "mdlarc-full-support-task-local-ttt-verification-v1",
        "status": "verified_complete_support_every_update",
        "run_dir": str(run_dir),
        "task_count": len(challenges),
        "ttt_steps_per_task": 1000,
        "total_original_support_pairs": total_supports,
        "total_support_pair_presentations": total_supports * 1000,
        "per_task": per_task,
        "contract": "each optimizer update batches the complete original support set for exactly one task; checkpoint state resets before the next task",
        "fresh_embedding_initialization": result["unseen_task_embedding_init"],
        "challenge_contains_test_outputs": False,
        "challenge_sha256": sha256(challenges_path),
        "result_sha256": sha256(run_dir / "result.json"),
        "progress_sha256": sha256(run_dir / "progress.json"),
        "submission_sha256": sha256(run_dir / "submission.json"),
        "evaluator_sha256": sha256(evaluator),
        "verifier_sha256": sha256(Path(__file__).resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
