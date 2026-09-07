#!/usr/bin/env python3
"""Merge prediction-only groupwise runs stratified by visible support count."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


MATCHED_FIELDS = (
    "model",
    "challenge_sha256",
    "mode",
    "prompt_enabled",
    "injection",
    "decode_view_count",
    "training_view_count",
    "virtual_tokens",
    "steps_per_group",
    "prompt_steps",
    "lora_r",
    "lora_alpha",
    "decode_batch_size",
    "max_new_tokens",
    "seed",
    "conditioning_checkpoint_sha256",
    "conditioning_reuse_contract",
    "conditioning_projection_trainable",
    "base_groupwise_evaluator_sha256",
    "projected_groupwise_wrapper_sha256",
)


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


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def expected_strata(challenges: dict[str, Any]) -> dict[int, list[str]]:
    strata: dict[int, list[str]] = {}
    for task_id, task in sorted(challenges.items()):
        support_count = len(task.get("train", []))
        require(support_count > 0, f"task has no visible support pairs: {task_id}")
        require(
            all("output" not in query for query in task.get("test", [])),
            f"challenge contains test output: {task_id}",
        )
        strata.setdefault(support_count, []).append(task_id)
    return strata


def verify_attempts(submission: dict[str, Any], challenges: dict[str, Any], task_ids: list[str]) -> None:
    require(set(submission) == set(task_ids), "stratum submission coverage mismatch")
    for task_id in task_ids:
        outputs = submission[task_id]
        require(
            len(outputs) == len(challenges[task_id]["test"]),
            f"query coverage mismatch: {task_id}",
        )
        for output in outputs:
            require(
                set(output) == {"attempt_1", "attempt_2"},
                f"attempt keys mismatch: {task_id}",
            )
            require(
                valid_grid(output["attempt_1"]) and valid_grid(output["attempt_2"]),
                f"invalid prediction grid: {task_id}",
            )


def merge(run_root: Path, challenges_path: Path, output_dir: Path) -> dict[str, Any]:
    run_root, challenges_path, output_dir = (
        run_root.resolve(),
        challenges_path.resolve(),
        output_dir.resolve(),
    )
    challenges = load(challenges_path)
    strata = expected_strata(challenges)
    challenge_sha = sha256(challenges_path)
    merged: dict[str, Any] = {}
    receipts = []
    reference: dict[str, Any] | None = None
    total_ttt = total_decode = 0.0
    peak_ttt = peak_decode = 0
    global_updates = task_update_contributions = training_examples = 0

    for support_count, task_ids in sorted(strata.items()):
        stratum = run_root / f"support_{support_count}"
        require((stratum / "COMPLETE").is_file(), f"stratum incomplete: {stratum}")
        require(not (stratum / "FAILED").exists(), f"stratum failed: {stratum}")
        paths = {
            name: stratum / name
            for name in (
                "config.json",
                "result.json",
                "submission.json",
                "prediction_audit.json",
            )
        }
        for path in paths.values():
            require(path.is_file(), f"missing stratum artifact: {path}")
        config, result, submission, audit = (load(paths[name]) for name in paths)
        require(config.get("task_ids") == task_ids, f"config task drift: support {support_count}")
        require(result.get("task_ids") == task_ids, f"result task drift: support {support_count}")
        require(result.get("challenge_sha256") == challenge_sha, "challenge hash drift")
        require(result.get("score") is None and result.get("score_receipt") is None, "inline score found")
        require(
            result.get("label_safety")
            == {
                "solutions_argument_supported": False,
                "test_outputs_read": False,
                "grouping_uses_labels": False,
                "predictions_finalized_before_external_scoring": True,
            },
            "label-safety contract drift",
        )
        require(audit.get("status") == "verified_prediction_only", "prediction audit failed")
        require(audit.get("score_state") is None, "prediction audit contains score")
        for key, name in (
            ("config_sha256", "config.json"),
            ("result_sha256", "result.json"),
            ("submission_sha256", "submission.json"),
        ):
            require(audit.get(key) == sha256(paths[name]), f"stratum hash drift: {key}")
        require(len(result.get("group_reports", [])) == 1, "stratum must contain one group")
        group = result["group_reports"][0]
        require(group.get("task_ids") == task_ids, "group task drift")
        require(int(group.get("physical_batch_size", -1)) == len(task_ids), "stratum batch drift")
        require(int(result.get("task_group_size", -1)) == len(task_ids), "configured group-size drift")
        if reference is None:
            reference = result
        else:
            drift = {
                field: (reference.get(field), result.get(field))
                for field in MATCHED_FIELDS
                if reference.get(field) != result.get(field)
            }
            require(not drift, f"recipe drift across strata: {drift}")
        verify_attempts(submission, challenges, task_ids)
        merged.update(submission)
        steps = int(group["optimizer_steps"])
        global_updates += steps
        task_update_contributions += steps * len(task_ids)
        training_examples += int(group["training_examples"])
        total_ttt += float(group["ttt_seconds"])
        total_decode += float(group["decode_seconds"])
        peak_ttt = max(peak_ttt, int(group["ttt_peak_allocated_bytes"]))
        peak_decode = max(peak_decode, int(group["decode_peak_allocated_bytes"]))
        receipts.append(
            {
                "support_count": support_count,
                "task_ids": task_ids,
                "task_count": len(task_ids),
                "prompt_learning_rate": float(result["prompt_learning_rate"]),
                "lora_learning_rate": float(result["lora_learning_rate"]),
                "run_dir": str(stratum),
                "config_sha256": sha256(paths["config.json"]),
                "result_sha256": sha256(paths["result.json"]),
                "submission_sha256": sha256(paths["submission.json"]),
                "prediction_audit_sha256": sha256(paths["prediction_audit.json"]),
            }
        )

    require(reference is not None, "no strata found")
    ordered_submission = {task_id: merged[task_id] for task_id in sorted(challenges)}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "COMPLETE").unlink(missing_ok=True)
    (output_dir / "FAILED").unlink(missing_ok=True)
    submission_path = output_dir / "submission.json"
    atomic_json(submission_path, ordered_submission)
    result = {
        "schema": "nvarc-groupwise-support-strata-merged-v1",
        "status": "complete",
        "run_root": str(run_root),
        "challenges": str(challenges_path),
        "challenge_sha256": challenge_sha,
        "task_ids": sorted(challenges),
        "task_count": len(challenges),
        "support_count_grouping_uses_labels": False,
        "support_count_grouping_contract": "group only by len(task.train), before prediction",
        "strata": receipts,
        "stratum_learning_rates": {
            str(row["support_count"]): {
                "prompt_learning_rate": row["prompt_learning_rate"],
                "lora_learning_rate": row["lora_learning_rate"],
            }
            for row in receipts
        },
        "matched_recipe": {field: reference.get(field) for field in MATCHED_FIELDS},
        "global_optimizer_updates": global_updates,
        "task_update_contributions": task_update_contributions,
        "training_examples": training_examples,
        "ttt_seconds": total_ttt,
        "decode_seconds": total_decode,
        "peak_ttt_allocated_bytes": peak_ttt,
        "peak_decode_allocated_bytes": peak_decode,
        "score": None,
        "score_receipt": None,
        "submission_sha256": sha256(submission_path),
    }
    result_path = output_dir / "result.json"
    atomic_json(result_path, result)
    audit = {
        "schema": "nvarc-groupwise-support-strata-merged-audit-v1",
        "status": "verified_prediction_only",
        "score_state": None,
        "task_ids": sorted(challenges),
        "support_counts": {str(count): len(tasks) for count, tasks in sorted(strata.items())},
        "challenge_sha256": challenge_sha,
        "result_sha256": sha256(result_path),
        "submission_sha256": sha256(submission_path),
        "stratum_prediction_audits": {str(row["support_count"]): row["prediction_audit_sha256"] for row in receipts},
    }
    atomic_json(output_dir / "prediction_audit.json", audit)
    (output_dir / "COMPLETE").touch()
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = merge(args.run_root, args.challenges, args.output_dir)
    except Exception as exc:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        (output / "COMPLETE").unlink(missing_ok=True)
        (output / "FAILED").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
