#!/usr/bin/env python3
"""Verify and select an output-invariant input-only decode batch frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_nvarc_qwen2b_taskid_long_continue import atomic_json, digest, independent_score, load


BATCHES = (1, 8, 32, 64, 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--id-stop-selection", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def selected_prompt_recipe(selection: dict) -> tuple[float, int]:
    selected_id = selection.get("best_factorized_id")
    if selection.get("status") != "complete" or selected_id is None:
        raise ValueError("ID-stop selection is incomplete")
    return float(selected_id["prompt_learning_rate"]), int(selected_id["prompt_steps"])


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not (root / "FRONTIER_COMPLETE").is_file():
        raise FileNotFoundError(root / "FRONTIER_COMPLETE")
    baseline_root = root / "factorized_decode_b1"
    for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
        if not (baseline_root / name).is_file():
            raise FileNotFoundError(baseline_root / name)
    # Baseline submission exists before labels are opened here.
    solutions_path = args.solutions.resolve()
    solutions = load(solutions_path)
    solutions_sha256 = digest(solutions_path)
    baseline_result = load(baseline_root / "result.json")
    baseline_hash = digest(baseline_root / "submission.json")
    if baseline_result.get("adaptation_cache_role") != "write":
        raise ValueError("batch-1 baseline did not create the shared adaptation cache")
    baseline_reports = {row["task_id"]: row for row in baseline_result["task_reports"]}
    baseline_adaptation = {
        task_id: row.get("adaptation_cache_sha256")
        for task_id, row in baseline_reports.items()
    }
    baseline_decode_tokens = {
        task_id: row.get("decode_tokens_sha256")
        for task_id, row in baseline_reports.items()
    }
    if not all(baseline_adaptation.values()) or not all(baseline_decode_tokens.values()):
        raise ValueError("batch-1 baseline lacks adaptation or generated-token hashes")
    baseline_score = independent_score(
        load(baseline_root / "submission.json"), solutions, baseline_result["task_ids"]
    )
    id_stop_selection_path = args.id_stop_selection.resolve()
    id_stop_selection = load(id_stop_selection_path)
    selected_prompt_learning_rate, selected_prompt_steps = selected_prompt_recipe(id_stop_selection)
    if (
        abs(float(baseline_result["prompt_learning_rate"]) - selected_prompt_learning_rate) > 1e-12
        or int(baseline_result["prompt_steps"]) != selected_prompt_steps
    ):
        raise ValueError("decode frontier did not use the independently selected factorized ID recipe")
    matched_keys = (
        "model",
        "challenge_sha256",
        "task_ids",
        "mode",
        "views",
        "virtual_tokens",
        "steps",
        "train_batch_size",
        "train_examples",
        "prompt_learning_rate",
        "prompt_steps",
        "lora_learning_rate",
        "lora_r",
        "lora_alpha",
        "seed",
        "prompt_enabled",
        "injection",
    )
    records = []
    successful = []
    for batch in BATCHES:
        arm = root / f"factorized_decode_b{batch}"
        failed = arm / "FAILED"
        if failed.is_file() and not (arm / "COMPLETE").is_file():
            records.append({"decode_batch_size": batch, "status": "failed", "failure": failed.read_text(encoding="utf-8").strip()})
            continue
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (arm / name).is_file():
                raise FileNotFoundError(arm / name)
        result = load(arm / "result.json")
        config = load(arm / "config.json")
        if result["status"] != "complete" or int(result["decode_batch_size"]) != batch:
            raise ValueError(f"decode result drift: batch {batch}")
        expected_cache_role = "write" if batch == 1 else "read"
        if result.get("adaptation_cache_role") != expected_cache_role:
            raise ValueError(f"adaptation cache role drift: batch {batch}")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: batch {batch}")
        drift = {key for key in matched_keys if result.get(key) != baseline_result.get(key)}
        if drift:
            raise ValueError(f"adaptation recipe drift at batch {batch}: {sorted(drift)}")
        submission_path = arm / "submission.json"
        submission_hash = digest(submission_path)
        if submission_hash != result["submission_sha256"]:
            raise ValueError(f"submission hash mismatch: batch {batch}")
        receipt = result["score_receipt"]
        if not receipt["scored_after_submission_was_finalized"] or receipt["solutions_sha256"] != solutions_sha256:
            raise ValueError(f"post-submission score receipt drift: batch {batch}")
        score = independent_score(load(submission_path), solutions, result["task_ids"])
        for key in ("task_hits", "total_tasks", "query_hits", "total_queries"):
            if int(score[key]) != int(result["score"][key]):
                raise ValueError(f"independent score mismatch: batch {batch} {key}")
        reports = result["task_reports"]
        report_by_task = {row["task_id"]: row for row in reports}
        adaptation = {
            task_id: row.get("adaptation_cache_sha256")
            for task_id, row in report_by_task.items()
        }
        if adaptation != baseline_adaptation:
            raise ValueError(f"post-TTT adaptation state drift: batch {batch}")
        for task_id, row in report_by_task.items():
            cache_path = Path(row["adaptation_cache_path"])
            if not cache_path.is_file() or digest(cache_path) != adaptation[task_id]:
                raise ValueError(f"adaptation cache artifact mismatch: batch {batch} {task_id}")
        decode_tokens = {
            task_id: row.get("decode_tokens_sha256")
            for task_id, row in report_by_task.items()
        }
        jobs = sum(int(report["requested_views"]) for report in reports)
        seconds = sum(float(report["decode_seconds"]) for report in reports)
        record = {
            "decode_batch_size": batch,
            "status": "complete",
            "submission_sha256": submission_hash,
            "identical_to_batch1": submission_hash == baseline_hash,
            "adaptation_state_identical_to_batch1": adaptation == baseline_adaptation,
            "generated_tokens_identical_to_batch1": decode_tokens == baseline_decode_tokens,
            "evaluation_score_identical_to_batch1": score == baseline_score,
            "decode_jobs": jobs,
            "decode_seconds": seconds,
            "decode_jobs_per_second": jobs / seconds,
            "max_decode_peak_allocated_bytes": max(int(report["decode_peak_allocated_bytes"]) for report in reports),
            "independent_score": score,
        }
        records.append(record)
        successful.append(record)
    invariant = [record for record in successful if record["identical_to_batch1"]]
    if not invariant or invariant[0]["decode_batch_size"] != 1:
        raise ValueError("batch-1 baseline is not a verified invariant frontier point")
    selected = max(invariant, key=lambda record: record["decode_batch_size"])
    token_invariant = [record for record in successful if record["generated_tokens_identical_to_batch1"]]
    selected_token_invariant = max(token_invariant, key=lambda record: record["decode_batch_size"])
    score_invariant = [record for record in successful if record["evaluation_score_identical_to_batch1"]]
    if not score_invariant:
        raise ValueError("batch-1 baseline is not a verified evaluation-score frontier point")
    selected_score_invariant = max(score_invariant, key=lambda record: record["decode_batch_size"])
    baseline_speed = next(record["decode_jobs_per_second"] for record in successful if record["decode_batch_size"] == 1)
    verification = {
        "status": "verified_complete",
        "root": str(root),
        "selection_policy": "largest successful decode batch with byte-identical submission to batch 1",
        "selected_decode_batch_size": selected["decode_batch_size"],
        "selected_decode_speedup_vs_batch1": selected["decode_jobs_per_second"] / baseline_speed,
        "largest_generated_token_identical_batch": selected_token_invariant["decode_batch_size"],
        "largest_evaluation_score_identical_batch": selected_score_invariant["decode_batch_size"],
        "evaluation_score_identical_speedup_vs_batch1": selected_score_invariant["decode_jobs_per_second"] / baseline_speed,
        "baseline_independent_score": baseline_score,
        "adaptation_cache_sha256_by_task": baseline_adaptation,
        "baseline_submission_sha256": baseline_hash,
        "id_stop_selection": str(id_stop_selection_path),
        "id_stop_selection_sha256": digest(id_stop_selection_path),
        "selected_prompt_learning_rate": selected_prompt_learning_rate,
        "selected_prompt_steps": selected_prompt_steps,
        "matched_adaptation_keys": list(matched_keys),
        "records": records,
    }
    atomic_json(root / "verification.json", verification)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
