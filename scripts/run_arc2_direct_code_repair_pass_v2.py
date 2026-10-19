#!/usr/bin/env python3
"""Run one label-safe, no-thinking repair pass with per-pair outputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from run_arc2_direct_code_screen_v1 import (
    atomic_json,
    exact_outer_fence_strip,
    request_completion,
    score_lane,
    sha256_file,
    sha256_text,
    verify_candidate,
)


SCHEMA_VERSION = "arc2-direct-code-repair-pass-v2"
PROMPT_PREFIX = (
    "Fix or replace the candidate Python solver. The diagnostic shows each visible training "
    "input execution independently, including its expected output, raw actual output when "
    "available, error, and pixel accuracy. Make transform(grid) satisfy every visible training "
    "pair and generalize to the withheld input. Return only the complete corrected Python "
    "source; no explanation or markdown.\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--repair-receipts", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    receipts = [json.loads(line) for line in args.repair_receipts.read_text().splitlines() if line.strip()]
    task_ids = [row["task_id"] for row in receipts]
    if len(task_ids) != len(set(task_ids)) or any(task_id not in challenges for task_id in task_ids):
        raise SystemExit("repair receipt task IDs must be distinct and present")

    prompts: dict[str, str] = {}
    for receipt in receipts:
        task_id = receipt["task_id"]
        prompts[task_id] = (
            PROMPT_PREFIX
            + "TASK_JSON=" + json.dumps(challenges[task_id], separators=(",", ":"))
            + "\nVISIBLE_TRAINING_DIAGNOSTIC=" + json.dumps(receipt["visible_diagnostic"], separators=(",", ":"))
            + "\nCANDIDATE_CODE=\n" + receipt["candidate_code"]
        )
    atomic_json(
        output / "generation_plan.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "generation_started",
            "model": args.model,
            "task_ids": task_ids,
            "challenge_sha256": sha256_file(args.challenges),
            "repair_receipts_sha256": sha256_file(args.repair_receipts),
            "solution_path_not_opened": True,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "prompt_sha256": {task_id: sha256_text(prompts[task_id]) for task_id in task_ids},
            "started_unix": time.time(),
        },
    )

    def run_one(item: tuple[int, str]) -> dict[str, Any]:
        index, task_id = item
        row = request_completion(
            args.base_url, args.model, prompts[task_id], args.seed + index,
            args.max_tokens, args.request_timeout, args.request_retries,
        )
        row.update({"task_id": task_id, "sample_index": 0, "seed": args.seed + index,
                    "prompt_sha256": sha256_text(prompts[task_id])})
        return row

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        attempts = list(pool.map(run_one, enumerate(task_ids)))
    finished = time.time()
    with (output / "generation_attempts.jsonl").open("w") as handle:
        for row in attempts:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps({"attempts": len(attempts), "finished_unix": finished,
                    "wall_seconds": finished - started,
                    "solutions_opened_during_generation": False}, sort_keys=True) + "\n"
    )

    # This is the first label-bearing access in this process.
    solutions = json.loads(args.solutions.read_text())
    verifier_args = [
        "--executor-runtime-manifest", str(args.executor_runtime_manifest),
        "--expected-runtime-manifest-sha256", args.expected_runtime_manifest_sha256,
        "--expected-verifier-sha256", args.expected_verifier_sha256,
        "--expected-sandbox-sha256", args.expected_sandbox_sha256,
        "--timeout", str(args.candidate_timeout), "--memory-mb", str(args.candidate_memory_mb),
    ]
    scored = []
    for row in attempts:
        task_id = row["task_id"]
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(challenge["test"], solutions[task_id], strict=True)
        ]
        raw_code = row["completion"]
        normalized_code, reason = exact_outer_fence_strip(raw_code)
        scored.append(
            {
                **row,
                "raw": {"code_sha256": sha256_text(raw_code), "verification": verify_candidate(
                    args.verifier_python, args.verifier, verifier_args, raw_code, challenge["train"], test)},
                "normalization": {"applied": reason == "outer_fence_removed", "reason": reason,
                                  "normalized_code_sha256": sha256_text(normalized_code)},
                "normalized": {"code_sha256": sha256_text(normalized_code), "verification": verify_candidate(
                    args.verifier_python, args.verifier, verifier_args, normalized_code, challenge["train"], test)},
            }
        )
        print(f"[direct-repair] verified {task_id}", flush=True)
    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in attempts)
    summary = {
        "schema_version": SCHEMA_VERSION, "status": "COMPLETE", "model": args.model,
        "challenge_sha256": sha256_file(args.challenges), "solution_sha256": sha256_file(args.solutions),
        "repair_receipts_sha256": sha256_file(args.repair_receipts), "task_ids": task_ids,
        "attempts": len(scored), "raw": score_lane(scored, "raw", 1),
        "normalized": score_lane(scored, "normalized", 1),
        "generation": {"wall_seconds": finished - started, "completion_tokens": completion_tokens,
                       "completion_tokens_per_second": completion_tokens / (finished - started),
                       "request_errors": 0, "solutions_opened_during_generation": False},
        "label_safety": {"generation_input": "challenge_candidate_visible_per_pair_diagnostic_only",
                         "solutions_opened_after_generation_complete": True,
                         "heldout_outputs_sent_to_model": False,
                         "scoring": "host_side_pinned_executor"},
    }
    atomic_json(output / "summary.json", summary)
    (output / "COMPLETE").write_text(json.dumps({"status": "COMPLETE", "finished_unix": time.time()}, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
