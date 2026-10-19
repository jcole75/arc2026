#!/usr/bin/env python3
"""Score already-durable multisequence generations without regenerating them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from run_arc2_direct_code_screen_v1 import (
    atomic_json,
    exact_outer_fence_strip,
    score_lane,
    sha256_file,
    sha256_text,
    verify_candidate,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()

    root = args.root.resolve()
    search = root / "search"
    if not (search / "GENERATION_COMPLETE").exists():
        raise SystemExit("generation is not durably complete")
    if (search / "scored_attempts.jsonl").exists() or (search / "summary.json").exists():
        raise SystemExit("refusing to overwrite completed scoring artifacts")

    challenges = json.loads((root / "challenges.json").read_text())
    solutions = json.loads((root / "solutions.json").read_text())
    plan = json.loads((search / "generation_plan.json").read_text())
    responses = load_jsonl(search / "response_groups.jsonl")
    attempts = load_jsonl(search / "generation_attempts.jsonl")
    verifier = root / "code/verify_arc2_direct_candidate_v1.py"
    verifier_args = [
        "--executor-runtime-manifest", str(args.executor_runtime_manifest),
        "--expected-runtime-manifest-sha256", args.expected_runtime_manifest_sha256,
        "--expected-verifier-sha256", args.expected_verifier_sha256,
        "--expected-sandbox-sha256", args.expected_sandbox_sha256,
        "--timeout", str(args.candidate_timeout),
        "--memory-mb", str(args.candidate_memory_mb),
    ]
    progress = search / "scored_progress.jsonl"
    scored: list[dict] = []
    for row in attempts:
        task_id = row["task_id"]
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(challenge["test"], solutions[task_id], strict=True)
        ]
        raw_code = row["completion"]
        normalized_code, reason = exact_outer_fence_strip(raw_code)
        result = {
            **row,
            "raw": {
                "code_sha256": sha256_text(raw_code),
                "verification": verify_candidate(
                    args.verifier_python, verifier, verifier_args, raw_code,
                    challenge["train"], test,
                ),
            },
            "normalization": {
                "applied": reason == "outer_fence_removed",
                "reason": reason,
                "normalized_code_sha256": sha256_text(normalized_code),
            },
            "normalized": {
                "code_sha256": sha256_text(normalized_code),
                "verification": verify_candidate(
                    args.verifier_python, verifier, verifier_args, normalized_code,
                    challenge["train"], test,
                ),
            },
        }
        scored.append(result)
        with progress.open("a") as handle:
            handle.write(json.dumps({**result, "scored_unix": time.time()}, separators=(",", ":")) + "\n")
        print(f"[saved-score] verified {task_id} sample={row['sample_index']}", flush=True)

    with (search / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    generation = json.loads((search / "GENERATION_COMPLETE").read_text())
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in responses)
    prompt_tokens = sum(int((row.get("usage") or {}).get("prompt_tokens") or 0) for row in responses)
    summary = {
        "schema_version": "arc2-direct-code-multiseq-v1-recovered-score",
        "status": "COMPLETE",
        "model": plan["model"],
        "challenge_sha256": sha256_file(root / "challenges.json"),
        "solution_sha256": sha256_file(root / "solutions.json"),
        "task_ids": plan["task_ids"],
        "samples_per_task": plan["samples_per_task"],
        "attempts": len(scored),
        "raw": score_lane(scored, "raw", plan["samples_per_task"]),
        "normalized": score_lane(scored, "normalized", plan["samples_per_task"]),
        "generation": {
            "wall_seconds": generation["wall_seconds"],
            "request_count": len(responses),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "completion_tokens_per_second": completion_tokens / generation["wall_seconds"],
            "solutions_opened_during_generation": False,
        },
        "label_safety": {
            "generation_input": "challenge_only",
            "solutions_opened_after_generation_complete": True,
            "heldout_outputs_sent_to_model": False,
            "scoring": "host_side_pinned_executor_recovered_after_missing_dependency",
        },
    }
    atomic_json(search / "summary.json", summary)
    (search / "COMPLETE").write_text(json.dumps({"status": "COMPLETE", "finished_unix": time.time()}) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
