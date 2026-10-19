#!/usr/bin/env python3
"""Run one reasoning-enabled repair on each selected multisequence near-miss."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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


SCHEMA_VERSION = "arc2-reasoning-repair-selected-v1"
PROMPT_PREFIX = (
    "Repair or replace the candidate ARC solver. Think carefully about the transformation and the "
    "concrete verifier diagnostics on all original training pairs. Infer a general rule; do not "
    "memorize complete examples or use task identifiers. Define deterministic transform(grid). "
    "grid is a 2D NumPy int8 array. For list-based code, begin with grid = grid.tolist(). "
    "Return a 2D NumPy array or a rectangular list of lists of Python int values 0 through 9. "
    "In the "
    "final answer return only the complete corrected Python source, with no markdown or explanation.\n"
)

EXECUTABLE_ONLY_REPAIR_PREFIX = (
    "Return a complete corrected Python solver for this ARC task. Use the candidate and concrete "
    "verifier diagnostics for every original training pair to fix the simplest general rule. "
    "Define deterministic transform(grid). grid is a 2D NumPy int8 array; convert it with "
    "grid = grid.tolist() for list operations. Return a NumPy array or rectangular nested lists "
    "of Python integers 0 through 9. Do not output comments, docstrings, prose, markdown fences, "
    "or analysis. The first token must be import, from, or def, and the function must be complete.\n"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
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
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--no-thinking", action="store_true", help="Single direct-code repair; no reasoning finalization pass")
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--request-timeout", type=float, default=1800)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()
    prompt_prefix = EXECUTABLE_ONLY_REPAIR_PREFIX if args.no_thinking else PROMPT_PREFIX
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    selection = json.loads(args.selection.read_text())
    selected = []
    for row in selection["selections"]:
        candidate = row.get("selected")
        if candidate is None:
            continue
        original = candidate["original_summary"]
        if int(original.get("contract_exact_count", -1)) >= int(original["pair_count"]):
            continue
        selected.append(candidate)
    prompts = {}
    for candidate in selected:
        task_id = candidate["task_id"]
        feedback = {
            "original": candidate["original_diagnostic"],
        }
        prompts[task_id] = (
            prompt_prefix
            + "TASK_JSON=" + json.dumps(challenges[task_id], separators=(",", ":"))
            + "\nSTARTING_CANDIDATE=\n" + candidate["candidate_code"]
            + "\nVISIBLE_VERIFIER_FEEDBACK=" + json.dumps(feedback, separators=(",", ":"))
        )
    atomic_json(
        output / "generation_plan.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "generation_started",
            "model": args.model,
            "task_ids": [row["task_id"] for row in selected],
            "challenge_sha256": sha256_file(args.challenges),
            "selection_sha256": sha256_file(args.selection),
            "solution_path_not_opened": True,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "enable_thinking": not args.no_thinking,
            "prompt_prefix": prompt_prefix,
            "length_finalization": None if args.no_thinking else {"enable_thinking": False, "max_tokens": 4096},
            "repair_feedback_policy": "original_training_pairs_only; unproven D4 equivariance excluded",
            "prompts": prompts,
            "prompt_sha256": {task: sha256_text(prompt) for task, prompt in prompts.items()},
            "started_unix": time.time(),
        },
    )

    def run_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        index, candidate = item
        task_id = candidate["task_id"]
        row = request_completion(
            args.base_url, args.model, prompts[task_id], args.seed + index,
            args.max_tokens, args.request_timeout, args.request_retries, not args.no_thinking,
        )
        if row.get("finish_reason") == "length" and not args.no_thinking:
            reasoning_attempt = dict(row)
            final_prompt = (
                "Write the complete executable solver now from the task and draft analysis below. "
                "Return only Python source defining transform(grid), with no analysis or markdown. "
                "grid is a NumPy int8 array; convert with grid.tolist() if using list operations. "
                "Return a NumPy array or nested lists of Python integers.\n"
                + prompts[task_id] + "\nDRAFT_ANALYSIS=\n" + row["completion"]
            )
            row = request_completion(
                args.base_url, args.model, final_prompt, args.seed + index + 10000,
                4096, args.request_timeout, args.request_retries, False,
            )
            final_usage = dict(row.get("usage") or {})
            row["usage"] = {
                key: int(final_usage.get(key) or 0) + int((reasoning_attempt.get("usage") or {}).get(key) or 0)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
            row["reasoning_attempt"] = reasoning_attempt
            row["finalization_usage"] = final_usage
            row["finalization_prompt"] = final_prompt
            row["finalization_prompt_sha256"] = sha256_text(final_prompt)
            row["finalization_trigger"] = "reasoning_length_limit"
        row.update(
            {
                "task_id": task_id,
                "sample_index": 0,
                "seed": args.seed + index,
                "source_sample_index": candidate["sample_index"],
                "source_code_sha256": candidate["candidate_code_sha256"],
                "prompt_sha256": sha256_text(prompts[task_id]),
            }
        )
        return row

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        attempts = list(pool.map(run_one, enumerate(selected)))
    finished = time.time()
    with (output / "generation_attempts.jsonl").open("w") as handle:
        for row in attempts:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps(
            {"attempts": len(attempts), "finished_unix": finished,
             "wall_seconds": finished - started, "solutions_opened_during_generation": False},
            sort_keys=True,
        ) + "\n"
    )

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
        with (output / "scored_progress.jsonl").open("a") as progress:
            progress.write(json.dumps({**scored[-1], "scored_unix": time.time()}, separators=(",", ":")) + "\n")
        print(f"[reasoning-repair] verified {task_id}", flush=True)
    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in attempts)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "selection_sha256": sha256_file(args.selection),
        "selected_tasks": len(selected),
        "attempts": len(scored),
        "raw": score_lane(scored, "raw", 1) if scored else None,
        "normalized": score_lane(scored, "normalized", 1) if scored else None,
        "generation": {
            "wall_seconds": finished - started,
            "completion_tokens": completion_tokens,
            "solutions_opened_during_generation": False,
        },
        "label_safety": {
            "generation_input": "challenge_selected_candidate_visible_diagnostics_only",
            "heldout_outputs_sent_to_model": False,
            "solutions_opened_after_generation_complete": True,
        },
    }
    atomic_json(output / "summary.json", summary)
    (output / "COMPLETE").write_text(json.dumps({"status": "COMPLETE", "finished_unix": time.time()}) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
