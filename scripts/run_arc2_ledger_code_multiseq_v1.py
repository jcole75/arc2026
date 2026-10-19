#!/usr/bin/env python3
"""Two-stage ARC search: bounded visible hypothesis ledgers, then executable code."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

from run_arc2_direct_code_multiseq_v1 import request_candidates
from run_arc2_direct_code_screen_v1 import (
    atomic_json,
    exact_outer_fence_strip,
    score_lane,
    sha256_file,
    sha256_text,
    verify_candidate,
)


SCHEMA_VERSION = "arc2-ledger-code-multiseq-v1"

LEDGER_PROMPT_PREFIX = (
    "Analyze this ARC-AGI-2 task quickly. Use every training pair and commit to the "
    "simplest rule that explains all of them. Output exactly one compact JSON object with "
    "these string fields: color_roles, output_constructor, shared_invariant, "
    "rejected_alternative, implementation_plan. Keep the whole object under 220 words. "
    "Do not write code, prose outside JSON, or discuss the test answer.\nTASK_JSON="
)

TEST_REGIME_LEDGER_PROMPT_PREFIX = (
    "Analyze this ARC-AGI-2 task quickly. Use every training pair and commit to the "
    "simplest rule that explains all of them. Use visible test inputs only to detect "
    "ambiguity: compare object counts, topology, orientation, sizes, and layout, and reject "
    "a rule if its training agreement depends on an accidental arrangement that changes in "
    "the test regime. Do not invent or claim test outputs. Output exactly one compact JSON "
    "object with these string fields: color_roles, output_constructor, shared_invariant, "
    "rejected_alternative, test_regime_check, implementation_plan. Keep the whole object "
    "under 240 words. Do not write code or prose outside JSON.\nTASK_JSON="
)

CODE_PROMPT_PREFIX = (
    "Write a complete deterministic Python solver for this ARC-AGI-2 task, using the "
    "candidate ledger below as a hypothesis and correcting it silently if any training pair "
    "contradicts it. Define transform(grid); the same transform must handle every test input "
    "independently. grid is a 2D NumPy int8 array; convert it with grid = grid.tolist() when "
    "using list operations. Return a 2D NumPy array or rectangular nested lists containing "
    "Python integers 0 through 9. Do not use task IDs, test indices, file or network access, "
    "complete-grid lookup tables, comments, docstrings, prose, markdown fences, or unfinished "
    "analysis. Your first non-whitespace token must be import, from, or def. Finish the "
    "function before the token limit.\n"
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--task-concurrency", type=int, default=8)
    parser.add_argument("--code-concurrency", type=int, default=32)
    parser.add_argument("--ledger-max-tokens", type=int, default=384)
    parser.add_argument("--code-max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--request-timeout", type=float, default=1200)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    parser.add_argument(
        "--ledger-prompt-mode", choices=("basic", "test-regime"), default="basic"
    )
    args = parser.parse_args()

    task_ids = [value for value in args.task_ids.split(",") if value]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise SystemExit("task IDs must be distinct and nonempty")
    if args.samples_per_task < 2 or args.task_concurrency < 1 or args.code_concurrency < 1:
        raise SystemExit("invalid sampling settings")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    if any(task_id not in challenges for task_id in task_ids):
        raise SystemExit("task ID missing from challenges")

    task_json = {
        task_id: json.dumps(challenges[task_id], separators=(",", ":")) for task_id in task_ids
    }
    ledger_prompt_prefix = (
        TEST_REGIME_LEDGER_PROMPT_PREFIX
        if args.ledger_prompt_mode == "test-regime" else LEDGER_PROMPT_PREFIX
    )
    ledger_prompts = {
        task_id: ledger_prompt_prefix + task_json[task_id] for task_id in task_ids
    }
    atomic_json(output / "generation_plan.json", {
        "schema_version": SCHEMA_VERSION,
        "status": "generation_started",
        "model": args.model,
        "task_ids": task_ids,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_path_not_opened": True,
        "samples_per_task": args.samples_per_task,
        "task_concurrency": args.task_concurrency,
        "code_concurrency": args.code_concurrency,
        "ledger_max_tokens": args.ledger_max_tokens,
        "code_max_tokens": args.code_max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "enable_thinking": False,
        "ledger_prompt_mode": args.ledger_prompt_mode,
        "ledger_prompt_prefix": ledger_prompt_prefix,
        "code_prompt_prefix": CODE_PROMPT_PREFIX,
        "started_unix": time.time(),
    })

    def generate_ledgers(item: tuple[int, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        task_index, task_id = item
        response = request_candidates(
            args.base_url, args.model, ledger_prompts[task_id], args.seed + task_index,
            args.samples_per_task, args.ledger_max_tokens, args.temperature, args.top_p,
            False, 0, "low", args.request_timeout, args.request_retries,
        )
        choices = response.pop("choices")
        rows = []
        for sample_index, choice in enumerate(choices):
            message = choice.get("message") or {}
            ledger = str(message.get("content") or "").strip()
            try:
                parsed = json.loads(ledger)
                valid_json = isinstance(parsed, dict)
            except json.JSONDecodeError:
                valid_json = False
            rows.append({
                "task_id": task_id,
                "sample_index": sample_index,
                "seed": args.seed + task_index,
                "ledger": ledger,
                "ledger_sha256": sha256_text(ledger),
                "valid_json": valid_json,
                "finish_reason": choice.get("finish_reason"),
                "request_seconds": response.get("request_seconds"),
            })
        response.update({"task_id": task_id, "seed": args.seed + task_index})
        return response, rows

    ledger_started = time.time()
    with ThreadPoolExecutor(max_workers=args.task_concurrency) as pool:
        ledger_groups = list(pool.map(generate_ledgers, enumerate(task_ids)))
    ledger_finished = time.time()
    ledger_responses = [group[0] for group in ledger_groups]
    ledgers = [row for group in ledger_groups for row in group[1]]
    write_jsonl(output / "ledger_response_groups.jsonl", ledger_responses)
    write_jsonl(output / "ledgers.jsonl", ledgers)
    atomic_json(output / "LEDGERS_COMPLETE", {
        "ledgers": len(ledgers), "finished_unix": ledger_finished,
        "wall_seconds": ledger_finished - ledger_started,
        "solutions_opened_during_generation": False,
    })

    def generate_code(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        task_id = row["task_id"]
        prompt = (
            CODE_PROMPT_PREFIX + "CANDIDATE_LEDGER=" + row["ledger"] +
            "\nTASK_JSON=" + task_json[task_id]
        )
        response = request_candidates(
            args.base_url, args.model, prompt,
            args.seed + 1000 + task_ids.index(task_id) * args.samples_per_task + row["sample_index"],
            1, args.code_max_tokens, args.temperature, args.top_p,
            False, 0, "low", args.request_timeout, args.request_retries,
        )
        choice = response.pop("choices")[0]
        message = choice.get("message") or {}
        completion = str(message.get("content") or "").strip()
        attempt = {
            **row,
            "completion": completion,
            "completion_sha256": sha256_text(completion),
            "code_finish_reason": choice.get("finish_reason"),
            "code_request_seconds": response.get("request_seconds"),
            "prompt_sha256": sha256_text(prompt),
        }
        response.update({"task_id": task_id, "sample_index": row["sample_index"]})
        return response, attempt

    code_started = time.time()
    with ThreadPoolExecutor(max_workers=args.code_concurrency) as pool:
        code_groups = list(pool.map(generate_code, ledgers))
    code_finished = time.time()
    code_responses = [group[0] for group in code_groups]
    attempts = [group[1] for group in code_groups]
    write_jsonl(output / "code_response_groups.jsonl", code_responses)
    write_jsonl(output / "generation_attempts.jsonl", attempts)
    atomic_json(output / "GENERATION_COMPLETE", {
        "attempts": len(attempts), "finished_unix": code_finished,
        "ledger_wall_seconds": ledger_finished - ledger_started,
        "code_wall_seconds": code_finished - code_started,
        "total_wall_seconds": code_finished - ledger_started,
        "solutions_opened_during_generation": False,
    })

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
        scored.append({
            **row,
            "raw": {"code_sha256": sha256_text(raw_code), "verification": verify_candidate(
                args.verifier_python, args.verifier, verifier_args, raw_code, challenge["train"], test)},
            "normalization": {"applied": reason == "outer_fence_removed", "reason": reason,
                              "normalized_code_sha256": sha256_text(normalized_code)},
            "normalized": {"code_sha256": sha256_text(normalized_code), "verification": verify_candidate(
                args.verifier_python, args.verifier, verifier_args, normalized_code, challenge["train"], test)},
        })
        with (output / "scored_progress.jsonl").open("a") as progress:
            progress.write(json.dumps({**scored[-1], "scored_unix": time.time()}, separators=(",", ":")) + "\n")
    write_jsonl(output / "scored_attempts.jsonl", scored)

    ledger_completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in ledger_responses)
    code_completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in code_responses)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "model": args.model,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "task_ids": task_ids,
        "samples_per_task": args.samples_per_task,
        "attempts": len(scored),
        "valid_json_ledgers": sum(bool(row["valid_json"]) for row in ledgers),
        "raw": score_lane(scored, "raw", args.samples_per_task),
        "normalized": score_lane(scored, "normalized", args.samples_per_task),
        "generation": {
            "wall_seconds": code_finished - ledger_started,
            "ledger_wall_seconds": ledger_finished - ledger_started,
            "code_wall_seconds": code_finished - code_started,
            "request_count": len(ledger_responses) + len(code_responses),
            "ledger_completion_tokens": ledger_completion_tokens,
            "code_completion_tokens": code_completion_tokens,
            "completion_tokens": ledger_completion_tokens + code_completion_tokens,
            "solutions_opened_during_generation": False,
        },
        "label_safety": {
            "generation_input": "challenge_and_generated_ledger_only",
            "solutions_opened_after_generation_complete": True,
            "heldout_outputs_sent_to_model": False,
            "scoring": "host_side_pinned_executor",
        },
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "COMPLETE", {"status": "COMPLETE", "finished_unix": time.time()})
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
