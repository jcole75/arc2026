#!/usr/bin/env python3
"""Generate N direct-code candidates per ARC task in one sampled API request."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

from run_arc2_direct_code_screen_v1 import (
    PROMPT_PREFIX,
    atomic_json,
    exact_outer_fence_strip,
    score_lane,
    sha256_file,
    sha256_text,
    verify_candidate,
)


SCHEMA_VERSION = "arc2-direct-code-multiseq-v1"

EXECUTABLE_ONLY_PROMPT_PREFIX = (
    "Write a complete deterministic Python solver for this ARC-AGI-2 task. "
    "Define transform(grid) and infer one general rule from every training pair. "
    "The same transform must handle every test input independently. grid is a 2D "
    "NumPy int8 array; convert it with grid = grid.tolist() when using list operations. "
    "Return a 2D NumPy array or rectangular nested lists containing Python integers 0 "
    "through 9. Do not use task IDs, test indices, file or network access, complete-grid "
    "lookup tables, comments, docstrings, prose, markdown fences, or unfinished analysis. "
    "Your first non-whitespace token must be import, from, or def. Spend the response on "
    "a concise executable solution and finish the function before the token limit.\nTASK_JSON="
)

LOW_REASONING_PROMPT_PREFIX = (
    "You have a short private planning budget. Quickly identify the output constructor and "
    "the simplest relational rule that explains every training pair. Reject a hypothesis as "
    "soon as one training pair contradicts it; do not explore long lists of possibilities. "
    "Commit to the best-supported rule early and reserve most of the response for complete "
    "executable code. Write a deterministic Python solver defining transform(grid). grid is a "
    "2D NumPy int8 array; convert it with grid = grid.tolist() when using list operations. "
    "Return a 2D NumPy array or rectangular nested lists containing Python integers 0 through "
    "9. Do not use task IDs, test indices, file or network access, complete-grid lookup tables, "
    "comments, docstrings, prose, markdown fences, or unfinished analysis in the final answer. "
    "The first final-answer token must be import, from, or def.\nTASK_JSON="
)


def request_candidates(
    base_url: str,
    model: str,
    prompt: str,
    seed: int,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    thinking_budget: int,
    reasoning_effort: str,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": n,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if thinking_budget > 0:
        payload.update({
            "thinking_token_budget": thinking_budget,
            "reasoning_budget": thinking_budget,
            "reasoning_budget_tokens": thinking_budget,
            "reasoning_effort": reasoning_effort,
        })
    body = json.dumps(payload, separators=(",", ":")).encode()
    last_error = ""
    for attempt in range(retries + 1):
        started = time.time()
        request = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read())
            finished = time.time()
            choices = result.get("choices") or []
            if len(choices) != n:
                raise ValueError(f"expected {n} choices, received {len(choices)}")
            return {
                "response_id": result.get("id"),
                "response_model": result.get("model"),
                "usage": result.get("usage") or {},
                "request_attempts": attempt + 1,
                "request_started_unix": started,
                "request_finished_unix": finished,
                "request_seconds": finished - started,
                "choices": choices,
            }
        except (OSError, KeyError, ValueError, urllib.error.HTTPError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            if attempt < retries:
                time.sleep(min(2**attempt, 4))
    raise RuntimeError(f"request failed after {retries + 1} attempts: {last_error}")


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
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--prompt-mode", choices=("baseline", "executable-only", "low-reasoning"), default="baseline"
    )
    parser.add_argument("--thinking-budget", type=int, default=0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "xhigh"), default="low")
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--request-timeout", type=float, default=1200)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    args = parser.parse_args()

    task_ids = [value for value in args.task_ids.split(",") if value]
    if len(task_ids) != len(set(task_ids)) or not task_ids:
        raise SystemExit("task IDs must be distinct and nonempty")
    if (args.samples_per_task < 2 or args.concurrency < 1 or args.temperature <= 0
            or args.thinking_budget < 0):
        raise SystemExit("invalid sampling settings")
    if args.prompt_mode == "low-reasoning" and not args.enable_thinking:
        raise SystemExit("low-reasoning prompt requires --enable-thinking")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    if any(task_id not in challenges for task_id in task_ids):
        raise SystemExit("task ID missing from challenges")
    prompt_prefix = {
        "baseline": PROMPT_PREFIX,
        "executable-only": EXECUTABLE_ONLY_PROMPT_PREFIX,
        "low-reasoning": LOW_REASONING_PROMPT_PREFIX,
    }[args.prompt_mode]
    prompts = {
        task_id: prompt_prefix + json.dumps(challenges[task_id], separators=(",", ":"))
        for task_id in task_ids
    }
    atomic_json(
        output / "generation_plan.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "generation_started",
            "model": args.model,
            "task_ids": task_ids,
            "challenge_sha256": sha256_file(args.challenges),
            "solution_path_not_opened": True,
            "samples_per_task": args.samples_per_task,
            "concurrency": args.concurrency,
            "max_concurrent_sequences": args.samples_per_task * args.concurrency,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "enable_thinking": False,
            "prompt_mode": args.prompt_mode,
            "prompt_prefix": prompt_prefix,
            "thinking_budget": args.thinking_budget,
            "enable_thinking": args.enable_thinking,
            "reasoning_effort": args.reasoning_effort if args.thinking_budget > 0 else None,
            "prompt_sha256": {task: sha256_text(prompt) for task, prompt in prompts.items()},
            "started_unix": time.time(),
        },
    )

    def run_one(item: tuple[int, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        task_index, task_id = item
        response = request_candidates(
            args.base_url, args.model, prompts[task_id], args.seed + task_index,
            args.samples_per_task, args.max_tokens, args.temperature, args.top_p,
            args.enable_thinking,
            args.thinking_budget, args.reasoning_effort,
            args.request_timeout, args.request_retries,
        )
        rows = []
        for sample_index, choice in enumerate(response.pop("choices")):
            message = choice.get("message") or {}
            completion = str(message.get("content") or "").strip()
            rows.append(
                {
                    "task_id": task_id,
                    "sample_index": sample_index,
                    "seed": args.seed + task_index,
                    "choice_index": choice.get("index", sample_index),
                    "completion": completion,
                    "completion_sha256": sha256_text(completion),
                    "finish_reason": choice.get("finish_reason"),
                    "reasoning_chars": len(str(message.get("reasoning_content") or "")),
                    "prompt_sha256": sha256_text(prompts[task_id]),
                    "response_id": response.get("response_id"),
                    "request_seconds": response.get("request_seconds"),
                }
            )
        response["task_id"] = task_id
        response["seed"] = args.seed + task_index
        return response, rows

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        groups = list(pool.map(run_one, enumerate(task_ids)))
    finished = time.time()
    responses = [group[0] for group in groups]
    attempts = [row for group in groups for row in group[1]]
    with (output / "response_groups.jsonl").open("w") as handle:
        for row in responses:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (output / "generation_attempts.jsonl").open("w") as handle:
        for row in attempts:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps(
            {"attempts": len(attempts), "requests": len(responses), "finished_unix": finished,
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
        print(f"[multiseq] verified {task_id} sample={row['sample_index']}", flush=True)
    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in responses)
    prompt_tokens = sum(int((row.get("usage") or {}).get("prompt_tokens") or 0) for row in responses)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "model": args.model,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "task_ids": task_ids,
        "samples_per_task": args.samples_per_task,
        "attempts": len(scored),
        "raw": score_lane(scored, "raw", args.samples_per_task),
        "normalized": score_lane(scored, "normalized", args.samples_per_task),
        "generation": {
            "wall_seconds": finished - started,
            "request_count": len(responses),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "completion_tokens_per_second": completion_tokens / (finished - started),
            "solutions_opened_during_generation": False,
        },
        "label_safety": {
            "generation_input": "challenge_only",
            "solutions_opened_after_generation_complete": True,
            "heldout_outputs_sent_to_model": False,
            "scoring": "host_side_pinned_executor",
        },
    }
    atomic_json(output / "summary.json", summary)
    (output / "COMPLETE").write_text(json.dumps({"status": "COMPLETE", "finished_unix": time.time()}) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
