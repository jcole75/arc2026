#!/usr/bin/env python3
"""Generate ARC direct-code candidates without accepting or opening solution labels."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

from run_arc2_direct_code_screen_v1 import (
    PROMPT_PREFIX,
    SCHEMA_VERSION,
    atomic_json,
    request_completion,
    sha256_file,
    sha256_text,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=7936)
    parser.add_argument("--seed", type=int, default=20263901)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--request-retries", type=int, default=2)
    args = parser.parse_args()

    task_ids = [value for value in args.task_ids.split(",") if value]
    if len(task_ids) != len(set(task_ids)) or not task_ids:
        raise SystemExit("task IDs must be distinct and nonempty")
    if args.samples_per_task < 1 or args.concurrency < 1:
        raise SystemExit("invalid sampling settings")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    if sorted(task_ids) != sorted(set(task_ids) & set(challenges)):
        raise SystemExit("task ID missing from challenges")

    prompts = {
        task_id: PROMPT_PREFIX
        + json.dumps(challenges[task_id], separators=(",", ":"))
        for task_id in task_ids
    }
    generation_plan = {
        "schema_version": SCHEMA_VERSION,
        "generation_runner_schema": "arc2-direct-code-generation-only-v1",
        "status": "generation_started",
        "model": args.model,
        "task_ids": task_ids,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_path_not_opened": True,
        "solution_path_argument_supported": False,
        "samples_per_task": args.samples_per_task,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "enable_thinking": False,
        "seed": args.seed,
        "prompt_sha256": {
            task_id: sha256_text(prompts[task_id]) for task_id in task_ids
        },
        "started_unix": time.time(),
    }
    atomic_json(output / "generation_plan.json", generation_plan)

    attempts: list[dict[str, Any]] = []
    generation_started = time.time()
    for sample_index in range(args.samples_per_task):

        def run_one(
            item: tuple[int, str], round_index: int = sample_index
        ) -> dict[str, Any]:
            task_index, task_id = item
            seed = args.seed + round_index * 1000 + task_index
            request = request_completion(
                args.base_url,
                args.model,
                prompts[task_id],
                seed,
                args.max_tokens,
                args.request_timeout,
                args.request_retries,
            )
            request.update(
                {
                    "task_id": task_id,
                    "sample_index": round_index,
                    "seed": seed,
                    "prompt_sha256": sha256_text(prompts[task_id]),
                }
            )
            return request

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            round_rows = list(pool.map(run_one, enumerate(task_ids)))
        attempts.extend(round_rows)
        with (output / "generation_attempts.jsonl").open("a") as handle:
            for row in round_rows:
                handle.write(
                    json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n"
                )
        atomic_json(
            output / "generation_progress.json",
            {
                "status": "running",
                "sample_index_complete": sample_index,
                "attempts": len(attempts),
                "expected_attempts": len(task_ids) * args.samples_per_task,
                "wall_seconds": time.time() - generation_started,
            },
        )
        print(f"[direct-generation] sample={sample_index} complete", flush=True)

    generation_finished = time.time()
    expected_attempts = len(task_ids) * args.samples_per_task
    if len(attempts) != expected_attempts:
        raise RuntimeError("attempt count drift")
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps(
            {
                "attempts": len(attempts),
                "finished_unix": generation_finished,
                "wall_seconds": generation_finished - generation_started,
                "solutions_opened_during_generation": False,
                "solution_path_argument_supported": False,
                "generation_attempts_sha256": sha256_file(
                    output / "generation_attempts.jsonl"
                ),
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "event": "generation_complete",
                "attempts": len(attempts),
                "wall_seconds": generation_finished - generation_started,
                "completion_tokens": sum(
                    int((row.get("usage") or {}).get("completion_tokens") or 0)
                    for row in attempts
                ),
                "solutions_opened": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
