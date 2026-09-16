#!/usr/bin/env python3
"""Run a label-free Arcgentica pilot from a frozen challenge subset."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from common import Config, Problem
from solve import attempt_problem


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


async def run(args: argparse.Namespace) -> None:
    challenges = json.loads(args.challenges.read_text())
    ids = list(challenges)
    config = Config(
        model=args.model,
        max_num_agents=args.max_num_agents,
        timeout_s=args.transform_timeout,
        num_attempts=1,
        reasoning_effort=None,
        num_retries=0,
    )
    run_dir = args.output
    run_dir.mkdir(parents=True, exist_ok=True)
    config.save(
        run_dir / "config.json",
        challenge_ids=ids,
        query_labels_deployed=False,
        max_agent_tokens=int(os.environ["ARCGENTICA_MAX_AGENT_TOKENS"]),
        max_round_tokens=int(os.environ["ARCGENTICA_MAX_ROUND_TOKENS"]),
        max_agent_rounds=int(os.environ["ARCGENTICA_MAX_AGENT_ROUNDS"]),
    )
    problems = [
        Problem(
            id=task_id,
            train_in=[pair["input"] for pair in challenges[task_id]["train"]],
            train_out=[pair["output"] for pair in challenges[task_id]["train"]],
            test_in=[pair["input"] for pair in challenges[task_id]["test"]],
        )
        for task_id in ids
    ]
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.time()
    pending = [
        asyncio.create_task(attempt_problem(config, problem, run_dir, semaphore))
        for problem in problems
    ]
    completed: list[dict[str, object]] = []
    for future in asyncio.as_completed(pending):
        attempts, problem = await future
        attempt = attempts[0]
        completed.append(
            {
                "task_id": problem.id,
                "elapsed_seconds": time.time() - started,
                "attempt_seconds": attempt.time_taken,
                "num_agents_used": attempt.num_agents_used,
                "error": attempt.error,
                "training_all_pass": bool(attempt.train_results)
                and all(result.success for result in attempt.train_results),
                "valid_test_outputs": sum(
                    int(result.error is None and result.output not in {"", "[]"})
                    for result in attempt.test_results
                ),
            }
        )
        atomic_json(
            run_dir / "progress.json",
            {
                "started_unix": started,
                "updated_unix": time.time(),
                "task_count": len(problems),
                "completed": completed,
            },
        )
    atomic_json(
        run_dir / "terminal.json",
        {
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": time.time() - started,
            "task_count": len(problems),
            "completed": completed,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="local/qwen38-nvfp4")
    parser.add_argument("--max-num-agents", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--transform-timeout", type=float, default=5.0)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
