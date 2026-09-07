#!/usr/bin/env python3
"""Generate and host-score fixed SFT-policy rollouts for offline GRPO."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request
from typing import Any

from train_qwen35_9b_arc_grpo import (
    atomic_json,
    canonical_task_hash,
    chat_prefix,
    choose_schedule,
    score_completion,
    sha256,
)


def request_completion(
    *, base_url: str, model: str, prompt: str, max_new_tokens: int,
    temperature: float, top_p: float, seed: int, timeout_seconds: float,
) -> tuple[str, dict[str, Any]]:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stop": ["<|im_end|>"],
    }, separators=(",", ":")).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = json.load(response)
    return payload["choices"][0]["text"], payload.get("usage") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--accepted-corpus", type=Path, required=True)
    parser.add_argument("--forbidden-challenges", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--execution-timeout", type=float, default=10)
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    if set(challenges) != set(solutions):
        raise SystemExit("challenge and solution task IDs differ")
    forbidden_ids: set[str] = set()
    forbidden_hashes: set[str] = set()
    for path in args.forbidden_challenges:
        payload = json.loads(path.read_text())
        forbidden_ids.update(payload)
        forbidden_hashes.update(canonical_task_hash(task) for task in payload.values())
    training_ids = sorted(
        task_id for task_id, task in challenges.items()
        if task_id not in forbidden_ids and canonical_task_hash(task) not in forbidden_hashes
    )
    accepted_ids = {
        json.loads(line)["task_id"]
        for line in args.accepted_corpus.read_text().splitlines() if line.strip()
    }
    schedule = choose_schedule(training_ids, accepted_ids, groups=args.groups, seed=args.seed)
    args.output_dir.mkdir(parents=True)
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    lock = threading.Lock()

    def one(task_position: int, task_id: str, sample: int) -> dict[str, Any]:
        prompt = chat_prefix(challenges[task_id])
        sample_seed = args.seed + task_position * 1009 + sample
        requested = time.perf_counter()
        text, usage = request_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=sample_seed,
            timeout_seconds=args.request_timeout,
        )
        score = score_completion(
            task_id=task_id,
            task=challenges[task_id],
            query_outputs=solutions[task_id],
            text=text,
            timeout_seconds=args.execution_timeout,
        )
        return {
            "group": task_position,
            "sample": sample,
            "task_id": task_id,
            "seed": sample_seed,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "query_labels_in_prompt": False,
            "text": text,
            "usage": usage,
            "score": score,
            "request_seconds": time.perf_counter() - requested,
        }

    futures = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for position, task_id in enumerate(schedule, 1):
            for sample in range(args.group_size):
                futures.append(pool.submit(one, position, task_id, sample))
        for future in as_completed(futures):
            row = future.result()
            with lock:
                rows.append(row)
                ordered = sorted(rows, key=lambda item: (item["group"], item["sample"]))
                with (args.output_dir / "rollouts.partial.jsonl").open("w") as handle:
                    for item in ordered:
                        handle.write(json.dumps(item, separators=(",", ":")) + "\n")
                atomic_json(args.output_dir / "PROGRESS.json", {
                    "status": "running",
                    "samples_complete": len(rows),
                    "samples_planned": len(futures),
                    "groups_with_all_samples": sum(
                        sum(item["task_id"] == task_id for item in rows) == args.group_size
                        for task_id in schedule
                    ),
                    "exact_query_samples": sum(item["score"].get("all_queries_exact") is True for item in rows),
                    "executable_samples": sum(item["score"].get("execution_ok") is True for item in rows),
                    "elapsed_seconds": time.perf_counter() - started,
                })
                print(json.dumps({
                    "event": "rollout_complete",
                    "task_id": row["task_id"],
                    "sample": row["sample"],
                    "reward": row["score"]["reward"],
                    "samples_complete": len(rows),
                    "samples_planned": len(futures),
                    "elapsed_seconds": time.perf_counter() - started,
                }, sort_keys=True), flush=True)

    ordered = sorted(rows, key=lambda item: (item["group"], item["sample"]))
    final_path = args.output_dir / "rollouts.jsonl"
    with final_path.open("w") as handle:
        for item in ordered:
            handle.write(json.dumps(item, separators=(",", ":")) + "\n")
    receipt = {
        "schema": "qwen35-9b-arc-grpo-rollouts-v1",
        "status": "complete",
        "model": args.model,
        "groups": args.groups,
        "group_size": args.group_size,
        "samples": len(ordered),
        "max_new_tokens": args.max_new_tokens,
        "concurrency": args.concurrency,
        "scheduled_task_ids": schedule,
        "exact_query_samples": sum(item["score"].get("all_queries_exact") is True for item in ordered),
        "executable_samples": sum(item["score"].get("execution_ok") is True for item in ordered),
        "nonzero_reward_samples": sum(float(item["score"]["reward"]) > 0 for item in ordered),
        "elapsed_seconds": time.perf_counter() - started,
        "query_labels_visible_to_model": False,
        "forbidden_task_ids": sorted(forbidden_ids),
        "forbidden_exact_content_overlap": [],
        "rollouts_sha256": sha256(final_path),
    }
    atomic_json(args.output_dir / "ROLLOUTS_COMPLETE.json", receipt)
    atomic_json(args.output_dir / "PROGRESS.json", {"status": "complete", **receipt})
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
