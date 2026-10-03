#!/usr/bin/env python3
"""Run a label-safe, K-sample direct-code ARC-2 screen against a chat API.

Generation consumes challenges only. The solution file is opened strictly after
every model response has been durably written, then an isolated pinned executor
scores raw and exact outer-fence-normalized code on the host.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request


SCHEMA_VERSION = "arc2-direct-code-screen-v1"
OPEN_FENCE = re.compile(r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n")
CLOSE_FENCE = re.compile(r"```[ \t]*(?:\r?\n)?")
PROMPT_PREFIX = (
    "Write a complete deterministic Python solver for this ARC-AGI-2 task. "
    "Define transform(grid) and infer one general rule from the training pairs. "
    "The same transform must handle every test input independently. Do not use "
    "task IDs, test indices, file access, network access, or lookup tables over "
    "complete examples. grid is a 2D NumPy int8 array; for list-based code, begin with "
    "grid = grid.tolist(). Return a 2D NumPy array or a rectangular list of lists of "
    "Python int values 0 through 9. Return only raw Python source code.\nTASK_JSON="
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def exact_outer_fence_strip(content: str) -> tuple[str, str]:
    lines = content.splitlines(keepends=True)
    if len(lines) < 3:
        return content, "unfenced"
    if OPEN_FENCE.fullmatch(lines[0]) and CLOSE_FENCE.fullmatch(lines[-1]):
        return "".join(lines[1:-1]), "outer_fence_removed"
    if content.startswith("```"):
        return content, "fence_not_exactly_recoverable"
    return content, "unfenced"


def request_completion(
    base_url: str,
    model: str,
    prompt: str,
    seed: int,
    max_tokens: int,
    timeout: float,
    retries: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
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
            choice = result["choices"][0]
            message = choice.get("message") or {}
            content = str(message.get("content") or "").strip()
            return {
                "completion": content,
                "completion_sha256": sha256_text(content),
                "finish_reason": choice.get("finish_reason"),
                "usage": result.get("usage") or {},
                "response_id": result.get("id"),
                "response_model": result.get("model"),
                "request_attempts": attempt + 1,
                "request_started_unix": started,
                "request_finished_unix": finished,
                "request_seconds": finished - started,
                "reasoning_chars": len(str(message.get("reasoning_content") or "")),
            }
        except (OSError, KeyError, ValueError, urllib.error.HTTPError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            if attempt < retries:
                time.sleep(min(2**attempt, 4))
    raise RuntimeError(f"request failed after {retries + 1} attempts: {last_error}")


def verify_candidate(
    verifier_python: Path,
    verifier: Path,
    verifier_args: list[str],
    code: str,
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(verifier_python), str(verifier), *verifier_args],
        input=json.dumps({"code": code, "train": train, "test": test}),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"verifier failed rc={completed.returncode}: {completed.stdout} {completed.stderr}"
        )
    result = json.loads(completed.stdout)
    if result.get("infrastructure_error"):
        raise RuntimeError(f"verifier infrastructure error: {result['infrastructure_error']}")
    return result


def score_lane(rows: list[dict[str, Any]], lane: str, samples: int) -> dict[str, Any]:
    tasks = sorted({str(row["task_id"]) for row in rows})
    verifications = [row[lane]["verification"] for row in rows]
    result: dict[str, Any] = {
        "tasks": len(tasks),
        "attempts": len(rows),
        "rates": {
            "syntax_ok": sum(bool(v["syntax_ok"]) for v in verifications) / len(rows),
            "contract_ok": sum(bool(v["contract_ok"]) for v in verifications)
            / len(rows),
            "demo_exact": sum(bool(v["demo_exact"]) for v in verifications)
            / len(rows),
            "fully_solved": sum(bool(v["solved"]) for v in verifications) / len(rows),
        },
        "solve_at_k": {},
    }
    for k in range(1, samples + 1):
        official_points = 0.0
        exact_tasks = 0
        query_hits = 0
        query_total = 0
        demo_fit_tasks = 0
        for task_id in tasks:
            task_rows = sorted(
                (row for row in rows if row["task_id"] == task_id),
                key=lambda row: int(row["sample_index"]),
            )[:k]
            verifications = [row[lane]["verification"] for row in task_rows]
            query_count = len(verifications[0]["test_query_exact"])
            query_exact = [
                any(bool(verification["test_query_exact"][index]) for verification in verifications)
                for index in range(query_count)
            ]
            hits = sum(query_exact)
            query_hits += hits
            query_total += query_count
            official_points += hits / query_count
            exact_tasks += int(hits == query_count)
            demo_fit_tasks += int(any(bool(v["demo_exact"]) for v in verifications))
        result["solve_at_k"][str(k)] = {
            "official_task_macro_points": official_points,
            "exact_tasks": exact_tasks,
            "query_hits": query_hits,
            "query_total": query_total,
            "demo_fit_tasks": demo_fit_tasks,
        }
    return result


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
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=7936)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--request-retries", type=int, default=2)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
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

    prompts: dict[str, str] = {}
    for task_id in task_ids:
        challenge = challenges[task_id]
        prompt = PROMPT_PREFIX + json.dumps(challenge, separators=(",", ":"))
        prompts[task_id] = prompt
    generation_plan = {
        "schema_version": SCHEMA_VERSION,
        "status": "generation_started",
        "model": args.model,
        "task_ids": task_ids,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_path_not_opened": True,
        "samples_per_task": args.samples_per_task,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "enable_thinking": args.enable_thinking,
        "prompt_sha256": {task_id: sha256_text(prompts[task_id]) for task_id in task_ids},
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
            request = request_completion(
                args.base_url,
                args.model,
                prompts[task_id],
                args.seed + round_index * 1000 + task_index,
                args.max_tokens,
                args.request_timeout,
                args.request_retries,
                args.enable_thinking,
            )
            request.update(
                {
                    "task_id": task_id,
                    "sample_index": round_index,
                    "seed": args.seed + round_index * 1000 + task_index,
                    "prompt_sha256": sha256_text(prompts[task_id]),
                }
            )
            return request

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            round_rows = list(pool.map(run_one, enumerate(task_ids)))
        attempts.extend(round_rows)
        with (output / "generation_attempts.jsonl").open("a") as handle:
            for row in round_rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        print(f"[direct-screen] generation sample={sample_index} complete", flush=True)

    generation_finished = time.time()
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps(
            {
                "attempts": len(attempts),
                "finished_unix": generation_finished,
                "wall_seconds": generation_finished - generation_started,
                "solutions_opened_during_generation": False,
            },
            sort_keys=True,
        )
        + "\n"
    )

    # Label-bearing file access begins only after generation is durably complete.
    solutions = json.loads(args.solutions.read_text())
    if any(task_id not in solutions for task_id in task_ids):
        raise RuntimeError("solution missing for task")
    verifier_args = [
        "--executor-runtime-manifest",
        str(args.executor_runtime_manifest),
        "--expected-runtime-manifest-sha256",
        args.expected_runtime_manifest_sha256,
        "--expected-verifier-sha256",
        args.expected_verifier_sha256,
        "--expected-sandbox-sha256",
        args.expected_sandbox_sha256,
        "--timeout",
        str(args.candidate_timeout),
        "--memory-mb",
        str(args.candidate_memory_mb),
    ]
    scored: list[dict[str, Any]] = []
    for row in attempts:
        task_id = row["task_id"]
        challenge = challenges[task_id]
        train = challenge["train"]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(challenge["test"], solutions[task_id], strict=True)
        ]
        raw_code = row["completion"]
        normalized_code, reason = exact_outer_fence_strip(raw_code)
        scored.append(
            {
                **row,
                "raw": {
                    "code_sha256": sha256_text(raw_code),
                    "verification": verify_candidate(
                        args.verifier_python,
                        args.verifier,
                        verifier_args,
                        raw_code,
                        train,
                        test,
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
                        args.verifier_python,
                        args.verifier,
                        verifier_args,
                        normalized_code,
                        train,
                        test,
                    ),
                },
            }
        )
        print(
            f"[direct-screen] verified {task_id} sample={row['sample_index']}",
            flush=True,
        )

    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "model": args.model,
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "verifier_sha256": sha256_file(args.verifier),
        "executor_runtime_manifest_sha256": args.expected_runtime_manifest_sha256,
        "task_ids": task_ids,
        "attempts": len(scored),
        "raw": score_lane(scored, "raw", args.samples_per_task),
        "normalized": score_lane(scored, "normalized", args.samples_per_task),
        "generation": {
            "wall_seconds": generation_finished - generation_started,
            "completion_tokens": sum(
                int((row.get("usage") or {}).get("completion_tokens") or 0)
                for row in attempts
            ),
            "request_errors": 0,
            "solutions_opened_during_generation": False,
        },
        "label_safety": {
            "generation_input": "challenge_only",
            "solutions_opened_after_generation_complete": True,
            "test_outputs_sent_to_model": False,
            "scoring": "host_side_pinned_executor",
        },
    }
    summary["generation"]["completion_tokens_per_second"] = (
        summary["generation"]["completion_tokens"]
        / summary["generation"]["wall_seconds"]
    )
    atomic_json(output / "summary.json", summary)
    (output / "COMPLETE").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "summary_sha256": sha256_file(output / "summary.json"),
                "finished_unix": time.time(),
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
