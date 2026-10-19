#!/usr/bin/env python3
"""Sample strict YES/NO ARC self-assessment votes across D4 task views."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request


SCHEMA = "arc2-self-assess-votes-v1"
VIEWS = ("identity", "r90", "r180", "r270", "flip", "flip_r90", "flip_r180", "flip_r270")
PROMPT_PREFIX = (
    "Suppose you receive 20 minutes total wall-clock time in the standard Qwen-27B "
    "OpenCode ARC harness, including normal code tools and training-only tests. Given the "
    "task below, do you expect that you could write one general transform(grid) that passes "
    "every training pair and correctly generalizes to the visible test inputs within that "
    "budget? Answer exactly YES or NO. Do not explain.\nTASK_JSON="
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotate(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid[::-1])]


def flip(grid: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in grid]


def transform_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    result = [list(row) for row in grid]
    if view.startswith("flip"):
        result = flip(result)
    turns = {"identity": 0, "r90": 1, "r180": 2, "r270": 3,
             "flip": 0, "flip_r90": 1, "flip_r180": 2, "flip_r270": 3}[view]
    for _ in range(turns):
        result = rotate(result)
    return result


def transform_task(task: dict[str, Any], view: str) -> dict[str, Any]:
    return {
        "train": [
            {"input": transform_grid(pair["input"], view),
             "output": transform_grid(pair["output"], view)}
            for pair in task["train"]
        ],
        "test": [{"input": transform_grid(pair["input"], view)} for pair in task["test"]],
    }


def request_votes(
    base_url: str, model: str, prompt: str, n: int, seed: int,
    temperature: float, top_p: float, timeout: float, retries: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": n,
        "max_tokens": 4,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload, separators=(",", ":")).encode()
    last_error = ""
    for attempt in range(retries + 1):
        started = time.time()
        request = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read())
            choices = result.get("choices") or []
            if len(choices) != n:
                raise ValueError(f"expected {n} choices, received {len(choices)}")
            return {
                "usage": result.get("usage") or {},
                "choices": choices,
                "request_seconds": time.time() - started,
                "request_attempts": attempt + 1,
            }
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 4))
    raise RuntimeError(last_error)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--samples-per-view", type=int, default=4)
    parser.add_argument(
        "--views", default=",".join(VIEWS),
        help="Comma-separated ordered subset of D4 views (default: all eight)",
    )
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--request-timeout", type=float, default=1200)
    parser.add_argument("--request-retries", type=int, default=1)
    args = parser.parse_args()
    if args.samples_per_view < 1 or args.concurrency < 1 or args.temperature <= 0:
        raise SystemExit("invalid sampling settings")
    view_names = tuple(value.strip() for value in args.views.split(",") if value.strip())
    if not view_names or len(set(view_names)) != len(view_names) or any(
        view not in VIEWS for view in view_names
    ):
        raise SystemExit("--views must be a nonempty unique subset of the supported D4 views")
    challenges = json.loads(args.challenges.read_text())
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    work = []
    for task_index, (task_id, task) in enumerate(challenges.items()):
        for view in view_names:
            view_index = VIEWS.index(view)
            transformed = transform_task(task, view)
            prompt = PROMPT_PREFIX + json.dumps(transformed, separators=(",", ":"))
            work.append((task_index, task_id, view_index, view, prompt))
    atomic_json(output / "PLAN.json", {
        "schema": SCHEMA,
        "status": "generation_started",
        "challenge_sha256": sha256(args.challenges),
        "task_ids": list(challenges),
        "task_count": len(challenges),
        "views": list(view_names),
        "samples_per_view": args.samples_per_view,
        "votes_per_task": len(view_names) * args.samples_per_view,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": 4,
        "enable_thinking": False,
        "prompt_prefix": PROMPT_PREFIX,
        "seed": args.seed,
        "started_unix": time.time(),
    })

    def run_one(item: tuple[int, str, int, str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        task_index, task_id, view_index, view, prompt = item
        request_seed = args.seed + task_index * len(VIEWS) + view_index
        response = request_votes(
            args.base_url, args.model, prompt, args.samples_per_view, request_seed,
            args.temperature, args.top_p, args.request_timeout, args.request_retries,
        )
        choices = response.pop("choices")
        rows = []
        for sample_index, choice in enumerate(choices):
            content = str((choice.get("message") or {}).get("content") or "").strip()
            normalized = re.sub(r"[^A-Za-z]", "", content).upper()
            vote = normalized if normalized in {"YES", "NO"} else None
            rows.append({
                "task_id": task_id,
                "view": view,
                "view_index": view_index,
                "sample_index": sample_index,
                "seed": request_seed,
                "raw": content,
                "vote": vote,
                "valid": vote is not None,
                "finish_reason": choice.get("finish_reason"),
            })
        response.update({"task_id": task_id, "view": view, "seed": request_seed})
        return response, rows

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        groups = list(pool.map(run_one, work))
    finished = time.time()
    responses = [group[0] for group in groups]
    rows = [row for group in groups for row in group[1]]
    with (output / "votes.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    by_task = []
    for task_id in challenges:
        selected = [row for row in rows if row["task_id"] == task_id]
        valid = [row for row in selected if row["valid"]]
        yes = sum(row["vote"] == "YES" for row in valid)
        by_view = {
            view: {
                "yes": sum(row["vote"] == "YES" for row in valid if row["view"] == view),
                "valid": sum(row["view"] == view for row in valid),
            }
            for view in view_names
        }
        by_task.append({
            "task_id": task_id,
            "yes_votes": yes,
            "no_votes": sum(row["vote"] == "NO" for row in valid),
            "valid_votes": len(valid),
            "invalid_votes": len(selected) - len(valid),
            "yes_fraction": yes / len(valid) if valid else None,
            "by_view": by_view,
        })
    summary = {
        "schema": SCHEMA,
        "status": "COMPLETE",
        "challenge_sha256": sha256(args.challenges),
        "task_count": len(challenges),
        "request_count": len(responses),
        "vote_count": len(rows),
        "valid_votes": sum(row["valid"] for row in rows),
        "yes_votes": sum(row["vote"] == "YES" for row in rows),
        "no_votes": sum(row["vote"] == "NO" for row in rows),
        "wall_seconds": finished - started,
        "prompt_tokens": sum(int((row.get("usage") or {}).get("prompt_tokens") or 0) for row in responses),
        "completion_tokens": sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in responses),
        "tasks": by_task,
        "label_safety": {
            "model_inputs": "challenge_only with D4-conjugated training and test inputs",
            "query_outputs_sent_to_model": False,
            "historical_outcomes_opened": False,
        },
        "finished_unix": finished,
    }
    atomic_json(output / "SUMMARY.json", summary)
    (output / "COMPLETE").write_text(str(finished) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
