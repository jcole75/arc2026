#!/usr/bin/env python3
"""Paired full-context versus stateful successive-reveal ARC-2 code screen."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "modules"))

from arc2_counterexample_reveal import initial_reveal, model_visible_probe  # noqa: E402

from run_arc2_direct_code_screen_v1 import (  # noqa: E402
    atomic_json,
    sha256_file,
    sha256_text,
    verify_candidate,
)
from run_arc2_successive_reveal_screen_v1 import (  # noqa: E402
    COMMON_RULES,
    parse_successive_completion,
    run_full_attempt,
    score_arm,
    training_verification,
    verifier_args,
)


SCHEMA_VERSION = "arc2-stateful-successive-reveal-screen-v2"


def _initial_user_message(task: dict[str, Any], revealed: tuple[int, ...]) -> tuple[str, int]:
    visible = model_visible_probe(task, revealed)
    probe = visible["probe"]
    if probe is None:
        raise ValueError("initial state requires an unrevealed training pair")
    payload = {"train": visible["train"], "test": visible["test"], "probe": probe}
    text = (
        COMMON_RULES
        + " Work incrementally and preserve your hypothesis across turns. Predict the output of the "
        "probe training input. Return exactly one line "
        "PROBE_OUTPUT_JSON=<valid compact JSON grid>, then the line ---PYTHON---, then the complete "
        "current raw Python source code.\nVISIBLE_TASK_JSON="
        + json.dumps(payload, separators=(",", ":"))
    )
    return text, int(probe["training_index"])


def _delta_user_message(
    task: dict[str, Any], revealed_index: int, next_probe_index: int | None
) -> str:
    revealed_output = task["train"][revealed_index]["output"]
    if next_probe_index is None:
        instruction = (
            "All training outputs are now visible. Revise the same hypothesis and return only the "
            "complete raw Python source code for transform(grid)."
        )
        next_probe: dict[str, Any] | None = None
    else:
        instruction = (
            "Revise the same hypothesis and program. Predict the next output and return exactly one "
            "line PROBE_OUTPUT_JSON=<valid compact JSON grid>, then the line ---PYTHON---, then the "
            "complete current raw Python source code."
        )
        next_probe = {
            "training_index": next_probe_index,
            "input": task["train"][next_probe_index]["input"],
        }
    delta = {
        "revealed_training_index": revealed_index,
        "true_output": revealed_output,
        "next_probe": next_probe,
    }
    return instruction + "\nREVEAL_DELTA_JSON=" + json.dumps(delta, separators=(",", ":"))


def request_messages(
    args: argparse.Namespace,
    messages: list[dict[str, str]],
    seed: int,
) -> dict[str, Any]:
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload, separators=(",", ":")).encode()
    last_error = ""
    for attempt in range(args.request_retries + 1):
        started = time.time()
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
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
                "messages_sha256": sha256_text(json.dumps(messages, separators=(",", ":"))),
                "message_count": len(messages),
                "message_chars": sum(len(row["content"]) for row in messages),
            }
        except (OSError, KeyError, ValueError, urllib.error.HTTPError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            if attempt < args.request_retries:
                time.sleep(min(2**attempt, 4))
    raise RuntimeError(f"request failed after {args.request_retries + 1} attempts: {last_error}")


def run_stateful_attempt(
    args: argparse.Namespace,
    task_id: str,
    task: dict[str, Any],
    sample_index: int,
    task_index: int,
) -> dict[str, Any]:
    revealed = initial_reveal(task)
    initial, probe_index = _initial_user_message(task, revealed)
    messages: list[dict[str, str]] = [{"role": "user", "content": initial}]
    rows: list[dict[str, Any]] = []
    final_code = ""
    final_training: dict[str, Any] = {}
    early_stopped = False
    seed = args.seed + sample_index * 1000 + task_index
    while True:
        request = request_messages(args, messages, seed)
        code, prediction, normalization = parse_successive_completion(
            request["completion"], probe_index
        )
        training = training_verification(args, code, task["train"])
        probe_exact = (
            None
            if probe_index is None or prediction is None
            else prediction == task["train"][probe_index]["output"]
        )
        rows.append(
            {
                **request,
                "normalization": normalization,
                "revealed_indices": list(revealed),
                "probe_index": probe_index,
                "probe_prediction": prediction,
                "probe_exact": probe_exact,
                "code_sha256": sha256_text(code),
                "training_verification": training,
            }
        )
        final_code = code
        final_training = training
        if training.get("demo_exact"):
            early_stopped = len(revealed) < len(task["train"])
            break
        if probe_index is None:
            break
        messages.append({"role": "assistant", "content": request["completion"]})
        revealed = (*revealed, probe_index)
        visible = model_visible_probe(task, revealed)
        next_probe = visible["probe"]
        next_probe_index = None if next_probe is None else int(next_probe["training_index"])
        messages.append(
            {
                "role": "user",
                "content": _delta_user_message(task, probe_index, next_probe_index),
            }
        )
        probe_index = next_probe_index
    return {
        "arm": "stateful",
        "task_id": task_id,
        "sample_index": sample_index,
        "seed": seed,
        "rounds": len(rows),
        "revealed_count": len(revealed),
        "early_stopped": early_stopped,
        "final_code": final_code,
        "final_code_sha256": sha256_text(final_code),
        "training_verification": final_training,
        "requests": rows,
    }


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=7936)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--request-retries", type=int, default=2)
    parser.add_argument("--candidate-timeout", type=float, default=2)
    parser.add_argument("--candidate-memory-mb", type=int, default=2048)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    task_ids = [value.strip() for value in args.task_ids.split(",") if value.strip()]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise SystemExit("task IDs must be nonempty and distinct")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    tasks = {task_id: challenges[task_id] for task_id in task_ids}
    for task_id, task in tasks.items():
        if len(task.get("train") or []) < 3:
            raise ValueError(f"{task_id}: stateful reveal gate requires at least three training pairs")
        if any(set(row) != {"input"} for row in task.get("test") or []):
            raise ValueError(f"{task_id}: challenge test row contains a label")

    atomic_json(
        output / "plan.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "generation_started",
            "task_ids": task_ids,
            "model": args.model,
            "challenge_sha256": sha256_file(args.challenges),
            "solution_path_not_opened": True,
            "samples_per_task": args.samples_per_task,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "started_unix": time.time(),
        },
    )
    rows: list[dict[str, Any]] = []
    started = time.time()
    for sample_index in range(args.samples_per_task):
        items = list(enumerate(task_ids))
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            full_rows = list(
                pool.map(
                    lambda item, sample=sample_index: run_full_attempt(
                        args, item[1], tasks[item[1]], sample, item[0]
                    ),
                    items,
                )
            )
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            stateful_rows = list(
                pool.map(
                    lambda item, sample=sample_index: run_stateful_attempt(
                        args, item[1], tasks[item[1]], sample, item[0]
                    ),
                    items,
                )
            )
        rows.extend(full_rows + stateful_rows)
        with (output / "generation_attempts.jsonl").open("a") as handle:
            for row in full_rows + stateful_rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        print(f"[stateful-reveal] sample={sample_index} generation complete", flush=True)

    generation_finished = time.time()
    atomic_json(
        output / "GENERATION_COMPLETE",
        {
            "attempts": len(rows),
            "requests": sum(len(row["requests"]) for row in rows),
            "wall_seconds": generation_finished - started,
            "solutions_opened_during_generation": False,
        },
    )
    solutions = json.loads(args.solutions.read_text())
    scored: list[dict[str, Any]] = []
    for row in rows:
        task = tasks[row["task_id"]]
        test = [
            {"input": visible["input"], "output": target}
            for visible, target in zip(task["test"], solutions[row["task_id"]], strict=True)
        ]
        verification = verify_candidate(
            args.verifier_python,
            args.verifier,
            verifier_args(args),
            row["final_code"],
            task["train"],
            test,
        )
        scored.append({**row, "test_verification": verification})
    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")

    arm_rows = {arm: [row for row in scored if row["arm"] == arm] for arm in ("full", "stateful")}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "task_ids": task_ids,
        "panel_role": "difficulty-selected development mechanism gate",
        "generation_used_test_labels": False,
        "training_verification_used_test_labels": False,
        "offline_scoring_used_test_labels": True,
        "generation_wall_seconds": generation_finished - started,
        "arms": {
            arm: score_arm(arm_rows[arm], task_ids, args.samples_per_task)
            for arm in ("full", "stateful")
        },
        "inputs": {
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "runtime_manifest_sha256": args.expected_runtime_manifest_sha256,
            "verifier_sha256": args.expected_verifier_sha256,
            "sandbox_sha256": args.expected_sandbox_sha256,
        },
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "COMPLETE",
        {"status": "COMPLETE", "summary_sha256": sha256_file(output / "summary.json")},
    )
    print(json.dumps(summary["arms"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
