#!/usr/bin/env python3
"""Run a paired full-context versus successive-reveal ARC-2 code screen.

Generation opens challenges only.  The successive arm starts with one complete
training pair plus the next training input, predicts that output, and emits one
``transform(grid)`` program.  A host-only verifier tests the program on every
training pair.  The controller accepts an all-training pass early or reveals
the next correct training output and continues.  Test labels are opened only
after all model requests and training-only verification are durably complete.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "modules"))

from arc2_counterexample_reveal import (  # noqa: E402
    initial_reveal,
    model_visible_probe,
)

from run_arc2_direct_code_screen_v1 import (  # noqa: E402
    atomic_json,
    exact_outer_fence_strip,
    request_completion,
    sha256_file,
    sha256_text,
    verify_candidate,
)


SCHEMA_VERSION = "arc2-successive-reveal-screen-v1"
CODE_MARKER = "\n---PYTHON---\n"
COMMON_RULES = (
    "Infer one deterministic general rule. Define transform(grid), which must "
    "handle every test input independently. Do not use task IDs, test indices, "
    "file or network access, or lookup tables over complete examples. Test "
    "outputs are unavailable and execution is reserved for the host."
)


def full_prompt(task: dict[str, Any]) -> str:
    visible = {
        "train": task["train"],
        "test": [{"input": row["input"]} for row in task["test"]],
    }
    return (
        COMMON_RULES
        + " Return only raw Python source code.\nTASK_JSON="
        + json.dumps(visible, separators=(",", ":"))
    )


def successive_prompt(task: dict[str, Any], revealed: tuple[int, ...]) -> tuple[str, int | None]:
    visible = model_visible_probe(task, revealed)
    probe = visible["probe"]
    payload = {"train": visible["train"], "test": visible["test"], "probe": probe}
    if probe is None:
        instruction = "Return only raw Python source code."
        probe_index = None
    else:
        instruction = (
            "Predict the output of the probe training input. Return exactly one "
            "line PROBE_OUTPUT_JSON=<valid compact JSON grid>, then the line "
            "---PYTHON---, then raw Python source code."
        )
        probe_index = int(probe["training_index"])
    return (
        COMMON_RULES + " " + instruction + "\nVISIBLE_TASK_JSON=" + json.dumps(payload, separators=(",", ":")),
        probe_index,
    )


def parse_successive_completion(content: str, probe_index: int | None) -> tuple[str, Any, str]:
    if probe_index is None:
        code, normalization = exact_outer_fence_strip(content)
        return code, None, normalization
    if not content.startswith("PROBE_OUTPUT_JSON=") or CODE_MARKER not in content:
        return content, None, "successive_envelope_invalid"
    first, code_text = content.split(CODE_MARKER, 1)
    try:
        prediction = json.loads(first.removeprefix("PROBE_OUTPUT_JSON="))
    except json.JSONDecodeError:
        prediction = None
    code, normalization = exact_outer_fence_strip(code_text)
    return code, prediction, normalization


def verifier_args(args: argparse.Namespace) -> list[str]:
    return [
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


def training_verification(args: argparse.Namespace, code: str, train: list[dict[str, Any]]) -> dict[str, Any]:
    # The verifier requires a nonempty test lane. Reusing one training pair here
    # preserves a strictly training-only decision and does not open solutions.
    return verify_candidate(
        args.verifier_python,
        args.verifier,
        verifier_args(args),
        code,
        train,
        [train[0]],
    )


def run_full_attempt(
    args: argparse.Namespace,
    task_id: str,
    task: dict[str, Any],
    sample_index: int,
    task_index: int,
) -> dict[str, Any]:
    prompt = full_prompt(task)
    request = request_completion(
        args.base_url,
        args.model,
        prompt,
        args.seed + sample_index * 1000 + task_index,
        args.max_tokens,
        args.request_timeout,
        args.request_retries,
    )
    code, normalization = exact_outer_fence_strip(request["completion"])
    training = training_verification(args, code, task["train"])
    return {
        "arm": "full",
        "task_id": task_id,
        "sample_index": sample_index,
        "seed": args.seed + sample_index * 1000 + task_index,
        "rounds": 1,
        "revealed_count": len(task["train"]),
        "early_stopped": False,
        "final_code": code,
        "final_code_sha256": sha256_text(code),
        "training_verification": training,
        "requests": [{**request, "prompt_sha256": sha256_text(prompt), "normalization": normalization}],
    }


def run_successive_attempt(
    args: argparse.Namespace,
    task_id: str,
    task: dict[str, Any],
    sample_index: int,
    task_index: int,
) -> dict[str, Any]:
    revealed = initial_reveal(task)
    rows: list[dict[str, Any]] = []
    final_code = ""
    final_training: dict[str, Any] = {}
    early_stopped = False
    while True:
        prompt, probe_index = successive_prompt(task, revealed)
        request = request_completion(
            args.base_url,
            args.model,
            prompt,
            args.seed + sample_index * 1000 + task_index,
            args.max_tokens,
            args.request_timeout,
            args.request_retries,
        )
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
                "prompt_sha256": sha256_text(prompt),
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
        # Reveal exactly the probed training output; no verifier-selected
        # counterexample or test result influences this successive order.
        revealed = (*revealed, probe_index)
    return {
        "arm": "successive",
        "task_id": task_id,
        "sample_index": sample_index,
        "seed": args.seed + sample_index * 1000 + task_index,
        "rounds": len(rows),
        "revealed_count": len(revealed),
        "early_stopped": early_stopped,
        "final_code": final_code,
        "final_code_sha256": sha256_text(final_code),
        "training_verification": final_training,
        "requests": rows,
    }


def score_arm(rows: list[dict[str, Any]], task_ids: list[str], samples: int) -> dict[str, Any]:
    result: dict[str, Any] = {"solve_at_k": {}}
    for k in range(1, samples + 1):
        points = 0.0
        exact_tasks = 0
        hits = 0
        queries = 0
        demo_fit = 0
        for task_id in task_ids:
            chosen = sorted(
                (row for row in rows if row["task_id"] == task_id),
                key=lambda row: int(row["sample_index"]),
            )[:k]
            verifications = [row["test_verification"] for row in chosen]
            count = len(verifications[0]["test_query_exact"])
            query_exact = [
                any(bool(value["test_query_exact"][index]) for value in verifications)
                for index in range(count)
            ]
            task_hits = sum(query_exact)
            hits += task_hits
            queries += count
            points += task_hits / count
            exact_tasks += int(task_hits == count)
            demo_fit += int(any(bool(value["demo_exact"]) for value in verifications))
        result["solve_at_k"][str(k)] = {
            "official_task_macro_points": points,
            "exact_tasks": exact_tasks,
            "query_hits": hits,
            "query_count": queries,
            "demo_fit_tasks": demo_fit,
        }
    requests = [request for row in rows for request in row["requests"]]
    result.update(
        {
            "attempts": len(rows),
            "requests": len(requests),
            "output_tokens": sum(int((request.get("usage") or {}).get("completion_tokens", 0)) for request in requests),
            "request_seconds_sum": sum(float(request["request_seconds"]) for request in requests),
            "early_stopped_attempts": sum(bool(row["early_stopped"]) for row in rows),
            "mean_rounds": sum(int(row["rounds"]) for row in rows) / len(rows),
            "probe_predictions": sum(
                request.get("probe_exact") is not None
                for row in rows
                for request in row["requests"]
            ),
            "probe_exact": sum(request.get("probe_exact") is True for row in rows for request in row["requests"]),
        }
    )
    return result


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
    parser.add_argument("--samples-per-task", type=int, default=2)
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
    if args.samples_per_task < 1 or args.concurrency < 1:
        raise SystemExit("invalid sample/concurrency settings")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    tasks = {task_id: challenges[task_id] for task_id in task_ids}
    for task_id, task in tasks.items():
        if len(task.get("train") or []) < 2:
            raise ValueError(f"{task_id}: successive reveal requires at least two training pairs")
        if any(set(row) != {"input"} for row in task.get("test") or []):
            raise ValueError(f"{task_id}: challenge test row contains a label")

    plan = {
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
    }
    atomic_json(output / "plan.json", plan)
    rows: list[dict[str, Any]] = []
    started = time.time()
    for sample_index in range(args.samples_per_task):
        items = list(enumerate(task_ids))
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            full_rows = list(
                pool.map(
                    lambda item, current_sample=sample_index: run_full_attempt(
                        args, item[1], tasks[item[1]], current_sample, item[0]
                    ),
                    items,
                )
            )
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            successive_rows = list(
                pool.map(
                    lambda item, current_sample=sample_index: run_successive_attempt(
                        args, item[1], tasks[item[1]], current_sample, item[0]
                    ),
                    items,
                )
            )
        rows.extend(full_rows + successive_rows)
        with (output / "generation_attempts.jsonl").open("a") as handle:
            for row in full_rows + successive_rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        print(f"[successive-reveal] sample={sample_index} generation complete", flush=True)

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

    # Label-bearing access begins only after every request and training-only
    # decision is durably recorded.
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

    arm_rows = {
        arm: [row for row in scored if row["arm"] == arm]
        for arm in ("full", "successive")
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "task_ids": task_ids,
        "panel_role": "development-only mechanism gate",
        "generation_used_test_labels": False,
        "training_verification_used_test_labels": False,
        "offline_scoring_used_test_labels": True,
        "generation_wall_seconds": generation_finished - started,
        "arms": {
            arm: score_arm(arm_rows[arm], task_ids, args.samples_per_task)
            for arm in ("full", "successive")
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
    atomic_json(output / "COMPLETE", {"status": "COMPLETE", "summary_sha256": sha256_file(output / "summary.json")})
    print(json.dumps(summary["arms"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
