#!/usr/bin/env python3
"""Run a label-safe, no-thinking code handoff after a completed ARC analysis.

Each request receives the original failed program and verifier feedback, the
prior model's reasoning and visible draft, and the same task projection used by
the frozen repair cohort. The host verifier checks training pairs only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib
import json
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlparse


HANDOFF_PROMPT = """Produce one corrected, general ARC program from the prior analysis below.
Return only one complete deterministic Python function named transform(grid) in a
Python code fence. The argument and return value are rectangular list[list[int]]
grids with integer colors 0 through 9. Use the training pairs to correct the
fallible prior analysis and draft. The same rule must handle every input; do not
special-case task IDs, indices, complete grids, or query answers. Do not execute
or render query outputs.

ORIGINAL FAILED PROGRAM:
{source}

TRAINING-ONLY VERIFIER FEEDBACK:
{feedback}

COMPLETED PRIOR REASONING:
{prior_reasoning}

COMPLETED PRIOR VISIBLE RESPONSE/DRAFT:
{prior_content}

VISIBLE TASK (training pairs and query inputs only):
{task}
"""


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checked_task(task: dict) -> dict:
    if not task.get("train") or not task.get("test"):
        raise ValueError("empty task")
    if any(set(row) != {"input"} for row in task["test"]):
        raise ValueError("query outputs are present")
    return {
        "train": [
            {"input": pair["input"], "output": pair["output"]}
            for pair in task["train"]
        ],
        "test": [{"input": pair["input"]} for pair in task["test"]],
    }


def handoff_prompt(item: dict, protocol) -> str:
    task = checked_task(item["task"])
    return HANDOFF_PROMPT.format(
        source=item["source"],
        feedback=item["feedback"],
        prior_reasoning=item["prior_reasoning"],
        prior_content=item["prior_content"],
        task=protocol.build_pseudocode_user_prompt(task),
    )


def run_job(item: dict, args, protocol, deadline: float) -> dict:
    started = time.time()
    root = args.root / "code_handoff" / item["task_id"]
    root.mkdir(parents=True, exist_ok=False)
    task = checked_task(item["task"])
    stages = []
    source = ""
    error = None
    training_ok = False
    seed = int(item["seed"])
    prompt = handoff_prompt(item, protocol)
    (root / "code_handoff.prompt.txt").write_text(prompt)
    try:
        remaining = deadline - time.time() - 10
        if remaining <= 0:
            raise TimeoutError("shared diagnostic deadline reached before request")
        stage = protocol._direct_chat_stage(
            name="code_handoff",
            prompt=prompt,
            args=args,
            thinking_budget=0,
            max_tokens=8192,
            seed=seed,
            enable_thinking=False,
            reasoning_effort=None,
            timeout_s=min(480.0, remaining),
        )
        stages.append(stage)
        write_json(root / "code_handoff.json", stage)
        content = stage.get("content") or ""
        source = protocol._extract_seed_python(content)
        if not source:
            raise ValueError("response contains no complete Python transform")
        if time.time() >= deadline:
            raise TimeoutError("shared diagnostic deadline reached before verification")
        scratch = root / "workspace"
        protocol.harness.seed_task_code_workspace(
            task,
            scratch,
            base_url=args.base_url,
            model_id=args.model_id,
            include_test_inputs=False,
            board_encoding="digits",
        )
        (scratch / "tests.py").write_text(
            protocol.DETAILED_TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(args.runtime))
        )
        (scratch / "solver.py").write_text(source)
        result = protocol.execute_task_solver(
            scratch,
            bwrap_bin=args.bwrap_bin,
            sandbox=True,
            sandbox_network_mode="isolated",
            test_inputs=[],
        )
        if result.get("candidates") not in (None, []):
            raise ValueError("query execution unexpectedly produced candidates")
        error = result.get("error")
        training_ok = result.get("training_ok") is True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        training_ok = False
    finished = time.time()
    result = {
        "task_id": item["task_id"],
        "source_sample_key": item["source_sample_key"],
        "view": item["view"],
        "arm": "code_handoff",
        "seed": seed,
        "prior_arm": item["prior_arm"],
        "prior_training_ok": item["prior_training_ok"],
        "prior_finish_reason": (item.get("prior_model_result") or {}).get(
            "finish_reason"
        ),
        "prior_completion_tokens": (item.get("prior_usage") or {}).get(
            "completion_tokens"
        ),
        "started_unix": started,
        "finished_unix": finished,
        "seconds": finished - started,
        "training_ok": training_ok,
        "finished_within_budget": finished <= deadline,
        "training_ok_within_budget": training_ok and finished <= deadline,
        "error": error,
        "source": source,
        "stages": stages,
        "query_inputs_executed": False,
        "query_outputs_available": False,
    }
    write_json(root / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--started-unix", type=float, required=True)
    parser.add_argument("--budget", type=float, default=900)
    parser.add_argument("--concurrency", type=int, default=14)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    args = parser.parse_args()
    endpoint = urlparse(args.base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in (
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        raise ValueError("diagnostic requires a loopback model endpoint")
    args.runtime = args.runtime.resolve()
    sys.path.insert(0, str(args.runtime))
    sys.path.insert(0, str(args.runtime / "scripts"))
    protocol = importlib.import_module("eval_opencode_precommit_reconcile_arc2")
    if Path(protocol.__file__).parent != args.runtime / "scripts":
        raise ValueError("wrong protocol runtime imported")
    cohort_bytes = args.cohort.read_bytes()
    cohort = json.loads(cohort_bytes)
    if cohort.get("schema") != "opencode-reasoning-code-handoff-v1":
        raise ValueError("wrong handoff cohort schema")
    for item in cohort["items"]:
        checked_task(item["task"])
        if item.get("prior_arm") != "repair_think4k":
            raise ValueError("handoff item is not from repair_think4k")
        if item.get("prior_training_ok") is True:
            raise ValueError("handoff item was already training-perfect")
    if args.concurrency != 14:
        raise ValueError("this bounded handoff is preregistered at concurrency 14")
    args.root.mkdir(parents=True, exist_ok=False)
    records = []
    interrupted = False
    settings = {
        "schema": "opencode-reasoning-code-handoff-v1",
        "arm": "code_handoff",
        "prior_arm": "repair_think4k",
        "started_unix": args.started_unix,
        "budget_seconds": args.budget,
        "cohort_sha256": hashlib.sha256(cohort_bytes).hexdigest(),
        "concurrency": args.concurrency,
        "scheduled_jobs": len(cohort["items"]),
        "cohort_tasks": len(cohort["items"]),
        "model_id": args.model_id,
        "max_tokens": 8192,
        "thinking_token_budget": 0,
        "enable_thinking": False,
        "same_frozen_seed": True,
        "shared_server": True,
        "comparison": (
            "Executable delivery after prior reasoning; training-only recovery "
            "and incremental tokens/time, with no official-evaluation claim."
        ),
        "query_inputs_visible": True,
        "query_inputs_executed": False,
        "query_outputs_available": False,
    }

    def checkpoint() -> None:
        write_json(
            args.root / "records.json",
            {
                "settings": settings,
                "records": records,
                "completed_jobs": len(records),
                "interrupted": interrupted,
                "observed_unix": time.time(),
                "training_exact": sum(
                    row["training_ok_within_budget"] for row in records
                ),
                "late_jobs": sum(
                    not row["finished_within_budget"] for row in records
                ),
            },
        )

    def terminate(signum, frame) -> None:
        nonlocal interrupted
        interrupted = True
        checkpoint()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    checkpoint()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(
                run_job,
                item,
                args,
                protocol,
                args.started_unix + args.budget,
            ): item["task_id"]
            for item in cohort["items"]
        }
        for future in as_completed(futures):
            records.append(future.result())
            checkpoint()
            print(
                json.dumps(
                    {
                        "completed": len(records),
                        "scheduled": len(futures),
                        "task_id": records[-1]["task_id"],
                        "training_ok": records[-1]["training_ok"],
                    }
                ),
                flush=True,
            )
    (args.root / "HANDOFF_COMPLETE").write_text(str(time.time()) + "\n")


if __name__ == "__main__":
    main()
