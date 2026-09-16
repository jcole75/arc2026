#!/usr/bin/env python3
"""Probe one text-only second-solver diff without an agent tool schema."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from opencode_second_guess_diff import DiffRejected, apply_solver_diff, prompt
from opencode_second_guess_replace import (
    RESPONSE_FORMAT, ReplacementRejected, apply_replacement, prompt as replacement_prompt,
)


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8042")
    parser.add_argument("--model", default="qwen38-nvfp4")
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-budget", type=int, default=3072)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--replacement-json", action="store_true")
    parser.add_argument("--max-diff-chars", type=int, default=6000)
    parser.add_argument("--challenges", type=Path)
    parser.add_argument("--task-id")
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    source = (args.scratch_dir / "solver.py").read_text()
    arc_data = json.loads((args.scratch_dir / "arc_data.json").read_text())
    test_rows = arc_data.get("test", [])
    if args.challenges is not None or args.task_id is not None:
        if args.challenges is None or not args.task_id:
            raise ValueError("--challenges and --task-id must be supplied together")
        challenge = json.loads(args.challenges.read_text())[args.task_id]
        test_rows = challenge.get("test", [])
    task_context = {
        "train": arc_data.get("train", []),
        "test": [{"input": row["input"]} for row in test_rows],
    }
    request_prompt = replacement_prompt(args.max_diff_chars) if args.replacement_json else (
        prompt(args.max_diff_chars)
        + "\nEvery hunk header must include exact old and new line ranges, for example "
        + "`@@ -12,4 +12,5 @@`. A bare `@@` header is invalid."
    )
    full_prompt = (
        request_prompt
        + "\n\nARC task context (training demonstrations and unlabeled test inputs):\n"
        + json.dumps(task_context, separators=(",", ":"))
        + "\n\nExact frozen primary solver.py (the patch must apply to these bytes):\n"
        + source
    )
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": full_prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": args.seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": not args.disable_thinking},
    }
    if not args.disable_thinking:
        payload.update({
            "thinking_token_budget": args.reasoning_budget,
            "reasoning_budget": args.reasoning_budget,
            "reasoning_budget_tokens": args.reasoning_budget,
            "reasoning_effort": "xhigh",
        })
    if args.replacement_json:
        payload["response_format"] = RESPONSE_FORMAT
    atomic_json(out / "request.json", {
        "schema": "opencode-second-guess-direct-text-request-v1",
        "created_unix": time.time(),
        "source_sha256": sha_text(source),
        "task_context_sha256": sha_text(json.dumps(task_context, sort_keys=True, separators=(",", ":"))),
        "query_labels_used": False,
        "tools_supplied": False,
        "payload": payload,
    })
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    result: dict = {}
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result = json.loads(response.read().decode())
        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
        receipt = {
            "schema": "opencode-second-guess-direct-text-result-v1",
            "status": "model_response_received",
            "finished_unix": time.time(),
            "seconds": time.time() - started,
            "source_sha256": sha_text(source),
            "query_labels_used": False,
            "tools_supplied": False,
            "finish_reason": choice.get("finish_reason"),
            "usage": result.get("usage") or {},
            "content": content,
            "reasoning": reasoning,
            "accepted": False,
        }
        try:
            applied = (
                apply_replacement(source, content, max_chars=args.max_diff_chars)
                if args.replacement_json
                else apply_solver_diff(source, content, max_chars=args.max_diff_chars)
            )
        except (DiffRejected, ReplacementRejected) as exc:
            receipt.update(status="diff_rejected", rejection=str(exc))
        else:
            if applied is None:
                receipt["status"] = "model_declined_alternative"
            else:
                with tempfile.TemporaryDirectory(prefix="second-guess-direct-") as temp:
                    trial = Path(temp)
                    shutil.copy2(args.scratch_dir / "arc_data.json", trial / "arc_data.json")
                    shutil.copy2(args.scratch_dir / "tests.py", trial / "tests.py")
                    (trial / "solver.py").write_text(applied.source)
                    checked = subprocess.run(
                        ["python3", "tests.py"], cwd=trial, capture_output=True,
                        text=True, timeout=30,
                    )
                    receipt.update(
                        alternative_source_sha256=sha_text(applied.source),
                        source_distinct=applied.source != source,
                        training_returncode=checked.returncode,
                        training_stdout=checked.stdout[-12000:],
                        training_stderr=checked.stderr[-4000:],
                    )
                    if checked.returncode == 0 and applied.source != source:
                        query_script = trial / "execute_queries.py"
                        query_script.write_text(
                            "import json\nfrom solver import transform\n"
                            "rows=json.load(open('query_inputs.json'))\n"
                            "print(json.dumps([transform([list(r) for r in grid]) for grid in rows]))\n"
                        )
                        query_inputs = [row["input"] for row in test_rows]
                        (trial / "query_inputs.json").write_text(json.dumps(query_inputs))
                        executed = subprocess.run(
                            ["python3", "execute_queries.py"], cwd=trial,
                            capture_output=True, text=True, timeout=30,
                        )
                        candidates = None
                        if executed.returncode == 0:
                            try:
                                candidates = json.loads(executed.stdout)
                            except json.JSONDecodeError:
                                candidates = None
                        valid_candidates = (
                            isinstance(candidates, list)
                            and len(candidates) == len(query_inputs)
                            and all(
                                isinstance(grid, list) and bool(grid)
                                and all(isinstance(row, list) for row in grid)
                                and all(len(row) == len(grid[0]) for row in grid)
                                and all(isinstance(cell, int) and 0 <= cell <= 9
                                        for row in grid for cell in row)
                                for grid in candidates
                            )
                        )
                        receipt.update(
                            query_input_count=len(query_inputs),
                            query_execution_returncode=executed.returncode,
                            query_execution_stderr=executed.stderr[-4000:],
                            query_candidates_valid=valid_candidates,
                        )
                        if valid_candidates:
                            receipt.update(status="accepted_training_verified_distinct_query_valid", accepted=True)
                            (out / "alternative_solver.py").write_text(applied.source)
                            atomic_json(out / "query_predictions.json", {
                                "schema": "opencode-second-guess-query-predictions-v1",
                                "task_id": args.task_id,
                                "query_labels_used": False,
                                "candidates": candidates,
                            })
                        else:
                            receipt["status"] = "alternative_query_execution_invalid"
                    else:
                        receipt["status"] = "alternative_failed_training_or_distinctness"
        atomic_json(out / "result.json", receipt)
    except BaseException as exc:
        atomic_json(out / "result.json", {
            "schema": "opencode-second-guess-direct-text-result-v1",
            "status": "request_failed",
            "finished_unix": time.time(),
            "seconds": time.time() - started,
            "source_sha256": sha_text(source),
            "query_labels_used": False,
            "tools_supplied": False,
            "error": f"{type(exc).__name__}: {exc}",
            "accepted": False,
        })
        raise


if __name__ == "__main__":
    main()
