#!/usr/bin/env python3
"""Evaluation harness for Qwen3.8-27B on ARC with model-driven internal AIRV and ARC tools."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_scripts_dir = str(ROOT / "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from src.modules.tempo_arc_parse import parse_explicit_grid_attempts  # noqa: E402
from src.modules.arc_tools import (  # noqa: E402
    GEOM_TRANSFORMS,
    airv_predict,
    all_dihedrals,
    bounding_box,
    color_counts,
    color_map,
    crop_to_bbox,
    find_objects,
    grid_shape,
    identity,
    is_valid_grid,
    print_diff,
    print_grid,
    replace_color,
    rot90,
    rot180,
    rot270,
    to_comma,
    to_list,
    to_np,
    to_space,
    to_str,
    unique_colors,
    verify_rule,
)
from qwen38_arc_session_report import write_report  # noqa: E402

HARD10_TASK_IDS = [
    "task_11",
    "task_20",
    "task_21",
    "task_24",
    "task_34",
    "task_37",
    "task_40",
    "task_82",
    "task_87",
    "task_94",
]

SYSTEM_PROMPT = """You solve ARC-AGI grid transformation puzzles.
Each color is an integer 0-9. Grids are 2D arrays of integers.
The same underlying transformation rule maps every training input grid to its output grid.

You have the tool `run_python` to test candidate hypotheses and transform functions in Python.
The execution environment preloads:
- `TRAIN`: list of {"input": 2D list, "output": 2D list}
- `TEST_INPUT`: 2D list of the test input grid
- `train_pairs`: list of (input, output) 2D lists
- `test_input`: 2D list
- `np_train`: list of {"input": np.ndarray, "output": np.ndarray}
- `np_test`: np.ndarray of test input
- `np_train_pairs`: list of (np_input, np_output)
- `get_pair(i)` and `get_np_pair(i)`
- `numpy as np`, `scipy.ndimage as ndi`, `Counter`, `defaultdict`, `deque`, `itertools`, `math`, `copy`

Recommended solving pattern:
1. Write a candidate `transform(grid)` function in Python.
2. Verify that `transform(p['input']) == p['output']` across ALL training pairs in `TRAIN`.
3. If it fails on any example, print diffs or intermediate values to debug your logic.
4. Once your transform succeeds on all training pairs, execute `transform(TEST_INPUT)` and print the result.
5. Provide your final answer as JSON. You may output a single 2D grid:
   ```json
   [[1, 0, 2],
    [1, 0, 2]]
   ```
   Or your top 2 candidate attempts (for top-2 competition scoring):
   ```json
   {
     "attempt_1": [[1, 0, 2], [1, 0, 2]],
     "attempt_2": [[1, 0, 3], [1, 0, 3]]
   }
   ```
Do not wrap the final JSON in unnecessary prose."""

RUN_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Run a local Python snippet with no internet. Print results to stdout.\n"
            "Preloaded variables: TRAIN, TEST_INPUT, train_pairs, test_input, np_train, np_test, np_train_pairs, "
            "get_pair(i), get_np_pair(i), numpy (np), scipy.ndimage (ndi), Counter, defaultdict, deque, itertools, math, copy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute. Print results to stdout.",
                }
            },
            "required": ["code"],
        },
    },
}

TOOL_SCRATCH = Path("/media/jcole75/8T/arc2026-models/qwen38/tool-scratch")

PYTHON_PREAMBLE = """import json, os, sys, copy, math
from collections import Counter, defaultdict, deque
from itertools import combinations, permutations, product
import numpy as np
import scipy.ndimage as ndi

TRAIN = []
TEST_INPUT = []
train_pairs = []
test_input = []
np_train = []
np_test = np.array([])
np_train_pairs = []

try:
    with open("arc_data.json", "r") as _f:
        _d = json.load(_f)
        TRAIN = _d.get("train", [])
        TEST_INPUT = _d.get("test_input", [])
        train_pairs = [(p.get("input"), p.get("output")) for p in TRAIN if "input" in p and "output" in p]
        test_input = TEST_INPUT
        np_train = [{"input": np.array(p["input"], dtype=int), "output": np.array(p["output"], dtype=int)} for p in TRAIN if "input" in p and "output" in p]
        np_test = np.array(TEST_INPUT, dtype=int)
        np_train_pairs = [(p["input"], p["output"]) for p in np_train]
except Exception:
    pass

def get_pair(idx): return train_pairs[idx]
def get_np_pair(idx): return np_train_pairs[idx]
"""


def format_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def build_user_prompt(task: dict[str, Any], test_index: int) -> str:
    parts = ["Training examples:"]
    for idx, pair in enumerate(task["train"], start=1):
        inp = pair["input"]
        out = pair["output"]
        r_in, c_in = len(inp), len(inp[0]) if inp else 0
        r_out, c_out = len(out), len(out[0]) if out else 0
        parts.append(f"\nExample {idx} input (shape {r_in}x{c_in}):")
        parts.append(format_grid(inp))
        parts.append(f"Example {idx} output (shape {r_out}x{c_out}):")
        parts.append(format_grid(out))
    test_input = task["test"][test_index]["input"]
    r_test, c_test = len(test_input), len(test_input[0]) if test_input else 0
    parts.append(f"\nTest input (shape {r_test}x{c_test}):")
    parts.append(format_grid(test_input))
    parts.append("\nTest output:")
    return "\n".join(parts)


def setup_tool_environment(task: dict[str, Any], test_index: int) -> None:
    TOOL_SCRATCH.mkdir(parents=True, exist_ok=True)
    data = {
        "train": [
            {"input": pair.get("input"), "output": pair.get("output")}
            for pair in task.get("train", [])
        ],
        "test_input": task.get("test", [])[test_index].get("input") if task.get("test") else [],
    }
    (TOOL_SCRATCH / "arc_data.json").write_text(json.dumps(data))


def wait_for_server(base_url: str, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    health = base_url.rstrip("/") + "/health"
    last_error = "server did not become ready"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(2)
    raise RuntimeError(f"llama-server not ready at {health}: {last_error}")


def run_python(code: str, timeout_s: float = 30.0) -> str:
    TOOL_SCRATCH.mkdir(parents=True, exist_ok=True)
    script_path = TOOL_SCRATCH / "snippet.py"
    full_code = PYTHON_PREAMBLE + "\n" + code
    script_path.write_text(full_code)
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(TOOL_SCRATCH),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        if proc.returncode != 0:
            return (f"Process exited with code {proc.returncode}\n" f"STDOUT:\n{out}\n" f"STDERR:\n{err}").strip()
        if err:
            return f"{out}\nSTDERR:\n{err}".strip()
        return out or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {timeout_s}s"
    except Exception as exc:  # noqa: BLE001
        return f"Execution error: {exc}"


def execute_tool_call(call: dict[str, Any]) -> str:
    func = call.get("function") or {}
    name = func.get("name")
    args_str = func.get("arguments") or "{}"
    if name != "run_python":
        return f"Unknown tool {name}"
    try:
        args = json.loads(args_str) if isinstance(args_str, str) else args_str
    except Exception as exc:  # noqa: BLE001
        return f"Invalid JSON arguments: {exc}"
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return "Missing code argument"
    return run_python(code)


def http_json(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 1800,
    max_retries: int = 4,
    retry_delay_s: float = 3.0,
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as response:
                body = response.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {exc.code}: {body}")
            if exc.code == 500 and attempt < max_retries:
                time.sleep(retry_delay_s * (2 ** (attempt - 1)))
                continue
            raise last_error from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(retry_delay_s * (2 ** (attempt - 1)))
                continue
            raise RuntimeError(f"Request failed to {url} after {attempt} attempts: {exc}") from exc

    raise last_error or RuntimeError(f"Request failed to {url}")


def chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 24576,
    timeout_s: float = 1800,
    reasoning_effort: str = "xhigh",
    reasoning_budget: int = 16384,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if reasoning_budget != -1:
        payload["reasoning_budget"] = reasoning_budget
        payload["reasoning_budget_tokens"] = reasoning_budget
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return http_json(url, payload, timeout_s=timeout_s)


def run_chat_with_tools(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 24576,
    timeout_s: float = 1800,
    reasoning_effort: str = "xhigh",
    reasoning_budget: int = 16384,
    tools: list[dict[str, Any]] | None = None,
    max_tool_rounds: int = 12,
) -> tuple[dict[str, Any], str, str, dict[str, Any], list[dict[str, Any]]]:
    messages = list(messages)
    trace: list[dict[str, Any]] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last: dict[str, Any] = {}
    content = ""
    reasoning = ""

    for round_idx in range(max_tool_rounds):
        try:
            last = chat_completion(
                base_url,
                messages,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                tools=tools,
            )
        except RuntimeError as exc:
            err_msg = str(exc)
            if "500" in err_msg or "tool call arguments" in err_msg.lower():
                print(f"  [Tool recovery turn {round_idx+1}] Retrying after server error: {err_msg}")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call could not be parsed. "
                            "Please write clean Python code using preloaded variables (`TRAIN`, `TEST_INPUT`). "
                            "Do not embed large raw grid literals inside the tool call arguments."
                        ),
                    }
                )
                try:
                    last = chat_completion(
                        base_url,
                        messages,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                        reasoning_effort=reasoning_effort,
                        reasoning_budget=reasoning_budget,
                        tools=tools,
                    )
                except Exception as inner_exc:  # noqa: BLE001
                    print(f"  [Tool recovery failed]: {inner_exc}")
                    raise
            else:
                raise

        usage = last.get("usage") or {}
        for key in usage_total:
            try:
                usage_total[key] += int(usage.get(key) or 0)
            except (TypeError, ValueError):
                pass

        choice = (last.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        content, reasoning = extract_text(last)
        tool_calls = message.get("tool_calls") or []

        if finish_reason != "tool_calls" or not tool_calls:
            break

        messages.append(message)
        for call in tool_calls:
            output = execute_tool_call(call)
            func = call.get("function") or {}
            name = func.get("name")
            args_str = func.get("arguments") or ""
            trace.append(
                {
                    "name": name,
                    "arguments": args_str,
                    "output": output,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or name,
                    "content": output,
                }
            )
            p_tok = usage_total.get("prompt_tokens", 0)
            c_tok = usage_total.get("completion_tokens", 0)
            t_tok = usage_total.get("total_tokens", 0)
            pct = (t_tok / max(max_tokens, 1)) * 100
            print(
                f"    [tool round {round_idx+1}] called `{name}` | tokens: prompt={p_tok} comp={c_tok} total={t_tok}/{max_tokens} ({pct:.1f}%)",
                flush=True,
            )

    if messages and messages[-1].get("role") == "tool":
        try:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool execution complete. Based on all verification results above, "
                        "please output your final test grid now as JSON (e.g. [[...], [...]] or {\"attempt_1\": [...], \"attempt_2\": [...]})."
                    ),
                }
            )
            last = chat_completion(
                base_url,
                messages,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                tools=None,
            )
            usage = last.get("usage") or {}
            for key in usage_total:
                try:
                    usage_total[key] += int(usage.get(key) or 0)
                except (TypeError, ValueError):
                    pass
            content, reasoning = extract_text(last)
        except Exception as exc:
            print(f"Warning: final completion turn error: {exc}")

    return last, content, reasoning, usage_total, trace


def _balanced_chunks(text: str, open_ch: str = "{", close_ch: str = "}") -> list[str]:
    chunks = []
    stack = []
    start = None
    for idx, char in enumerate(text):
        if char == open_ch:
            if not stack:
                start = idx
            stack.append(char)
        elif char == close_ch and stack:
            stack.pop()
            if not stack and start is not None:
                chunks.append(text[start : idx + 1])
                start = None
    return chunks


def parse_attempts_from_text(
    text: Any,
) -> tuple[list[list[int]] | None, list[list[int]] | None]:
    """Parse an explicit final JSON submission, never arbitrary code or prose."""
    return parse_explicit_grid_attempts(text)


def grids_equal(left: Any, right: Any) -> bool:
    if not isinstance(left, list) or not isinstance(right, list):
        return False
    if len(left) != len(right):
        return False
    for left_row, right_row in zip(left, right):
        if not isinstance(left_row, list) or not isinstance(right_row, list):
            return False
        if len(left_row) != len(right_row):
            return False
        if [int(cell) for cell in left_row] != [int(cell) for cell in right_row]:
            return False
    return True


def extract_text(result: dict[str, Any]) -> tuple[str, str]:
    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    return content, reasoning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument(
        "--challenges",
        default=str(ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_challenges.json"),
    )
    parser.add_argument(
        "--solutions",
        default=str(ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_solutions.json"),
    )
    parser.add_argument("--task-ids", default=",".join(HARD10_TASK_IDS))
    parser.add_argument(
        "--output",
        default="/media/jcole75/8T/arc2026-models/qwen38/eval/arc15_hard10_qwen38_27b_xhigh_tools_model_airv.json",
    )
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--wait-s", type=float, default=180)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument(
        "--reasoning-budget",
        type=int,
        default=16384,
        help="Force end-of-thinking after this many tokens. -1 disables.",
    )
    parser.add_argument("--no-tools", action="store_true", help="Disable tool calling.")
    parser.add_argument("--max-tool-rounds", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    challenges = json.loads(Path(args.challenges).read_text())
    solutions = json.loads(Path(args.solutions).read_text())
    wait_for_server(args.base_url, args.wait_s)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    completed_queries: set[tuple[str, int]] = set()

    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            if isinstance(existing, dict) and "records" in existing:
                records = existing["records"]
                for r in records:
                    completed_queries.add((r["task_id"], r["test_index"]))
                print(f"Resuming evaluation: loaded {len(records)} completed queries from {out_path}")
        except Exception as exc:
            print(f"Warning: could not read existing output file for resume: {exc}")

    task_correct_top1 = 0
    task_correct_top2 = 0
    query_correct_top1 = 0
    query_correct_top2 = 0
    query_total = 0
    started = time.time()

    print(f"Starting model-driven AIRV eval on {len(task_ids)} tasks (1 prompt per query)")

    for task_id in task_ids:
        task = challenges[task_id]
        gold_list = solutions[task_id]
        query_hits_top1 = []
        query_hits_top2 = []

        for test_index, gold in enumerate(gold_list):
            query_total += 1
            if (task_id, test_index) in completed_queries:
                rec = next((r for r in records if r["task_id"] == task_id and r["test_index"] == test_index), None)
                if rec:
                    hit1 = bool(rec.get("top1_correct"))
                    hit2 = bool(rec.get("top2_correct") or rec.get("correct"))
                    query_hits_top1.append(hit1)
                    query_hits_top2.append(hit2)
                    if hit1:
                        query_correct_top1 += 1
                    if hit2:
                        query_correct_top2 += 1
                    print(f"{task_id}[{test_index}] (already completed - SKIPPED) top1={'HIT' if hit1 else 'MISS'}, top2={'HIT' if hit2 else 'MISS'}")
                    continue

            setup_tool_environment(task, test_index)
            prompt = build_user_prompt(task, test_index)
            t0 = time.time()
            error = None
            content = ""
            reasoning = ""
            usage: dict[str, Any] = {}
            tool_trace: list[dict[str, Any]] = []
            attempt_1 = None
            attempt_2 = None

            try:
                _result, content, reasoning, usage, tool_trace = run_chat_with_tools(
                    args.base_url,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=args.max_tokens,
                    timeout_s=args.timeout_s,
                    reasoning_effort=args.reasoning_effort,
                    reasoning_budget=args.reasoning_budget,
                    tools=None if args.no_tools else [RUN_PYTHON_TOOL],
                    max_tool_rounds=1 if args.no_tools else args.max_tool_rounds,
                )
                attempt_1, attempt_2 = parse_attempts_from_text(content)
                if attempt_1 is None:
                    error = "no explicit final JSON grid"
            except Exception as exc:  # noqa: BLE001
                error = str(exc)

            elapsed = time.time() - t0
            hit_top1 = grids_equal(attempt_1, gold)
            hit_top2 = hit_top1 or grids_equal(attempt_2, gold)
            best_pred = attempt_1 if hit_top1 else (attempt_2 if grids_equal(attempt_2, gold) else attempt_1)

            if hit_top1:
                query_correct_top1 += 1
            if hit_top2:
                query_correct_top2 += 1

            query_hits_top1.append(hit_top1)
            query_hits_top2.append(hit_top2)

            rec = {
                "task_id": task_id,
                "test_index": test_index,
                "correct": hit_top2,
                "top1_correct": hit_top1,
                "top2_correct": hit_top2,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                "pred": best_pred or attempt_1,
                "gold": gold,
                "gold_shape": [len(gold), len(gold[0]) if gold else 0],
                "pred_shape": (
                    [len(best_pred), len(best_pred[0])]
                    if best_pred
                    else (
                        [len(attempt_1), len(attempt_1[0])]
                        if attempt_1
                        else None
                    )
                ),
                "seconds": round(elapsed, 2),
                "error": error,
                "usage": usage,
                "content": content,
                "reasoning": reasoning,
                "prompt": prompt,
                "tool_trace": tool_trace,
            }
            records.append(rec)
            completed_queries.add((task_id, test_index))

            # Incremental save
            try:
                temp_payload = {"records": records}
                out_path.write_text(json.dumps(temp_payload, indent=2))
            except Exception:
                pass

            p_tok = usage.get("prompt_tokens", 0)
            c_tok = usage.get("completion_tokens", 0)
            t_tok = usage.get("total_tokens", 0)
            pct = (t_tok / max(args.max_tokens, 1)) * 100
            print(
                f"{task_id}[{test_index}] {'HIT' if hit_top2 else 'MISS'} "
                f"(top1={'HIT' if hit_top1 else 'MISS'}, top2={'HIT' if hit_top2 else 'MISS'}) "
                f"{elapsed:.1f}s pred1={grid_shape(attempt_1)} pred2={grid_shape(attempt_2)} "
                f"gold={grid_shape(gold)} tools={len(tool_trace)} | "
                f"tokens: prompt={p_tok} comp={c_tok} total={t_tok}/{args.max_tokens} ({pct:.1f}%)",
                flush=True,
            )

        if query_hits_top1 and all(query_hits_top1):
            task_correct_top1 += 1
        if query_hits_top2 and all(query_hits_top2):
            task_correct_top2 += 1

    summary = {
        "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
        "split": "arc15_hard10",
        "mode": "model_driven_airv",
        "task_ids": task_ids,
        "tasks": len(task_ids),
        "task_exact": task_correct_top2,
        "task_accuracy": task_correct_top2 / max(len(task_ids), 1),
        "task_exact_top1": task_correct_top1,
        "task_accuracy_top1": task_correct_top1 / max(len(task_ids), 1),
        "queries": query_total,
        "query_exact": query_correct_top2,
        "query_accuracy": query_correct_top2 / max(query_total, 1),
        "query_exact_top1": query_correct_top1,
        "query_accuracy_top1": query_correct_top1 / max(query_total, 1),
        "elapsed_s": round(time.time() - started, 2),
        "reasoning_effort": args.reasoning_effort,
        "reasoning_budget": args.reasoning_budget,
        "max_tokens": args.max_tokens,
        "base_url": args.base_url,
        "tools_enabled": not args.no_tools,
        "max_tool_rounds": 0 if args.no_tools else args.max_tool_rounds,
    }
    payload = {"summary": summary, "records": records}
    out_path.write_text(json.dumps(payload, indent=2))
    report_paths = write_report(
        payload,
        challenges=challenges,
        solutions=solutions,
        output_json=out_path,
        source=str(out_path),
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")
    for key, path in report_paths.items():
        print(f"wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
