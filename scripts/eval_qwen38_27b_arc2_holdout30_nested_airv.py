#!/usr/bin/env python3
"""Nested AIRV evaluation on ARC-AGI-2 Holdout 30 with Qwen3.8-27B and ARC tools on GH200."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import select
import subprocess
import sys
import threading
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

from src.modules.tempo_arc_parse import (  # noqa: E402
    parse_explicit_grid_attempts,
    parse_grid_from_text,
)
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

SYSTEM_PROMPT = """You solve ARC-AGI grid transformation puzzles.
Each color is an integer 0-9. Grids are 2D arrays of integers.
The same underlying transformation rule maps every training input grid to its output grid.

You have a stateful Python REPL tool `run_python` to analyze data, manipulate NumPy arrays, and test candidate transform functions. Definitions and variables persist across tool calls for this task/view.
The execution environment preloads the current task in multiple convenient formats:
- Lists: `TRAIN` (list of {'input': 2D list, 'output': 2D list}), `TEST_INPUT`, `train_pairs`, `test_input`, `get_pair(i)`
- NumPy: `np_train` (list of {'input': np.ndarray, 'output': np.ndarray}), `np_test`, `np_train_pairs`, `get_np_pair(i)`
- String Rows: `str_train` / `str_test` (compact digit strings), `space_train` / `space_test` (space-separated), `comma_train` / `comma_test` (comma-separated)
- Preloaded ARC Tools & Helpers:
  * Formats: `to_list(g)`, `to_np(g)`, `to_str(g)`, `to_space(g)`, `to_comma(g)`
  * Visuals & Diffs: `print_grid(g, mode='compact'|'space'|'comma')`, `print_diff(g1, g2)`
  * Geometry: `rot90(g)`, `rot180(g)`, `rot270(g)`, `hmirror(g)`, `vmirror(g)`, `dmirror(g)`, `cmirror(g)`, `all_dihedrals(g)`
  * Color & Objects: `color_counts(g)`, `unique_colors(g)`, `replace_color(g, old, new)`, `color_map(g, dict)`, `find_objects(g, connectivity=4|8, background=0)`
  * Invariant Verification: `verify_rule(transform_fn, TRAIN, check_geom=True)` -> verifies transform across all training pairs AND tests across 4 rotations & flips
  * Self-AIRV Voting: `airv_predict(transform_fn, TEST_INPUT, TRAIN)` -> runs internal AIRV across rotations, tests training pairs on each view, and returns candidate top predictions!

Recommended solving pattern:
1. Analyze dimensions, color palettes, background, symmetry, objects, and coordinate rules across `TRAIN` / `np_train`.
2. Write a candidate `transform(grid)` function in Python (using standard Python, NumPy, SciPy, or `arc_tools`).
3. Verify your candidate transform across ALL training pairs AND test geometric/color invariance:
   ```python
   ok, report = verify_rule(transform, TRAIN, check_geom=True)
   print(report)
   ```
4. If a candidate fails or shows partial invariance, inspect `print_diff(transform(inp), out)` or adjust your logic.
5. You can use `airv_predict(transform, TEST_INPUT, TRAIN)` to test invariance across all rotations and vote on top candidates.
6. Once a candidate is ready, call `commit_candidate(transform)`; it verifies the training pairs, runs AIRV, and emits machine-readable top-2 predictions.
7. Provide your final answer as JSON. You may output a single 2D grid:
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
            "Run a Python snippet in a stateful per-task REPL with no internet. Definitions persist across calls; print results to stdout.\n"
            "Preloaded data: TRAIN, TEST_INPUT, train_pairs, test_input, np_train, np_test, np_train_pairs, "
            "str_train/test, space_train/test, comma_train/test, get_pair(i), get_np_pair(i).\n"
            "Preloaded tools: to_list, to_np, to_str, to_space, to_comma, grid_shape, print_grid, print_diff, "
            "rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror, all_dihedrals, color_counts, unique_colors, "
            "replace_color, color_map, bounding_box, crop_to_bbox, find_objects, verify_rule, airv_predict, commit_candidate, "
            "numpy (np), scipy.ndimage (ndi), Counter, defaultdict, deque, itertools, math, copy."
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


def get_python_preamble(root_path: Path) -> str:
    template = """import json, os, sys, copy, math
from collections import Counter, defaultdict, deque
from itertools import combinations, permutations, product
import numpy as np
import scipy.ndimage as ndi

sys.path.insert(0, "__ROOT_PATH__")
try:
    from src.modules.arc_tools import (
        to_list, to_np, to_str, to_space, to_comma, grid_shape, is_valid_grid,
        print_grid, print_diff, identity, rot90, rot180, rot270, hmirror, vmirror,
        dmirror, cmirror, GEOM_TRANSFORMS, all_dihedrals, color_counts, unique_colors,
        replace_color, color_map, bounding_box, crop_to_bbox, find_objects,
        verify_rule, airv_predict
    )
except ImportError:
    pass

TRAIN = []
TEST_INPUT = []
train_pairs = []
test_input = []
np_train = []
np_test = np.array([])
np_train_pairs = []
str_train = []
str_test = []
space_train = []
space_test = []
comma_train = []
comma_test = []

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
        str_train = [{"input": ["".join(str(c) for c in r) for r in p["input"]], "output": ["".join(str(c) for c in r) for r in p["output"]]} for p in TRAIN if "input" in p and "output" in p]
        str_test = ["".join(str(c) for c in r) for r in TEST_INPUT]
        space_train = [{"input": [" ".join(str(c) for c in r) for r in p["input"]], "output": [" ".join(str(c) for c in r) for r in p["output"]]} for p in TRAIN if "input" in p and "output" in p]
        space_test = [" ".join(str(c) for c in r) for r in TEST_INPUT]
        comma_train = [{"input": [", ".join(str(c) for c in r) for r in p["input"]], "output": [", ".join(str(c) for c in r) for r in p["output"]]} for p in TRAIN if "input" in p and "output" in p]
        comma_test = [", ".join(str(c) for c in r) for r in TEST_INPUT]
except Exception:
    pass

def get_pair(idx): return train_pairs[idx]
def get_np_pair(idx): return np_train_pairs[idx]

def commit_candidate(transform, name="candidate"):
    try:
        ok, report = verify_rule(transform, TRAIN, check_geom=True)
        if not ok:
            print("CANDIDATE_BASE_OK=false")
            print("CANDIDATE_REPORT=" + report.replace("\\n", " | "))
            return False
        direct = to_list(transform(TEST_INPUT))
        airv = airv_predict(transform, TEST_INPUT, TRAIN)
        att1 = airv.get("attempt_1") or direct
        att2 = airv.get("attempt_2") or att1
        print("CANDIDATE_BASE_OK=true")
        print("CANDIDATE_NAME=" + str(name))
        print("CANDIDATE_PRED=" + json.dumps(direct, separators=(",", ":")))
        print("CANDIDATE_ATTEMPT_1=" + json.dumps(att1, separators=(",", ":")))
        print("CANDIDATE_ATTEMPT_2=" + json.dumps(att2, separators=(",", ":")))
        print("CANDIDATE_REPORT=" + report.replace("\\n", " | "))
        return True
    except Exception as exc:
        print("CANDIDATE_BASE_OK=false")
        print("CANDIDATE_ERROR=" + repr(exc))
        return False
"""
    return template.replace("__ROOT_PATH__", str(root_path))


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


def transform_task(
    task: dict[str, Any],
    transform_fn: Callable[[list[list[int]]], list[list[int]]],
) -> dict[str, Any]:
    transformed_train = []
    for pair in task.get("train", []):
        transformed_train.append(
            {
                "input": transform_fn(pair["input"]),
                "output": transform_fn(pair["output"]),
            }
        )
    transformed_test = []
    for pair in task.get("test", []):
        test_item = {"input": transform_fn(pair["input"])}
        if "output" in pair and pair["output"] is not None:
            test_item["output"] = transform_fn(pair["output"])
        transformed_test.append(test_item)
    return {"train": transformed_train, "test": transformed_test}


def setup_tool_environment(task: dict[str, Any], test_index: int, scratch_dir: Path) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "train": [
            {"input": pair.get("input"), "output": pair.get("output")}
            for pair in task.get("train", [])
        ],
        "test_input": task.get("test", [])[test_index].get("input") if task.get("test") else [],
    }
    (scratch_dir / "arc_data.json").write_text(json.dumps(data))


_PYTHON_WORKER_LOOP = r'''
import contextlib as _contextlib
import io as _io
import json as _json
import traceback as _traceback

_worker_ns = globals()
for _raw in sys.stdin:
    try:
        _req = _json.loads(_raw)
        _out = _io.StringIO()
        _err = _io.StringIO()
        _result = {"ok": True}
        try:
            with _contextlib.redirect_stdout(_out), _contextlib.redirect_stderr(_err):
                exec(str(_req.get("code", "")), _worker_ns, _worker_ns)
        except BaseException as _exc:
            _result["ok"] = False
            _result["error"] = f"{type(_exc).__name__}: {_exc}"
            _result["traceback"] = _traceback.format_exc(limit=8)
        _result["stdout"] = _out.getvalue()
        _result["stderr"] = _err.getvalue()
        print(_json.dumps(_result), flush=True)
    except BaseException as _exc:
        print(_json.dumps({"ok": False, "error": f"worker: {type(_exc).__name__}: {_exc}"}), flush=True)
'''


def _cap_tool_output(text: str, limit: int = 14000) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text or "(no output)"
    head = min(3000, limit // 3)
    return text[:head] + "\n...[tool output truncated]...\n" + text[-(limit - head - 34):]


class PersistentPythonSession:
    """One isolated, stateful Python namespace per task and outer view."""

    def __init__(self, scratch_dir: Path, root_path: Path):
        scratch_dir.mkdir(parents=True, exist_ok=True)
        worker_source = get_python_preamble(root_path) + "\n" + _PYTHON_WORKER_LOOP
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", worker_source],
            cwd=str(scratch_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def run(self, code: str, timeout_s: float = 30.0) -> str:
        if self.proc.poll() is not None or self.proc.stdin is None or self.proc.stdout is None:
            return "Execution error: persistent Python worker is not running"
        try:
            self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
            if not ready:
                self.proc.kill()
                return f"Execution timed out after {timeout_s}s"
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                return _cap_tool_output(f"Execution error: worker exited\n{err}")
            result = json.loads(line)
            out = str(result.get("stdout") or "").strip()
            err = str(result.get("stderr") or "").strip()
            if not result.get("ok"):
                out = f"{out}\n{result.get('error', 'execution failed')}\n{result.get('traceback', '')}".strip()
            if err:
                out = f"{out}\nSTDERR:\n{err}".strip()
            return _cap_tool_output(out)
        except Exception as exc:  # noqa: BLE001
            return f"Execution error: {exc}"

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                stream.close()


def run_python_in_dir(code: str, scratch_dir: Path, root_path: Path, timeout_s: float = 30.0) -> str:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    script_path = scratch_dir / "snippet.py"
    preamble = get_python_preamble(root_path)
    full_code = preamble + "\n" + code
    script_path.write_text(full_code)
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(scratch_dir),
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


def execute_tool_call(
    call: dict[str, Any],
    scratch_dir: Path,
    root_path: Path,
    session: PersistentPythonSession | None = None,
) -> str:
    func = call.get("function") or {}
    name = func.get("name")
    args_str = func.get("arguments") or "{}"
    if name != "run_python":
        return f"Unknown tool '{name}'"
    try:
        args = json.loads(args_str) if isinstance(args_str, str) else args_str
    except Exception as exc:  # noqa: BLE001
        return f"Invalid JSON arguments: {exc}"
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return "Missing 'code' argument"
    if session is None:
        session = PersistentPythonSession(scratch_dir, root_path)
        try:
            return session.run(code)
        finally:
            session.close()
    return session.run(code)


def http_json(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 1800,
    max_retries: int = 4,
    retry_delay_s: float = 2.0,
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
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return http_json(url, payload, timeout_s=timeout_s)


def run_chat_with_tools(
    base_url: str,
    messages: list[dict[str, Any]],
    scratch_dir: Path,
    root_path: Path,
    *,
    task_id_info: str = "",
    max_tokens: int = 24576,
    timeout_s: float = 1800,
    reasoning_effort: str = "xhigh",
    reasoning_budget: int = 16384,
    tools: list[dict[str, Any]] | None = None,
    max_tool_rounds: int = 12,
    forced_verification_retries: int = 0,
    session: PersistentPythonSession | None = None,
) -> tuple[dict[str, Any], str, str, dict[str, Any], list[dict[str, Any]]]:
    messages = list(messages)
    trace: list[dict[str, Any]] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last: dict[str, Any] = {}
    content = ""
    reasoning = ""

    forced_verification_retries = max(0, int(forced_verification_retries))
    forced_retries_used = 0
    forced_rounds_added = 0
    force_retry_pending = False

    def append_forced_retry(reason: str) -> None:
        nonlocal forced_retries_used, forced_rounds_added, force_retry_pending
        if forced_retries_used >= forced_verification_retries:
            return
        forced_retries_used += 1
        forced_rounds_added += 1
        force_retry_pending = True
        trace.append(
            {
                "event": "forced_verification_retry",
                "retry_index": forced_retries_used,
                "reason": reason,
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Forced verification-repair turn {forced_retries_used}/"
                    f"{forced_verification_retries}: the previous Python tool result "
                    "reported a verification failure or execution error. Do not give "
                    "a final answer yet. Repair the transform, rerun verify_rule on "
                    "all training pairs (and geometric checks when requested), then "
                    "call run_python again with the repaired candidate."
                ),
            }
        )

    round_idx = 0
    # The normal ceiling is extended only when a failure actually schedules a
    # forced repair turn; without a failure, max_tool_rounds is unchanged.
    while round_idx < max_tool_rounds + forced_rounds_added:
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
                except Exception:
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
            if force_retry_pending:
                force_retry_pending = False
                append_forced_retry("model stopped after the forced repair prompt")
                round_idx += 1
                continue
            break

        messages.append(message)
        round_failed_verification = False
        for call in tool_calls:
            output = execute_tool_call(call, scratch_dir, root_path, session=session)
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
            lower_output = str(output).lower()
            if (
                "failed on base training pairs" in lower_output
                or "candidate_base_ok=false" in lower_output
                or "equivariant: false" in lower_output
                or "traceback (most recent call last)" in lower_output
                or "process exited with code 1" in lower_output
            ):
                round_failed_verification = True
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
            tag = f"[{task_id_info} tool #{round_idx+1}]" if task_id_info else f"[tool round {round_idx+1}]"
            print(
                f"    {tag} called `{name}` | tokens: prompt={p_tok} comp={c_tok} total={t_tok}/{max_tokens} ({pct:.1f}%)",
                flush=True,
            )

        if round_failed_verification:
            append_forced_retry("tool output contained a verification failure or execution error")
        else:
            force_retry_pending = False
        round_idx += 1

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
        except Exception:
            pass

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
    return parse_explicit_grid_attempts(text)


def parse_committed_candidates(
    tool_trace: list[dict[str, Any]],
) -> tuple[list[list[int]] | None, list[list[int]] | None]:
    """Read the machine-readable candidates emitted by commit_candidate."""
    for item in reversed(tool_trace):
        output = str(item.get("output") or "")
        if "CANDIDATE_BASE_OK=true" not in output:
            continue
        values: dict[str, Any] = {}
        for line in output.splitlines():
            if line.startswith("CANDIDATE_ATTEMPT_1="):
                values["attempt_1"] = line.split("=", 1)[1]
            elif line.startswith("CANDIDATE_ATTEMPT_2="):
                values["attempt_2"] = line.split("=", 1)[1]
        try:
            att1 = parse_grid_from_text(json.loads(values["attempt_1"])) if "attempt_1" in values else None
            att2 = parse_grid_from_text(json.loads(values["attempt_2"])) if "attempt_2" in values else None
            if att1 is not None:
                return att1, att2 or att1
            if att2 is not None:
                return att2, att2
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None, None


def vote_top2_predictions(
    canonical_candidates: list[list[list[int]] | None],
) -> tuple[list[list[int]] | None, list[list[int]] | None, dict[str, Any]]:
    valid_grids = [
        g
        for g in canonical_candidates
        if isinstance(g, list) and g and isinstance(g[0], list) and g[0]
    ]
    if not valid_grids:
        return None, None, {
            "vote_counts": {},
            "total_valid_views": 0,
            "unique_candidates": 0,
        }

    counts: dict[str, int] = {}
    key_to_grid: dict[str, list[list[int]]] = {}
    first_seen: dict[str, int] = {}

    for idx, g in enumerate(valid_grids):
        k = json.dumps(g)
        if k not in counts:
            counts[k] = 0
            key_to_grid[k] = g
            first_seen[k] = idx
        counts[k] += 1

    sorted_keys = sorted(counts.keys(), key=lambda k: (-counts[k], first_seen[k]))
    attempt_1 = key_to_grid[sorted_keys[0]]
    attempt_2 = (
        key_to_grid[sorted_keys[1]]
        if len(sorted_keys) > 1
        else key_to_grid[sorted_keys[0]]
    )

    info = {
        "vote_counts": {k: counts[k] for k in sorted_keys},
        "unique_candidates": len(sorted_keys),
        "total_valid_views": len(valid_grids),
        "attempt_1_votes": counts[sorted_keys[0]],
        "attempt_2_votes": (
            counts[sorted_keys[1]]
            if len(sorted_keys) > 1
            else counts[sorted_keys[0]]
        ),
    }
    return attempt_1, attempt_2, info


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


def evaluate_single_view_rollout(
    task_id: str,
    task: dict[str, Any],
    test_index: int,
    gold: Any,
    view_name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scratch_dir = Path(args.scratch_root) / f"scratch_{task_id}_{test_index}_{view_name}"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    root_path = Path(args.root_path)

    fwd_fn, inv_fn = GEOM_TRANSFORMS[view_name]
    aug_task = transform_task(task, fwd_fn)
    setup_tool_environment(aug_task, test_index, scratch_dir)
    session = PersistentPythonSession(scratch_dir, root_path)
    prompt = build_user_prompt(aug_task, test_index)
    t0 = time.time()
    view_error = None
    content = ""
    reasoning = ""
    usage: dict[str, Any] = {}
    tool_trace: list[dict[str, Any]] = []
    att1_raw = None
    att2_raw = None
    att1_can = None
    att2_can = None

    try:
        _result, content, reasoning, usage, tool_trace = run_chat_with_tools(
            args.base_url,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            scratch_dir,
            root_path,
            task_id_info=f"{task_id}:{test_index}:{view_name}",
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            reasoning_effort=args.reasoning_effort,
            reasoning_budget=args.reasoning_budget,
            tools=None if args.no_tools else [RUN_PYTHON_TOOL],
            max_tool_rounds=1 if args.no_tools else args.max_tool_rounds,
            forced_verification_retries=0 if args.no_tools else args.forced_verification_retries,
            session=session,
        )
        att1_raw, att2_raw = parse_committed_candidates(tool_trace)
        if att1_raw is None:
            att1_raw, att2_raw = parse_attempts_from_text(content)
        if att1_raw is None:
            view_error = "no committed candidate or explicit final JSON grid"

        if att1_raw is not None:
            try:
                att1_can = inv_fn(att1_raw)
            except Exception as exc:
                view_error = f"Error inverting transform {view_name} att1: {exc}"

        if att2_raw is not None and att2_raw != att1_raw:
            try:
                att2_can = inv_fn(att2_raw)
            except Exception as exc:
                view_error = f"Error inverting transform {view_name} att2: {exc}"

    except Exception as exc:
        view_error = str(exc)
    finally:
        session.close()

    elapsed = time.time() - t0
    view_hit = grids_equal(att1_can, gold) or grids_equal(att2_can, gold)
    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    t_tok = usage.get("total_tokens", 0)
    pct = (t_tok / max(args.max_tokens, 1)) * 100
    print(
        f"  [{task_id}:{test_index} - outer:{view_name}] {'HIT' if view_hit else 'MISS'} "
        f"{elapsed:.1f}s can_shape={grid_shape(att1_can)} tools={len(tool_trace)} | "
        f"tokens: prompt={p_tok} comp={c_tok} total={t_tok}/{args.max_tokens} ({pct:.1f}%)",
        flush=True,
    )
    return {
        "task_id": task_id,
        "test_index": test_index,
        "view": view_name,
        "correct": view_hit,
        "seconds": round(elapsed, 2),
        "raw_att1": att1_raw,
        "raw_att2": att2_raw,
        "canonical_att1": att1_can,
        "canonical_att2": att2_can,
        "raw_shape": grid_shape(att1_raw),
        "canonical_shape": grid_shape(att1_can),
        "error": view_error,
        "usage": usage,
        "content": content,
        "reasoning": reasoning,
        "prompt": prompt,
        "tool_trace": tool_trace,
        "forced_verification_retries": sum(
            1 for item in tool_trace if item.get("event") == "forced_verification_retry"
        ),
    }


def aggregate_query_views(
    task_id: str,
    test_index: int,
    gold: Any,
    view_results: list[dict[str, Any]],
) -> dict[str, Any]:
    canonical_candidates = []
    aggregated_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    total_seconds = 0.0

    for vr in view_results:
        if vr.get("canonical_att1") is not None:
            canonical_candidates.append(vr["canonical_att1"])
        if vr.get("canonical_att2") is not None and vr["canonical_att2"] != vr.get("canonical_att1"):
            canonical_candidates.append(vr["canonical_att2"])
        total_seconds += float(vr.get("seconds") or 0.0)
        u = vr.get("usage") or {}
        for k in aggregated_usage:
            try:
                aggregated_usage[k] += int(u.get(k) or 0)
            except (TypeError, ValueError):
                pass

    attempt_1, attempt_2, voting_info = vote_top2_predictions(canonical_candidates)
    hit_top1 = grids_equal(attempt_1, gold)
    hit_top2 = hit_top1 or grids_equal(attempt_2, gold)
    best_pred = attempt_1 if hit_top1 else (attempt_2 if grids_equal(attempt_2, gold) else attempt_1)
    best_view = next((v for v in view_results if v.get("correct")), None) or (view_results[0] if view_results else {})

    p_tok = aggregated_usage.get("prompt_tokens", 0)
    c_tok = aggregated_usage.get("completion_tokens", 0)
    t_tok = aggregated_usage.get("total_tokens", 0)

    print(
        f"{task_id}[{test_index}] NESTED-AIRV: {'HIT' if hit_top2 else 'MISS'} "
        f"(top1={'HIT' if hit_top1 else 'MISS'}, top2={'HIT' if hit_top2 else 'MISS'}) "
        f"{total_seconds:.1f}s total_view_s unique_cands={voting_info.get('unique_candidates')} "
        f"votes={voting_info.get('vote_counts')} | total_tokens: prompt={p_tok} comp={c_tok} total={t_tok}",
        flush=True,
    )

    return {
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
        "pred_shape": grid_shape(best_pred) or grid_shape(attempt_1),
        "seconds": round(total_seconds, 2),
        "error": best_view.get("error"),
        "usage": aggregated_usage,
        "content": best_view.get("content", ""),
        "reasoning": best_view.get("reasoning", ""),
        "prompt": best_view.get("prompt", ""),
        "tool_trace": best_view.get("tool_trace", []),
        "airv_views": view_results,
        "voting_info": voting_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument(
        "--challenges",
        default=str(ROOT / "dist" / "kaggle-datasets" / "arc2-holdout30-drm-test" / "arc-agi-2_evaluation_holdout30_challenges.json"),
    )
    parser.add_argument(
        "--solutions",
        default=str(ROOT / "dist" / "kaggle-datasets" / "arc2-holdout30-drm-test" / "arc-agi-2_evaluation_holdout30_solutions.json"),
    )
    parser.add_argument("--task-ids", default="all", help="Comma-separated task IDs or 'all'.")
    parser.add_argument(
        "--output",
        default="/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_nested_airv3.json",
    )
    parser.add_argument(
        "--outer-views",
        default="identity,rot90,rot180",
        help="Comma-separated outer geometric augmentations (default: identity,rot90,rot180).",
    )
    parser.add_argument("--parallel-workers", type=int, default=8, help="Number of concurrent worker threads.")
    parser.add_argument("--scratch-root", default="/home/ubuntu/tool-scratch", help="Root directory for tool execution scratch.")
    parser.add_argument("--root-path", default=str(ROOT), help="Project root directory for imports.")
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
    parser.add_argument(
        "--forced-verification-retries",
        type=int,
        default=0,
        help="Mandatory repair turns after verification/tool failures; 0 preserves legacy behavior.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    challenges = json.loads(Path(args.challenges).read_text())
    solutions = json.loads(Path(args.solutions).read_text())
    wait_for_server(args.base_url, args.wait_s)

    if args.task_ids.strip().lower() == "all":
        task_ids = list(challenges.keys())
    else:
        task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]

    outer_views = [v.strip() for v in args.outer_views.split(",") if v.strip()]
    for v in outer_views:
        if v not in GEOM_TRANSFORMS:
            raise ValueError(f"Unknown geometric transform '{v}'. Supported: {list(GEOM_TRANSFORMS.keys())}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".checkpoint.json")

    print(f"Starting Nested-AIRV evaluation on {len(task_ids)} holdout tasks")
    print(f"Outer views: {outer_views} (outer augs = {len(outer_views)})")
    print(f"Parallel workers: {args.parallel_workers} | Scratch root: {args.scratch_root}")

    # Load existing checkpoint if available
    raw_view_results: dict[tuple[str, int], list[dict[str, Any]]] = {}
    completed_rollouts: set[tuple[str, int, str]] = set()
    checkpoint_lock = threading.Lock()

    if ckpt_path.exists():
        try:
            ckpt_data = json.loads(ckpt_path.read_text())
            for item in ckpt_data.get("rollouts", []):
                k = (item["task_id"], item["test_index"])
                raw_view_results.setdefault(k, []).append(item)
                completed_rollouts.add((item["task_id"], item["test_index"], item["view"]))
            print(f"Resuming from checkpoint: loaded {len(completed_rollouts)} completed view rollouts from {ckpt_path}")
        except Exception as exc:
            print(f"Warning: could not load checkpoint from {ckpt_path}: {exc}")

    def save_checkpoint_item(item: dict[str, Any]):
        with checkpoint_lock:
            k = (item["task_id"], item["test_index"])
            raw_view_results.setdefault(k, []).append(item)
            completed_rollouts.add((item["task_id"], item["test_index"], item["view"]))
            try:
                flat_rollouts = [r for sublist in raw_view_results.values() for r in sublist]
                ckpt_path.write_text(json.dumps({"rollouts": flat_rollouts}, indent=2))
            except Exception:
                pass

    # Build all (task, test_index, view) rollout items
    rollout_items = []
    query_keys = []
    query_golds = {}
    for task_id in task_ids:
        task = challenges[task_id]
        gold_list = solutions[task_id]
        for test_index, gold in enumerate(gold_list):
            q_key = (task_id, test_index)
            query_keys.append(q_key)
            query_golds[q_key] = gold
            for view_name in outer_views:
                if (task_id, test_index, view_name) not in completed_rollouts:
                    rollout_items.append((task_id, task, test_index, gold, view_name))
                else:
                    print(f"  [{task_id}:{test_index} - outer:{view_name}] (already completed - SKIPPED)")

    print(f"Total queries: {len(query_keys)} | Pending view rollouts: {len(rollout_items)} (completed: {len(completed_rollouts)})")

    started = time.time()

    if rollout_items:
        if args.parallel_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_workers) as executor:
                future_to_item = {
                    executor.submit(
                        evaluate_single_view_rollout,
                        task_id,
                        task,
                        test_index,
                        gold,
                        view_name,
                        args,
                    ): (task_id, test_index, view_name)
                    for (task_id, task, test_index, gold, view_name) in rollout_items
                }
                for future in concurrent.futures.as_completed(future_to_item):
                    task_id, test_index, view_name = future_to_item[future]
                    try:
                        res = future.result()
                        save_checkpoint_item(res)
                    except Exception as exc:
                        print(f"Error in rollout {task_id}[{test_index}] view {view_name}: {exc}")
        else:
            for (task_id, task, test_index, gold, view_name) in rollout_items:
                res = evaluate_single_view_rollout(
                    task_id, task, test_index, gold, view_name, args
                )
                save_checkpoint_item(res)

    # Aggregate per query
    records = []
    for q_key in query_keys:
        task_id, test_index = q_key
        gold = query_golds[q_key]
        view_res = raw_view_results.get(q_key, [])
        rec = aggregate_query_views(task_id, test_index, gold, view_res)
        records.append(rec)

    # Task level scoring
    task_queries: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        task_queries.setdefault(r["task_id"], []).append(r)

    task_correct_top1 = sum(1 for tid, qs in task_queries.items() if all(q.get("top1_correct") for q in qs))
    task_correct_top2 = sum(1 for tid, qs in task_queries.items() if all(q.get("top2_correct") for q in qs))
    query_correct_top1 = sum(1 for r in records if r.get("top1_correct"))
    query_correct_top2 = sum(1 for r in records if r.get("top2_correct"))

    summary = {
        "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
        "split": "arc2_holdout30",
        "mode": "nested_airv",
        "outer_views": outer_views,
        "task_ids": task_ids,
        "tasks": len(task_ids),
        "task_exact": task_correct_top2,
        "task_accuracy": task_correct_top2 / max(len(task_ids), 1),
        "task_exact_top1": task_correct_top1,
        "task_accuracy_top1": task_correct_top1 / max(len(task_ids), 1),
        "queries": len(query_keys),
        "query_exact": query_correct_top2,
        "query_accuracy": query_correct_top2 / max(len(query_keys), 1),
        "query_exact_top1": query_correct_top1,
        "query_accuracy_top1": query_correct_top1 / max(len(query_keys), 1),
        "elapsed_s": round(time.time() - started, 2),
        "parallel_workers": args.parallel_workers,
        "reasoning_effort": args.reasoning_effort,
        "reasoning_budget": args.reasoning_budget,
        "max_tokens": args.max_tokens,
        "base_url": args.base_url,
        "tools_enabled": not args.no_tools,
        "max_tool_rounds": 0 if args.no_tools else args.max_tool_rounds,
        "forced_verification_retries": 0 if args.no_tools else args.forced_verification_retries,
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
