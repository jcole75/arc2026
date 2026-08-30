#!/usr/bin/env python3
"""Evaluation of Qwen3.8-27B on ARC tasks with Fast-Budget Active Inspection & ARC Tools."""

from __future__ import annotations

import argparse
import contextlib
import concurrent.futures
import io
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
    color_mask,
    crop,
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
    show_all,
    show_color_mask,
    show_crop,
    show_diff,
    show_objects,
    show_pair,
    show_side_by_side,
    show_test,
    summary,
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

All training examples and test input are provided below in compact digit format.
You have the tool `run_python` to interactively inspect data, manipulate arrays, and test candidate transform functions in Python. The Python session persists across tool calls, so a function defined in one call remains available in later calls.

The execution environment preloads the current task in multiple convenient formats and inspection tools:
- Task Inspection & Viewing Primitives:
  * `summary()` -> Overview table of all input/output shapes, color palettes, and shape changes.
  * `show_task(mode='compact')` / `show_all(mode='compact')` -> Prints all training pairs and test input in compact format.
  * `show_pair(i, mode='side_by_side'|'compact'|'space'|'comma')` -> Renders pair `i` (default side-by-side: Input | Output).
  * `show_test(mode='compact'|'space'|'comma')` -> Renders the test input grid.
  * `show_diff(i)` -> Highlights exact cell differences between input and output for pair `i`.
  * `show_objects(i, connectivity=4|8, background=0)` -> Lists connected objects (color, bbox, size, shape).
  * `color_mask(grid, color)` / `show_color_mask(grid, color)` -> Binary mask isolating a single color channel.
  * `crop(grid, r1, c1, r2, c2)` / `show_crop(...)` -> Crops a subregion for inspection.

- Preloaded Variables:
  * `TRAIN` (list of {'input': 2D list, 'output': 2D list}), `TEST_INPUT`, `train_pairs`, `test_input`, `get_pair(i)`
  * `np_train`, `np_test`, `np_train_pairs`, `get_np_pair(i)`
  * `str_train` / `str_test`, `space_train` / `space_test`, `comma_train` / `comma_test`

- Solving & Invariant Verification Primitives:
  * `verify_rule(transform_fn, TRAIN, check_geom=True)` -> Tests transform across all training pairs AND tests 4 rotations & flips.
  * `airv_predict(transform_fn, TEST_INPUT, TRAIN)` -> Runs internal AIRV voting over the configured views and returns top predictions.
  * `commit_candidate(transform_fn)` -> Exact-checks a candidate, computes the test prediction, and prints machine-readable top-2 candidates.
  * `rot90`, `rot180`, `rot270`, `hmirror`, `vmirror`, `dmirror`, `cmirror`, `all_dihedrals`, `replace_color`, `color_map`, `find_objects`.

Recommended solving pattern:
1. Quickly formulate your transformation hypothesis.
2. Write a candidate `transform(grid)` function in Python; keep it in the persistent session.
3. Call `commit_candidate(transform)` rather than copying a large grid into prose.
4. If it fails, use the compact mismatch report to repair the function and commit again.
5. Verify your candidate transform across ALL training pairs:
   ```python
   ok, report = verify_rule(transform, TRAIN, check_geom=True)
   print(report)
   ```
6. You can use `airv_predict(transform, TEST_INPUT, TRAIN)` to test invariance across all rotations and vote on top candidates.
7. Provide your final answer as JSON. You may output a single 2D grid:
   ```json
   [[1, 0, 2],
    [1, 0, 2]]
   ```
   Or your top 2 candidate attempts:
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
            "Preloaded inspection tools: summary(), show_task(), show_all(), show_pair(i, mode='side_by_side'|'compact'), "
            "show_test(), show_diff(i), show_objects(i), color_mask(g, c), show_color_mask(g, c), crop(g, ...), show_crop(g, ...).\n"
            "Preloaded solving tools: verify_rule(transform, TRAIN, check_geom=True), airv_predict(transform, TEST_INPUT, TRAIN), commit_candidate(transform), "
            "to_list, to_np, to_str, to_space, to_comma, grid_shape, print_grid, print_diff, rot90, rot180, rot270, "
            "hmirror, vmirror, dmirror, cmirror, all_dihedrals, color_counts, unique_colors, replace_color, color_map, "
            "bounding_box, crop_to_bbox, find_objects, numpy (np), scipy.ndimage (ndi), Counter, defaultdict, deque, itertools, math, copy.\n"
            "Preloaded data: TRAIN, TEST_INPUT, train_pairs, test_input, np_train, np_test, np_train_pairs, get_pair(i), get_np_pair(i)."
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
        verify_rule, airv_predict, show_side_by_side, crop, show_crop, color_mask,
        show_color_mask, summary, show_pair, show_test, show_diff, show_all, show_objects
    )
    show_task = show_all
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

AIRV_VIEWS = [
    _view.strip()
    for _view in os.environ.get(
        "QWEN_AIRV_VIEWS", "identity,rot90,rot180,rot270"
    ).split(",")
    if _view.strip()
]
_airv_predict_impl = airv_predict

def airv_predict(func, test_inp, pairs, views=None):
    return _airv_predict_impl(func, test_inp, pairs, views=views or AIRV_VIEWS)

def commit_candidate(transform, name="candidate"):
    # Validate a transform and emit compact machine-readable predictions.
    try:
        ok, report = verify_rule(transform, TRAIN, check_geom=True)
        if not ok:
            print("CANDIDATE_BASE_OK=false")
            print("CANDIDATE_REPORT=" + report.replace("\\n", " | "))
            return False
        direct = to_list(transform(TEST_INPUT))
        airv = airv_predict(transform, TEST_INPUT, TRAIN, views=AIRV_VIEWS)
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


def format_grid_compact(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def build_user_prompt(task: dict[str, Any], test_index: int) -> str:
    parts = ["Training examples (compact digit format):"]
    for idx, pair in enumerate(task["train"], start=1):
        inp = pair["input"]
        out = pair["output"]
        r_in, c_in = len(inp), len(inp[0]) if inp else 0
        r_out, c_out = len(out), len(out[0]) if out else 0
        parts.append(f"\nExample {idx} input (shape {r_in}x{c_in}):")
        parts.append(format_grid_compact(inp))
        parts.append(f"Example {idx} output (shape {r_out}x{c_out}):")
        parts.append(format_grid_compact(out))
    test_input = task["test"][test_index]["input"]
    r_test, c_test = len(test_input), len(test_input[0]) if test_input else 0
    parts.append(f"\nTest input (shape {r_test}x{c_test}):")
    parts.append(format_grid_compact(test_input))
    parts.append("\nTest output:")
    return "\n".join(parts)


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
    """One isolated, stateful Python namespace per ARC task."""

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
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    tool_choice: Any = "auto",
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
    }
    model_id = model or os.environ.get("QWEN_CHAT_MODEL")
    if model_id:
        payload["model"] = model_id
    if seed is not None:
        payload["seed"] = seed
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    if reasoning_budget != -1:
        payload["reasoning_budget"] = reasoning_budget
        payload["reasoning_budget_tokens"] = reasoning_budget
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return http_json(url, payload, timeout_s=timeout_s)


DEFAULT_EMPTY_TURN_PROMPT = (
    "You used the reasoning budget without calling a tool. "
    "Call a tool now. If you already know the rule, write transform() in solver.py "
    "and run python3 tests.py. Do not only think."
)


def should_retry_empty_tool_turn(
    *,
    enabled: bool,
    finish_reason: Any,
    tool_calls: list[Any],
    completion_tokens: int,
    intermediate_budget: int,
    content: str,
    reasoning: str,
    has_later_round: bool,
) -> bool:
    if not enabled or tool_calls or not has_later_round:
        return False
    reason = str(finish_reason or "")
    if reason in {"length", "max_tokens"}:
        return True
    if intermediate_budget > 0 and completion_tokens >= int(0.9 * intermediate_budget):
        return True
    return bool(reasoning.strip() and len(content.strip()) < 400)


def format_round_tool_names(tool_calls: list[Any]) -> str:
    names = [
        str((call.get("function") or {}).get("name") or "tool")
        for call in tool_calls
    ]
    return ", ".join(names) if names else "tool"


def write_file_only_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Restrict the tool list to write_file so servers that ignore named tool_choice still write."""
    if not tools:
        return tools
    write_only = [
        tool
        for tool in tools
        if (tool.get("function") or {}).get("name") == "write_file"
    ]
    return write_only or tools


WRITE_FILE_TOOL_CHOICE = {"type": "function", "function": {"name": "write_file"}}


def solver_file_unimplemented(scratch_dir: Path) -> bool:
    path = scratch_dir / "solver.py"
    if not path.is_file():
        return True
    text = path.read_text()
    return "NotImplementedError" in text or "def transform" not in text


def output_reports_candidate_ok(output: str) -> bool:
    """True only for a machine status line, not Python source that prints it."""
    for line in (output or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("print"):
            continue
        if stripped.startswith("CANDIDATE_BASE_OK=true"):
            return True
    return False


def output_shows_training_fail(output: str) -> bool:
    """True for a failed tests.py / verify_rule report, not for tests.py source."""
    for line in (output or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("print") or stripped.startswith("raise"):
            continue
        if stripped.startswith("CANDIDATE_BASE_OK=false"):
            return True
        if stripped.startswith("FAILED on base training pairs"):
            return True
    return False


def output_shows_training_match(output: str) -> bool:
    text = output or ""
    if output_reports_candidate_ok(text):
        return True
    if "training pairs: PASSED" in text or "Base training pairs: PASSED" in text:
        return True
    match_n = text.count(": MATCH")
    if match_n >= 2 and "MISMATCH" not in text and ": FAIL" not in text:
        return True
    return False


def sanitize_messages_for_next_turn(
    messages: list[dict[str, Any]],
    *,
    keep_last_reasoning: bool = False,
) -> list[dict[str, Any]]:
    last_assistant = -1
    if keep_last_reasoning:
        for idx, item in enumerate(messages):
            if item.get("role") == "assistant":
                last_assistant = idx
    clean = []
    for idx, item in enumerate(messages):
        msg = dict(item)
        if msg.get("role") == "assistant" and idx != last_assistant:
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
        clean.append(msg)
    return clean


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
    intermediate_budget: int = 4096,
    final_budget: int = 16384,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    max_tool_rounds: int = 6,
    session: PersistentPythonSession | None = None,
    force_tool_on_empty_turn: bool = False,
    empty_turn_prompt: str | None = None,
    match_nudge_prompt: str | None = None,
    inspect_nudge_prompt: str | None = None,
    fail_nudge_prompt: str | None = None,
    pass_nudge_prompt: str | None = None,
) -> tuple[dict[str, Any], str, str, dict[str, Any], list[dict[str, Any]]]:
    messages = list(messages)
    trace: list[dict[str, Any]] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    last: dict[str, Any] = {}
    content = ""
    reasoning = ""
    t_start = time.time()
    keep_last_reasoning = force_tool_on_empty_turn
    act_after_empty_turn = False
    match_nudged = False
    inspect_nudged = False
    fail_nudged = False
    pass_nudged = False
    inspect_rounds = 0
    empty_retries = 0
    force_write_file = False

    for round_idx in range(max_tool_rounds):
        payload_messages = sanitize_messages_for_next_turn(
            messages, keep_last_reasoning=keep_last_reasoning
        )
        cur_budget = min(4096, intermediate_budget) if act_after_empty_turn else intermediate_budget
        cur_max_tokens = (
            min(max_tokens, max(cur_budget + 2048, 2048))
            if act_after_empty_turn
            else max_tokens
        )
        cur_tools = write_file_only_tools(tools) if force_write_file else tools
        cur_tool_choice: Any = WRITE_FILE_TOOL_CHOICE if force_write_file else "auto"
        try:
            last = chat_completion(
                base_url,
                payload_messages,
                max_tokens=cur_max_tokens,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                reasoning_budget=cur_budget,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                seed=seed,
                tools=cur_tools,
                tool_choice=cur_tool_choice,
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
                        sanitize_messages_for_next_turn(
                            messages, keep_last_reasoning=keep_last_reasoning
                        ),
                        max_tokens=cur_max_tokens,
                        timeout_s=timeout_s,
                        reasoning_effort=reasoning_effort,
                        reasoning_budget=cur_budget,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        presence_penalty=presence_penalty,
                        repetition_penalty=repetition_penalty,
                        seed=seed,
                        tools=cur_tools,
                        tool_choice=cur_tool_choice,
                    )
                except Exception:
                    raise
            else:
                raise

        usage = last.get("usage") or {}
        this_prompt = int(usage.get("prompt_tokens") or 0)
        this_comp = int(usage.get("completion_tokens") or 0)
        usage_total["prompt_tokens"] += this_prompt
        usage_total["completion_tokens"] += this_comp
        usage_total["total_tokens"] += (this_prompt + this_comp)

        choice = (last.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        content, reasoning = extract_text(last)
        tool_calls = message.get("tool_calls") or []

        if finish_reason != "tool_calls" or not tool_calls:
            if should_retry_empty_tool_turn(
                enabled=force_tool_on_empty_turn,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                completion_tokens=this_comp,
                intermediate_budget=cur_budget,
                content=content,
                reasoning=reasoning,
                has_later_round=round_idx < max_tool_rounds - 1,
            ):
                empty_retries += 1
                if empty_retries > 2:
                    elapsed_s = time.time() - t_start
                    tag = f"[{task_id_info} round #{round_idx+1}]" if task_id_info else f"[round #{round_idx+1}]"
                    print(
                        f"    {tag} {empty_retries} consecutive empty/budget turns; stopping tool loop | "
                        f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                        flush=True,
                    )
                    break
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content or "(no visible reply; reasoning budget exhausted)",
                }
                if reasoning:
                    assistant_msg["reasoning_content"] = reasoning
                messages.append(assistant_msg)
                retry_prompt = empty_turn_prompt or DEFAULT_EMPTY_TURN_PROMPT
                if (
                    inspect_nudge_prompt
                    and not inspect_nudged
                    and solver_file_unimplemented(scratch_dir)
                ):
                    retry_prompt = f"{retry_prompt}\n{inspect_nudge_prompt}"
                    inspect_nudged = True
                    force_write_file = True
                messages.append(
                    {
                        "role": "user",
                        "content": retry_prompt,
                    }
                )
                act_after_empty_turn = True
                elapsed_s = time.time() - t_start
                tag = f"[{task_id_info} round #{round_idx+1}]" if task_id_info else f"[round #{round_idx+1}]"
                print(
                    f"    {tag} empty/budget turn ({finish_reason or 'stop'}, {this_comp} gen tok); forcing tool retry | "
                    f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                    flush=True,
                )
                continue
            break

        messages.append(message)
        candidate_committed = False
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
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or name,
                    "content": output,
                }
            )

            if name in {"bash", "run_python", "auto_submit_solver"} and output_reports_candidate_ok(
                output
            ):
                candidate_committed = True

        empty_retries = 0
        elapsed_s = time.time() - t_start
        tag = f"[{task_id_info} round #{round_idx+1}]" if task_id_info else f"[round #{round_idx+1}]"
        round_names = [
            str((call.get("function") or {}).get("name") or "")
            for call in tool_calls
        ]
        print(
            f"    {tag} called `{format_round_tool_names(tool_calls)}` ({len(tool_calls)} calls) | "
            f"this_turn: {this_comp} gen tok | total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
            flush=True,
        )
        if force_write_file and any(name == "write_file" for name in round_names):
            force_write_file = False

        if candidate_committed:
            if (
                pass_nudge_prompt
                and not pass_nudged
                and round_idx < max_tool_rounds - 1
            ):
                messages.append({"role": "user", "content": pass_nudge_prompt})
                pass_nudged = True
                act_after_empty_turn = True
                print(
                    f"    {tag} training passed; asking for one simpler alternative | "
                    f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                    flush=True,
                )
                continue
            break
        if (
            match_nudge_prompt
            and not match_nudged
            and round_idx < max_tool_rounds - 1
            and solver_file_unimplemented(scratch_dir)
            and any(output_shows_training_match(str(item.get("output") or "")) for item in trace[-len(tool_calls) :])
        ):
            messages.append({"role": "user", "content": match_nudge_prompt})
            match_nudged = True
            act_after_empty_turn = True
            force_write_file = True
            print(
                f"    {tag} training match in REPL with stub solver.py; forcing file write | "
                f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                flush=True,
            )
            continue
        if (
            fail_nudge_prompt
            and not fail_nudged
            and round_idx < max_tool_rounds - 1
            and not solver_file_unimplemented(scratch_dir)
            and any(
                output_shows_training_fail(str(item.get("output") or ""))
                for item in trace[-len(tool_calls) :]
            )
        ):
            messages.append({"role": "user", "content": fail_nudge_prompt})
            fail_nudged = True
            act_after_empty_turn = True
            print(
                f"    {tag} tests.py failed with implemented solver.py; forcing file repair | "
                f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                flush=True,
            )
            continue
        if round_names and all(name == "run_python" for name in round_names):
            inspect_rounds += 1
        else:
            inspect_rounds = 0
        if (
            inspect_nudge_prompt
            and not inspect_nudged
            and inspect_rounds >= 3
            and round_idx < max_tool_rounds - 1
            and solver_file_unimplemented(scratch_dir)
        ):
            messages.append({"role": "user", "content": inspect_nudge_prompt})
            inspect_nudged = True
            act_after_empty_turn = True
            force_write_file = True
            print(
                f"    {tag} {inspect_rounds} inspect-only rounds with stub solver.py; forcing file write | "
                f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                flush=True,
            )
            continue
        if inspect_rounds >= 6 and solver_file_unimplemented(scratch_dir):
            print(
                f"    {tag} {inspect_rounds} inspect-only rounds with stub solver.py; stopping tool loop | "
                f"total_gen: {usage_total['completion_tokens']} tok | elapsed: {elapsed_s:.1f}s",
                flush=True,
            )
            break

    # Final prediction synthesis turn (given full final reasoning budget)
    if final_budget > 0 and messages and messages[-1].get("role") == "tool":
        try:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Inspection and verification complete. Based on all results above, "
                        "please output your final test grid now as JSON (e.g. [[...], [...]] or {\"attempt_1\": [...], \"attempt_2\": [...]})."
                    ),
                }
            )
            last = chat_completion(
                base_url,
                sanitize_messages_for_next_turn(messages),
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                reasoning_budget=final_budget,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                seed=seed,
                tools=None,
            )
            usage = last.get("usage") or {}
            this_prompt = int(usage.get("prompt_tokens") or 0)
            this_comp = int(usage.get("completion_tokens") or 0)
            usage_total["prompt_tokens"] += this_prompt
            usage_total["completion_tokens"] += this_comp
            usage_total["total_tokens"] += (this_prompt + this_comp)
            content, reasoning = extract_text(last)
        except Exception as exc:  # noqa: BLE001
            last["_finalization_error"] = str(exc)
            content = ""
            reasoning = ""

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
    """Recover host-validated predictions without relying on model prose."""
    for trace in reversed(tool_trace):
        output = str(trace.get("output") or "")
        if "CANDIDATE_BASE_OK=true" not in output:
            continue
        values: dict[str, Any] = {}
        for line in output.splitlines():
            for key in ("CANDIDATE_ATTEMPT_1", "CANDIDATE_ATTEMPT_2", "CANDIDATE_PRED"):
                prefix = key + "="
                if line.startswith(prefix):
                    try:
                        values[key] = json.loads(line[len(prefix) :])
                    except json.JSONDecodeError:
                        pass
        att1 = parse_grid_from_text(values.get("CANDIDATE_ATTEMPT_1"))
        att2 = parse_grid_from_text(values.get("CANDIDATE_ATTEMPT_2"))
        direct = parse_grid_from_text(values.get("CANDIDATE_PRED"))
        if att1 is not None or direct is not None:
            att1 = att1 or direct
            return att1, att2 or att1
    return None, None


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


def evaluate_query(
    task_id: str,
    task: dict[str, Any],
    test_index: int,
    gold: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scratch_dir = Path(args.scratch_root) / f"scratch_{task_id}_{test_index}"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    root_path = Path(args.root_path)

    setup_tool_environment(task, test_index, scratch_dir)
    session = PersistentPythonSession(scratch_dir, root_path)
    prompt = build_user_prompt(task, test_index)
    t0 = time.time()
    query_error = None
    content = ""
    reasoning = ""
    usage: dict[str, Any] = {}
    tool_trace: list[dict[str, Any]] = []
    attempt_1 = None
    attempt_2 = None
    model_result: dict[str, Any] = {}
    committed_candidate = False

    try:
        model_result, content, reasoning, usage, tool_trace = run_chat_with_tools(
            args.base_url,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            scratch_dir,
            root_path,
            task_id_info=f"{task_id}:{test_index}",
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            reasoning_effort=args.reasoning_effort,
            intermediate_budget=args.intermediate_budget,
            final_budget=args.final_budget,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            tools=[RUN_PYTHON_TOOL],
            max_tool_rounds=args.max_tool_rounds,
            session=session,
        )
        attempt_1, attempt_2 = parse_committed_candidates(tool_trace)
        committed_candidate = attempt_1 is not None
        if attempt_1 is None:
            attempt_1, attempt_2 = parse_attempts_from_text(content)
        if attempt_1 is None:
            query_error = "no explicit committed candidate or final JSON grid"
    except Exception as exc:
        query_error = str(exc)
    finally:
        session.close()

    elapsed = time.time() - t0
    hit_top1 = grids_equal(attempt_1, gold)
    hit_top2 = hit_top1 or grids_equal(attempt_2, gold)
    best_pred = attempt_1 if hit_top1 else (attempt_2 if grids_equal(attempt_2, gold) else attempt_1)

    c_tok = usage.get("completion_tokens", 0)

    print(
        f"{task_id}[{test_index}] {'HIT' if hit_top2 else 'MISS'} "
        f"(top1={'HIT' if hit_top1 else 'MISS'}, top2={'HIT' if hit_top2 else 'MISS'}) "
        f"{elapsed:.1f}s pred1={grid_shape(attempt_1)} pred2={grid_shape(attempt_2)} gold={grid_shape(gold)} "
        f"tools={len(tool_trace)} | total_gen_tokens={c_tok}",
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
        "seconds": round(elapsed, 2),
        "error": query_error,
        "finish_reason": ((model_result.get("choices") or [{}])[0].get("finish_reason")),
        "committed_candidate": committed_candidate,
        "usage": usage,
        "content": content,
        "reasoning": reasoning,
        "prompt": prompt,
        "tool_trace": tool_trace,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument(
        "--model-label",
        default="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
        help="Checkpoint/runtime label recorded in the result summary.",
    )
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
        default="/media/jcole75/8T/arc2026-models/qwen38/eval/arc15_hard10_qwen38_27b_xhigh_tools_fast_inspect.json",
    )
    parser.add_argument("--parallel-workers", type=int, default=1)
    parser.add_argument("--scratch-root", default="/tmp/tool-scratch-inspect-fast")
    parser.add_argument("--root-path", default=str(ROOT))
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--wait-s", type=float, default=180)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional per-request sampling seed recorded in the result summary.",
    )
    parser.add_argument(
        "--intermediate-budget",
        type=int,
        default=16384,
        help="Reasoning token budget for intermediate tool-calling turns.",
    )
    parser.add_argument(
        "--final-budget",
        type=int,
        default=0,
        help="Optional final JSON synthesis budget; committed candidates do not need it.",
    )
    parser.add_argument("--max-tool-rounds", type=int, default=12)
    parser.add_argument(
        "--airv-views",
        default="identity,rot90,rot180,rot270",
        help="Comma-separated AIRV views exposed to commit_candidate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    airv_views = [view.strip() for view in args.airv_views.split(",") if view.strip()]
    invalid_views = [view for view in airv_views if view not in GEOM_TRANSFORMS]
    if not airv_views or invalid_views:
        raise SystemExit(
            f"Invalid --airv-views={args.airv_views!r}; expected names from {sorted(GEOM_TRANSFORMS)}"
        )
    os.environ["QWEN_AIRV_VIEWS"] = ",".join(airv_views)
    wait_for_server(args.base_url, args.wait_s)

    challenges = json.loads(Path(args.challenges).read_text())
    solutions = json.loads(Path(args.solutions).read_text())
    if args.task_ids.strip().lower() == "all":
        task_ids = list(challenges.keys())
    else:
        task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".checkpoint.json")

    print(f"Starting Fast-Budget Active Inspection & ARC Tools on {len(task_ids)} tasks")
    print(f"AIRV views: {airv_views}")
    print(f"Intermediate budget: {args.intermediate_budget} | Final budget: {args.final_budget} | Max tool rounds: {args.max_tool_rounds}")
    print(
        "Sampling: "
        f"temperature={args.temperature} top_p={args.top_p} top_k={args.top_k} "
        f"min_p={args.min_p} presence_penalty={args.presence_penalty} "
        f"repetition_penalty={args.repetition_penalty} seed={args.seed}"
    )
    print(f"Parallel workers: {args.parallel_workers} | Scratch root: {args.scratch_root}")

    records = []
    completed_queries = set()
    ckpt_lock = threading.Lock()

    if ckpt_path.exists():
        try:
            ckpt_data = json.loads(ckpt_path.read_text())
            records = ckpt_data.get("records", [])
            for r in records:
                completed_queries.add((r["task_id"], r["test_index"]))
            print(f"Resuming from checkpoint: loaded {len(records)} completed queries from {ckpt_path}")
        except Exception as exc:
            print(f"Warning: could not load checkpoint: {exc}")

    def save_ckpt_record(rec: dict[str, Any]):
        with ckpt_lock:
            records.append(rec)
            completed_queries.add((rec["task_id"], rec["test_index"]))
            try:
                ckpt_path.write_text(json.dumps({"records": records}, indent=2))
            except Exception:
                pass

    query_items = []
    for tid in task_ids:
        task = challenges[tid]
        gold_list = solutions[tid]
        for test_idx, gold in enumerate(gold_list):
            if (tid, test_idx) not in completed_queries:
                query_items.append((tid, task, test_idx, gold))
            else:
                print(f"  [{tid}:{test_idx}] (already completed - SKIPPED)")

    print(f"Pending queries to evaluate: {len(query_items)} (completed: {len(records)})")
    started = time.time()

    if query_items:
        if args.parallel_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_workers) as executor:
                future_to_item = {
                    executor.submit(evaluate_query, tid, task, test_idx, gold, args): (tid, test_idx)
                    for (tid, task, test_idx, gold) in query_items
                }
                for future in concurrent.futures.as_completed(future_to_item):
                    tid, test_idx = future_to_item[future]
                    try:
                        rec = future.result()
                        save_ckpt_record(rec)
                    except Exception as exc:
                        print(f"Error evaluating {tid}[{test_idx}]: {exc}")
        else:
            for (tid, task, test_idx, gold) in query_items:
                rec = evaluate_query(tid, task, test_idx, gold, args)
                save_ckpt_record(rec)

    # Scoring
    task_queries: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        task_queries.setdefault(r["task_id"], []).append(r)

    task_correct_top1 = sum(1 for tid, qs in task_queries.items() if all(q.get("top1_correct") for q in qs))
    task_correct_top2 = sum(1 for tid, qs in task_queries.items() if all(q.get("top2_correct") for q in qs))
    query_correct_top1 = sum(1 for r in records if r.get("top1_correct"))
    query_correct_top2 = sum(1 for r in records if r.get("top2_correct"))

    summary_dict = {
        "model": args.model_label,
        "split": "arc15_hard10",
        "mode": "fast_budget_inspection_and_arc_tools",
        "task_ids": task_ids,
        "tasks": len(task_ids),
        "task_exact": task_correct_top2,
        "task_accuracy": task_correct_top2 / max(len(task_ids), 1),
        "task_exact_top1": task_correct_top1,
        "task_accuracy_top1": task_correct_top1 / max(len(task_ids), 1),
        "queries": len(records),
        "query_exact": query_correct_top2,
        "query_accuracy": query_correct_top2 / max(len(records), 1),
        "query_exact_top1": query_correct_top1,
        "query_accuracy_top1": query_correct_top1 / max(len(records), 1),
        "elapsed_s": round(time.time() - started, 2),
        "reasoning_effort": args.reasoning_effort,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
        },
        "intermediate_budget": args.intermediate_budget,
        "final_budget": args.final_budget,
        "max_tokens": args.max_tokens,
        "base_url": args.base_url,
        "tools_enabled": True,
        "max_tool_rounds": args.max_tool_rounds,
        "airv_views": airv_views,
    }
    payload = {"summary": summary_dict, "records": records}
    out_path.write_text(json.dumps(payload, indent=2))
    report_paths = write_report(
        payload,
        challenges=challenges,
        solutions=solutions,
        output_json=out_path,
        source=str(out_path),
    )
    print(json.dumps(summary_dict, indent=2))
    print(f"wrote {out_path}")
    for key, path in report_paths.items():
        print(f"wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
