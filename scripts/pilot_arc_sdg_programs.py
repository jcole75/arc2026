#!/usr/bin/env python3
"""Run a bounded NVARC-style input/output-program consensus pilot.

Generated Python is executed in a bubblewrap sandbox with no network, a
minimal read-only filesystem, resource limits, and restricted builtins.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any
import urllib.request


_CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str, required_function: str) -> str | None:
    candidates = _CODE_FENCE.findall(text)
    if not candidates:
        stripped = text.strip()
        if stripped.lower().startswith("```python"):
            stripped = stripped[len("```python") :].lstrip()
        elif stripped.startswith("```"):
            stripped = stripped[3:].lstrip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
        candidates = [stripped]
    marker = f"def {required_function}("
    for candidate in candidates:
        candidate = candidate.strip()
        if marker in candidate:
            return candidate
    return None


def validate_grid(grid: Any) -> list[list[int]] | None:
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
        return None
    if not all(isinstance(row, list) and row for row in grid):
        return None
    width = len(grid[0])
    if not 1 <= width <= 30 or any(len(row) != width for row in grid):
        return None
    result: list[list[int]] = []
    for row in grid:
        converted: list[int] = []
        for value in row:
            if isinstance(value, bool):
                return None
            try:
                integer = int(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if integer != value or not 0 <= integer <= 9:
                return None
            converted.append(integer)
        result.append(converted)
    return result


def consensus_summary(
    programs: list[dict[str, Any]],
    *,
    min_majority: int,
    min_pairs: int,
    min_global_programs: int,
    require_demo_exact: bool = True,
) -> dict[str, Any]:
    usable = [
        program
        for program in programs
        if program.get("sandbox_ok") and (program.get("demo_exact") or not require_demo_exact)
    ]
    if not usable:
        return {
            "accepted": False,
            "usable_programs": 0,
            "accepted_pairs": [],
            "globally_consistent_program_ids": [],
        }
    pair_count = min(len(program.get("generated_outputs") or []) for program in usable)
    accepted_pairs: list[dict[str, Any]] = []
    global_ids: set[int] | None = None
    for grid_index in range(pair_count):
        encoded = [
            json.dumps(program["generated_outputs"][grid_index], separators=(",", ":"))
            for program in usable
        ]
        counts = Counter(encoded)
        winning, majority = counts.most_common(1)[0]
        winner_ids = {
            int(program["program_id"])
            for program, value in zip(usable, encoded, strict=True)
            if value == winning
        }
        if majority < min_majority:
            continue
        global_ids = set(winner_ids) if global_ids is None else global_ids & winner_ids
        accepted_pairs.append(
            {
                "grid_index": grid_index,
                "majority": majority,
                "winner_program_ids": sorted(winner_ids),
                "output": json.loads(winning),
            }
        )
    global_ids = global_ids or set()
    return {
        "accepted": len(accepted_pairs) >= min_pairs and len(global_ids) >= min_global_programs,
        "usable_programs": len(usable),
        "accepted_pair_count": len(accepted_pairs),
        "accepted_pairs": accepted_pairs,
        "globally_consistent_program_ids": sorted(global_ids),
        "thresholds": {
            "min_majority": min_majority,
            "min_pairs": min_pairs,
            "min_global_programs": min_global_programs,
            "require_demo_exact": require_demo_exact,
        },
    }


def input_program_prompt(summary: str) -> str:
    return f"""Create a Python program that generates varied valid ARC input grids for this puzzle specification:

<puzzle>
{summary}
</puzzle>

Return one Python code fence. Use only basic Python and numpy. Define
`generate_puzzle_input(seed: int) -> np.ndarray`, seed numpy from the argument,
and include one-argument `test_...` functions for important constraints. The
program must generate at least 30 distinct nonconstant grids. Every grid must
be rectangular, use integer colors 0-9, and be no larger than 30x30. Do not
read files, access the network, start processes, or define a main function."""


def output_program_prompt(summary: str, input_code: str) -> str:
    return f"""Create an independent deterministic Python solution program for this ARC puzzle specification:

<puzzle>
{summary}
</puzzle>

The accepted input generator is:
```python
{input_code}
```

Return one Python code fence. Use only basic Python and numpy. Define
`generate_puzzle_output(input_grid: np.ndarray) -> np.ndarray`. The function
must handle every grid produced by the input generator, use no randomness,
and return a rectangular integer color grid 1..30 by 1..30 with colors 0-9.
Do not read files, access the network, start processes, or define a main
function."""


def request_completion(
    *,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You write precise, executable ARC puzzle generators."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        result = json.loads(response.read().decode("utf-8"))
    result["request_seconds"] = time.time() - started
    return result


def completion_record(result: dict[str, Any], *, seed: int, required_function: str) -> dict[str, Any]:
    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    code = extract_python_code(content, required_function)
    return {
        "seed": seed,
        "content": content,
        "code": code,
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest() if code else None,
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage") or {},
        "request_seconds": result.get("request_seconds"),
    }


_SANDBOX_RUNNER = r'''
import builtins as _builtins
import contextlib
import inspect
import io
import json
import math
import random
import resource
import sys
import numpy as np

resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
try:
    resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
except (ValueError, OSError):
    pass

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split('.', 1)[0]
    if root not in {'numpy', 'math', 'random', 'collections', 'itertools'}:
        raise ImportError(f'import blocked: {name}')
    return _builtins.__import__(name, globals, locals, fromlist, level)

_SAFE = {
    key: getattr(_builtins, key)
    for key in (
        'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int',
        'isinstance', 'len', 'list', 'map', 'max', 'min', 'next', 'print',
        'range', 'reversed', 'round', 'set', 'slice', 'sorted', 'str', 'sum',
        'tuple', 'zip', 'Exception', 'AssertionError', 'ValueError', 'TypeError',
    )
    if hasattr(_builtins, key)
}
_SAFE['__import__'] = _safe_import

def _grid(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if not isinstance(value, list) or not 1 <= len(value) <= 30:
        return None
    if not all(isinstance(row, list) and row for row in value):
        return None
    width = len(value[0])
    if not 1 <= width <= 30 or any(len(row) != width for row in value):
        return None
    result = []
    for row in value:
        converted = []
        for cell in row:
            if isinstance(cell, bool):
                return None
            try:
                integer = int(cell)
            except Exception:
                return None
            if integer != cell or not 0 <= integer <= 9:
                return None
            converted.append(integer)
        result.append(converted)
    return result

payload = json.load(open(sys.argv[1], 'r', encoding='utf-8'))
namespace = {
    '__builtins__': _SAFE,
    '__name__': '__generated__',
    'np': np,
    'math': math,
    'random': random,
}
captured = io.StringIO()
result = {'ok': False}
try:
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        exec(compile(payload['code'], '<generated>', 'exec'), namespace, namespace)
        if payload['mode'] == 'input':
            function = namespace.get('generate_puzzle_input')
            if not callable(function):
                raise ValueError('missing generate_puzzle_input')
            tests = [value for key, value in namespace.items() if key.startswith('test_') and callable(value)]
            grids = []
            seen = set()
            failures = []
            for seed in payload['seeds']:
                try:
                    candidate = _grid(function(seed))
                    if candidate is None:
                        raise ValueError('invalid grid')
                    for test in tests:
                        if len(inspect.signature(test).parameters) == 1:
                            test(np.asarray(candidate, dtype=np.int8))
                    encoded = json.dumps(candidate, separators=(',', ':'))
                    if encoded not in seen:
                        seen.add(encoded)
                        grids.append(candidate)
                except Exception as exc:
                    failures.append(f'{type(exc).__name__}: {exc}')
                if len(grids) >= payload['target_grids']:
                    break
            colors = sorted({cell for grid in grids for row in grid for cell in row})
            result = {
                'ok': len(grids) >= payload['target_grids'] and len(colors) > 1,
                'grids': grids,
                'unique_grids': len(grids),
                'colors': colors,
                'test_functions': len(tests),
                'failure_count': len(failures),
                'failure_examples': failures[:5],
            }
        elif payload['mode'] == 'output':
            function = namespace.get('generate_puzzle_output')
            if not callable(function):
                raise ValueError('missing generate_puzzle_output')
            demo_outputs = []
            demo_exact = True
            for pair in payload['demonstrations']:
                first = _grid(function(np.asarray(pair['input'], dtype=np.int8)))
                second = _grid(function(np.asarray(pair['input'], dtype=np.int8)))
                if first is None or first != second:
                    raise ValueError('invalid or nondeterministic demonstration output')
                demo_outputs.append(first)
                demo_exact = demo_exact and first == pair['output']
            generated_outputs = []
            for grid in payload['inputs']:
                first = _grid(function(np.asarray(grid, dtype=np.int8)))
                second = _grid(function(np.asarray(grid, dtype=np.int8)))
                if first is None or first != second or first == grid:
                    raise ValueError('invalid, nondeterministic, or identity generated output')
                generated_outputs.append(first)
            result = {
                'ok': True,
                'demo_exact': demo_exact,
                'demo_outputs': demo_outputs,
                'generated_outputs': generated_outputs,
            }
        else:
            raise ValueError('unknown mode')
except BaseException as exc:
    result = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
result['captured_output'] = captured.getvalue()[-4000:]
print(json.dumps(result, separators=(',', ':')))
'''


def run_bwrap(payload: dict[str, Any], *, scratch_root: Path, timeout_s: float) -> dict[str, Any]:
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arc-sdg-", dir=scratch_root) as raw_dir:
        directory = Path(raw_dir)
        runner = directory / "runner.py"
        payload_path = directory / "payload.json"
        runner.write_text(_SANDBOX_RUNNER, encoding="utf-8")
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        command = [
            "bwrap",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/etc/alternatives", "/etc/alternatives",
            "--symlink", "usr/lib", "/lib",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
            "--ro-bind", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--dir", "/work",
            "--ro-bind", str(runner), "/work/runner.py",
            "--ro-bind", str(payload_path), "/work/payload.json",
            "--chdir", "/work",
            "--unshare-all",
            "--new-session",
            "--die-with-parent",
            "--cap-drop", "ALL",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "PYTHONHASHSEED", "0",
            "/usr/bin/python3", "-I", "/work/runner.py", "/work/payload.json",
        ]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"sandbox timeout after {timeout_s}s"}
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": f"bubblewrap exited {proc.returncode}",
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            }
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"invalid sandbox JSON: {exc}", "stdout": proc.stdout[-4000:]}


def load_demonstrations(challenges: Path, solutions: Path, task_id: str) -> list[dict[str, Any]]:
    challenge_data = json.loads(challenges.read_text(encoding="utf-8"))
    solution_data = json.loads(solutions.read_text(encoding="utf-8"))
    task = challenge_data[task_id]
    demonstrations = [
        {"input": pair["input"], "output": pair["output"]}
        for pair in task.get("train", [])
    ]
    demonstrations.extend(
        {"input": pair["input"], "output": output}
        for pair, output in zip(task.get("test", []), solution_data[task_id], strict=True)
    )
    return demonstrations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-record", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, default=Path("/tmp/arc-sdg-sandbox"))
    parser.add_argument("--input-attempts", type=int, default=2)
    parser.add_argument("--output-attempts", type=int, default=12)
    parser.add_argument("--target-grids", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--timeout-s", type=float, default=900)
    parser.add_argument("--sandbox-timeout-s", type=float, default=15)
    parser.add_argument("--min-majority", type=int, default=6)
    parser.add_argument("--min-pairs", type=int, default=12)
    parser.add_argument("--min-global-programs", type=int, default=3)
    parser.add_argument("--require-demo-exact", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    source = json.loads(args.summary_record.read_text(encoding="utf-8"))
    task_id = str(source["task_id"])
    summary = str(source["model_response"])
    demonstrations = (
        load_demonstrations(args.challenges, args.solutions, task_id)
        if args.require_demo_exact
        else []
    )
    record: dict[str, Any] = {
        "task_id": task_id,
        "model": args.model_name,
        "summary_record": str(args.summary_record),
        "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "input_attempts": [],
    }

    accepted_input: dict[str, Any] | None = None
    for attempt in range(args.input_attempts):
        seed = args.seed + attempt
        response = request_completion(
            base_url=args.base_url,
            model_name=args.model_name,
            prompt=input_program_prompt(summary),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=seed,
            timeout_s=args.timeout_s,
        )
        item = completion_record(response, seed=seed, required_function="generate_puzzle_input")
        if item["code"]:
            sandbox = run_bwrap(
                {
                    "mode": "input",
                    "code": item["code"],
                    "seeds": list(range(args.seed, args.seed + args.target_grids * 3)),
                    "target_grids": args.target_grids,
                },
                scratch_root=args.scratch_root,
                timeout_s=args.sandbox_timeout_s,
            )
        else:
            sandbox = {"ok": False, "error": "no generate_puzzle_input code found"}
        item["sandbox"] = sandbox
        record["input_attempts"].append(item)
        if sandbox.get("ok") and accepted_input is None:
            accepted_input = item

    if accepted_input is None:
        record["accepted"] = False
        record["failure"] = "no input program generated the required distinct valid grids"
    else:
        input_grids = accepted_input["sandbox"]["grids"]
        record["accepted_input_code_sha256"] = accepted_input["code_sha256"]
        record["output_attempts"] = []
        for attempt in range(args.output_attempts):
            seed = args.seed + 1000 + attempt
            response = request_completion(
                base_url=args.base_url,
                model_name=args.model_name,
                prompt=output_program_prompt(summary, accepted_input["code"]),
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed,
                timeout_s=args.timeout_s,
            )
            item = completion_record(response, seed=seed, required_function="generate_puzzle_output")
            item["program_id"] = attempt
            if item["code"]:
                sandbox = run_bwrap(
                    {
                        "mode": "output",
                        "code": item["code"],
                        "inputs": input_grids,
                        "demonstrations": demonstrations,
                    },
                    scratch_root=args.scratch_root,
                    timeout_s=args.sandbox_timeout_s,
                )
            else:
                sandbox = {"ok": False, "error": "no generate_puzzle_output code found"}
            item["sandbox"] = sandbox
            item["sandbox_ok"] = bool(sandbox.get("ok"))
            item["demo_exact"] = bool(sandbox.get("demo_exact"))
            item["generated_outputs"] = sandbox.get("generated_outputs") or []
            record["output_attempts"].append(item)
        record["consensus"] = consensus_summary(
            record["output_attempts"],
            min_majority=args.min_majority,
            min_pairs=args.min_pairs,
            min_global_programs=args.min_global_programs,
            require_demo_exact=args.require_demo_exact,
        )
        record["accepted"] = bool(record["consensus"]["accepted"])
        if record["accepted"]:
            record["pairs"] = [
                {
                    "input": input_grids[pair["grid_index"]],
                    "output": pair["output"],
                    "majority": pair["majority"],
                    "winner_program_ids": pair["winner_program_ids"],
                }
                for pair in record["consensus"]["accepted_pairs"]
            ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    compact = {
        "task_id": task_id,
        "accepted": record.get("accepted"),
        "input_programs_valid": sum(bool(item["sandbox"].get("ok")) for item in record["input_attempts"]),
        "output_programs": len(record.get("output_attempts") or []),
        "output_programs_sandbox_ok": sum(bool(item.get("sandbox_ok")) for item in record.get("output_attempts") or []),
        "output_programs_demo_exact": sum(bool(item.get("demo_exact")) for item in record.get("output_attempts") or []),
        "consensus": record.get("consensus"),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
