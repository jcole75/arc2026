"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Run a model-written ARC transform(grid) on a batch of grids in a separate, limited Python
    process, and return each output (or the error) as plain lists. Used by the program-writing solver
    (arc2/synth/solver.py) locally and inside the Kaggle notebook. Code is screened before it runs:
    only a short list of modules may be imported and no file, process or network calls are allowed,
    because on the Mac the code runs on our own machine. Each grid gets its own time limit and the
    whole batch a wall-clock limit; the child has CPU and memory limits where the OS allows them.
SRP/DRY check: Pass - execution and screening only; comparing outputs with answers is feedback.py.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED_IMPORTS = {
    "numpy", "scipy", "math", "itertools", "collections", "functools", "copy", "heapq", "typing",
    "dataclasses", "operator", "statistics", "re", "string", "bisect", "fractions", "enum", "random",
}
BANNED_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals",
                "locals", "vars", "exit", "quit", "help", "memoryview"}
BANNED_ATTRS = {"system", "popen", "remove", "unlink", "rmdir", "rmtree", "rename", "replace_file",
                "kill", "fork", "spawn", "execv", "execve", "chmod", "chown", "symlink", "write_text",
                "write_bytes", "mkdir", "makedirs", "__subclasses__", "__globals__", "__builtins__",
                "__code__", "load", "loads", "save", "savez", "savetxt", "tofile", "fromfile"}


def screen(code: str) -> str | None:
    """Return None when the code may run, else a one-line reason shown to the model."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of '{a.name}' is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"call to '{node.func.id}' is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            return f"use of '.{node.attr}' is not allowed"
        elif isinstance(node, ast.Name) and node.id in {"__builtins__", "__loader__", "__spec__"}:
            return f"use of '{node.id}' is not allowed"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "transform" for n in tree.body):
        return "no top-level function named transform was defined"
    return None


# The child process: limits first, then the code, then one transform call per grid under an alarm.
RUNNER = r'''
import json, signal, sys, traceback
try:
    import resource
    cpu = int(sys.argv[4])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    if sys.platform.startswith("linux"):
        mem = int(sys.argv[5]) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
except Exception:
    pass
per_grid = float(sys.argv[3])
src = open(sys.argv[1]).read()
grids = json.load(open(sys.argv[2]))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


signal.signal(signal.SIGALRM, _alarm)
ns = {"__name__": "solution"}
try:
    signal.setitimer(signal.ITIMER_REAL, per_grid)
    exec(compile(src, "solution.py", "exec"), ns)
    signal.setitimer(signal.ITIMER_REAL, 0)
    f = ns["transform"]
except _Timeout:
    print(json.dumps({"error": f"defining the code took longer than {per_grid:g}s"})); sys.exit()
except BaseException:
    print(json.dumps({"error": traceback.format_exc(limit=3)[-1500:]})); sys.exit()


def _clean(r):
    if hasattr(r, "tolist"):
        r = r.tolist()
    if isinstance(r, tuple):
        r = list(r)
    if not isinstance(r, list) or not r:
        raise ValueError(f"transform must return a non-empty list of rows, got {type(r).__name__}")
    rows = []
    for row in r:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each row of the output must be a non-empty list")
        rows.append([int(v) for v in row])
    if len({len(x) for x in rows}) != 1:
        raise ValueError("output rows have different lengths")
    if not (1 <= len(rows) <= 30 and 1 <= len(rows[0]) <= 30):
        raise ValueError(f"output shape ({len(rows)}, {len(rows[0])}) is outside 1..30")
    if any(v < 0 or v > 9 for row in rows for v in row):
        raise ValueError("output contains values outside 0..9")
    return rows


out = []
for g in grids:
    try:
        signal.setitimer(signal.ITIMER_REAL, per_grid)
        r = f([list(row) for row in g])
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append({"ok": _clean(r)})
    except _Timeout:
        out.append({"error": f"transform took longer than {per_grid:g}s on this grid"})
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append({"error": traceback.format_exc(limit=3)[-900:]})
print(json.dumps({"results": out}))
'''


def run_transform(code: str, grids: list, python: str | None = None, per_grid_s: float = 5.0,
                  wall_s: float | None = None, mem_mb: int = 3072) -> dict:
    """Run transform on each grid. Returns {"results": [{"ok": grid} | {"error": text}, ...]}
    or {"error": text} when the code could not run at all (screened out, crashed, timed out)."""
    reason = screen(code)
    if reason:
        return {"error": "Code rejected: " + reason}
    python = python or os.environ.get("ARC_SANDBOX_PYTHON") or sys.executable
    wall = wall_s or (per_grid_s * (len(grids) + 1) + 10)
    with tempfile.TemporaryDirectory(prefix="arcsb_") as d:
        Path(d, "s.py").write_text(code)
        Path(d, "g.json").write_text(json.dumps(grids))
        Path(d, "r.py").write_text(RUNNER)
        cpu = int(wall) + 5
        try:
            p = subprocess.run([python, "-I", "r.py", "s.py", "g.json", str(per_grid_s), str(cpu), str(mem_mb)],
                               cwd=d, capture_output=True, text=True, timeout=wall,
                               env={"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1",
                                    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired:
            return {"error": f"the program timed out after {wall:.0f}s"}
        lines = p.stdout.strip().splitlines()
        if not lines:
            tail = (p.stderr or "").strip()[-600:]
            return {"error": "the program produced no result" + (f": {tail}" if tail else
                                                                  f" (exit code {p.returncode})")}
        try:
            res = json.loads(lines[-1])
        except json.JSONDecodeError:
            return {"error": "the program printed output that could not be read: " + lines[-1][:300]}
        if "results" in res and len(res["results"]) != len(grids):
            return {"error": "the program returned the wrong number of results"}
        return res
