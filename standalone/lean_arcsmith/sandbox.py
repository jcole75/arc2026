"""Label-free sandboxed execution of a candidate `transform(grid)` program.

The runner executes in a separate Python process with CPU/memory limits and a
wall-clock timeout. It only ever receives grid inputs, never expected outputs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

_RUNNER = r"""
import json, resource, sys, traceback
limit_mb = int(sys.argv[1]); cpu_s = int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_AS, (limit_mb << 20, limit_mb << 20))
resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
payload = json.load(sys.stdin)
out = []
ns = {"__name__": "candidate"}
try:
    exec(compile(payload["code"], "<candidate>", "exec"), ns)
    fn = ns["transform"]
except BaseException:
    err = traceback.format_exc(limit=3)[-1500:]
    print(json.dumps([{"ok": False, "error": "load: " + err}] * len(payload["inputs"])))
    sys.exit(0)

def norm(g):
    if hasattr(g, "tolist"):
        g = g.tolist()
    g = [list(r) if not isinstance(r, list) else r for r in g]
    if not g or len(g) > 30 or not all(g):
        raise ValueError("grid must be 1..30 non-empty rows")
    w = len(g[0])
    if w > 30 or any(len(r) != w for r in g):
        raise ValueError("ragged or too-wide grid")
    res = []
    for r in g:
        row = []
        for v in r:
            iv = int(v)
            if iv != v or not 0 <= iv <= 9:
                raise ValueError(f"cell value {v!r} not in 0..9")
            row.append(iv)
        res.append(row)
    return res

for grid in payload["inputs"]:
    try:
        out.append({"ok": True, "output": norm(fn([list(r) for r in grid]))})
    except BaseException:
        out.append({"ok": False, "error": traceback.format_exc(limit=3)[-1500:]})
print(json.dumps(out))
"""


def run_program(code: str, inputs: list, timeout: float = 20.0, memory_mb: int = 2048,
                python: str = sys.executable) -> list[dict]:
    """Return one {ok, output|error} record per input grid."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin"), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    with tempfile.TemporaryDirectory(prefix="lean_sbx_") as cwd:
        try:
            proc = subprocess.run(
                [python, "-c", _RUNNER, str(memory_mb), str(int(timeout))],
                input=json.dumps({"code": code, "inputs": inputs}),
                capture_output=True, text=True, timeout=timeout + 5, cwd=cwd, env=env,
            )
        except subprocess.TimeoutExpired:
            return [{"ok": False, "error": "timeout"}] * len(inputs)
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        if len(result) == len(inputs):
            return result
    except (IndexError, ValueError):
        pass
    if proc.returncode in (-9, -24):
        return [{"ok": False, "error": "timeout (cpu limit)"}] * len(inputs)
    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-1500:]
    return [{"ok": False, "error": "crash: " + err}] * len(inputs)
