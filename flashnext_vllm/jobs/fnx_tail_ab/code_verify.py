#!/usr/bin/env python3
"""Run a model-written ARC `transform(grid)` on grids in a separate, resource-limited Python process.

direct_arm.py --code-verify asks every response for a ```python block defining transform(grid) before its final grid.
This module pulls that block out of the reply, runs it on the task's training inputs and the test input (in the
model's frame), and reports which training outputs it reproduces. A program that reproduces every training output and
returns a well-formed grid on the test input is "verified" (BARC, arXiv 2411.02272: a program that explains every
training pair beats direct prediction where both answer; Greenblatt's GPT-4o search and Poetiq select the same way).

The program runs in `python -I` with no access to this process's state: stdin carries {code, inputs}, stdout returns
one result per input. Limits: --timeout seconds of wall clock for the whole call, 2 s per input (SIGALRM), 4 GB of
address space and 30 s of CPU (Linux rlimits).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

RUNNER = r'''
import json, signal, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
except Exception:
    pass
req = json.loads(sys.stdin.read())
out = []

def emit(results):
    sys.stdout.write(json.dumps(results))
    sys.stdout.flush()

class Late(Exception):
    pass

def late(*_):
    raise Late("timed out after 2 s")

try:
    ns = {"__name__": "arc_program"}
    exec(compile(req["code"], "<transform>", "exec"), ns)
    fn = ns.get("transform")
    if not callable(fn):
        raise NameError("no function named transform")
except BaseException as e:
    emit([{"error": "definition: " + type(e).__name__ + ": " + str(e)[:200]}] * len(req["inputs"]))
    sys.exit(0)
if hasattr(signal, "SIGALRM"):
    signal.signal(signal.SIGALRM, late)
for grid in req["inputs"]:
    try:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(2)
        g = fn([list(r) for r in grid])
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        if hasattr(g, "tolist"):
            g = g.tolist()
        g = [[int(x) for x in (r.tolist() if hasattr(r, "tolist") else r)] for r in g]
        if not g or not g[0] or len({len(r) for r in g}) != 1 or len(g) > 30 or len(g[0]) > 30 \
                or any(not 0 <= x <= 9 for r in g for x in r):
            out.append({"error": "bad grid: %dx%s" % (len(g), len(g[0]) if g else 0)})
        else:
            out.append({"grid": g})
    except BaseException as e:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        out.append({"error": type(e).__name__ + ": " + str(e)[:200]})
emit(out)
'''

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(text):
    """The last fenced block that defines transform(); None when the reply has none (or it was cut off unclosed)."""
    blocks = [body for _, body in FENCE.findall(text or "") if re.search(r"^\s*def\s+transform\s*\(", body, re.M)]
    return blocks[-1] if blocks else None


def strip_code(text):
    """The reply with fenced blocks that define functions or import modules removed, so grid literals inside a
    program never parse as the answer; plain fenced grids stay."""
    return FENCE.sub(lambda m: "" if re.search(r"^\s*(def|import|from)\s", m.group(2), re.M) else m.group(0), text or "")


def run_program(code, inputs, timeout=20.0):
    """One result per input: {"grid": [[...]]} or {"error": "..."}."""
    try:
        p = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=json.dumps({"code": code, "inputs": inputs}),
                           capture_output=True, text=True, timeout=timeout)
        res = json.loads(p.stdout) if p.stdout.strip() else None
        if isinstance(res, list) and len(res) == len(inputs):
            return res
        err = (p.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return [{"error": "process: " + err[0][:200]}] * len(inputs)
    except subprocess.TimeoutExpired:
        return [{"error": "process: timed out after %g s" % timeout}] * len(inputs)
    except Exception as e:  # noqa: BLE001
        return [{"error": "process: " + repr(e)[:200]}] * len(inputs)


def check(code, task, test_index):
    """Run code on every training input and on test input test_index (all in the task's model frame)."""
    train = task["train"]
    res = run_program(code, [p["input"] for p in train] + [task["test"][test_index]["input"]])
    per = []
    for p, r in zip(train, res):
        g = r.get("grid")
        per.append({"ok": g == p["output"], "grid": g, "error": r.get("error")})
    test = res[-1]
    n_pass = sum(e["ok"] for e in per)
    return {"found": True, "n_train": len(train), "n_pass": n_pass, "test_grid": test.get("grid"),
            "test_error": test.get("error"), "verified": n_pass == len(train) and test.get("grid") is not None,
            "per": per}


def summary(cv):
    """The record fields (no grids except the test output)."""
    if not cv:
        return {"found": False}
    return {k: cv[k] for k in ("found", "n_train", "n_pass", "verified", "test_error")} | {
        "errors": [e["error"] for e in cv["per"] if e["error"]][:3]}


def feedback(cv, task, fmt, max_grids=1):
    """Execution report for the follow-up turn: per training example correct / error / wrong size / wrong cells,
    with the program's own output for the first max_grids wrong examples."""
    lines, shown = [], 0
    for i, (e, p) in enumerate(zip(cv["per"], task["train"])):
        want = p["output"]
        if e["ok"]:
            lines.append(f"Example {i + 1}: correct.")
        elif e["error"]:
            lines.append(f"Example {i + 1}: the function raised an error: {e['error']}")
        elif len(e["grid"]) != len(want) or len(e["grid"][0]) != len(want[0]):
            lines.append(f"Example {i + 1}: wrong size: expected {len(want)}x{len(want[0])}, "
                         f"got {len(e['grid'])}x{len(e['grid'][0])}.")
        else:
            bad = [(r, c) for r in range(len(want)) for c in range(len(want[0])) if e["grid"][r][c] != want[r][c]]
            where = "; ".join(f"row {r + 1} col {c + 1}: expected {want[r][c]}, got {e['grid'][r][c]}" for r, c in bad[:5])
            lines.append(f"Example {i + 1}: {len(bad)} of {len(want) * len(want[0])} cells wrong ({where}"
                         f"{'; ...' if len(bad) > 5 else ''}).")
        if not e["ok"] and e["grid"] is not None and shown < max_grids:
            lines.append(f"Your function's output for Example {i + 1}:\n{fmt(e['grid'])}")
            shown += 1
    if cv["n_pass"] == cv["n_train"]:
        lines.append(f"On the test input the function failed: {cv['test_error'] or 'no grid'}.")
    return "\n".join(lines)
