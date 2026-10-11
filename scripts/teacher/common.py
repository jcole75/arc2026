"""C5 contracts shared by selection, teacher generation, and host grading."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "arc2-c5-teacher-v1"
EFFICIENT = json.loads((ROOT / "scripts/promptopt/variants.json").read_text())["efficient"]["extra"]
SAFE_IMPORTS = {"collections", "math", "itertools", "functools", "copy", "heapq", "bisect",
                "fractions", "statistics", "re", "operator"}
FORBIDDEN_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "globals",
                   "locals", "vars", "input", "breakpoint", "help"}


def now():
    return datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def turn_costs(turns):
    """Codex 0.162 turn.completed reports THREAD-cumulative counters, including resumes.

    Preserve raw receipts and take differences within each thread. A first turn may
    include multiple internal model requests, so using last_token_usage alone loses cost.
    """
    previous, result = {}, []
    for turn in turns:
        raw = turn.get("usage") or {}
        thread = turn.get("thread")
        before = previous.get(thread, {})
        usage = {key: value - before.get(key, 0) for key, value in raw.items()}
        if any(value < 0 for value in usage.values()):
            raise ValueError("Cumulative CLI usage regressed within a teacher thread")
        if raw:
            previous[thread] = raw
        result.append({**turn, "usage": usage, "raw_cumulative_cli_usage": raw,
                       "usage_accounting": "thread-cumulative difference"})
    return result


def grid_ok(grid):
    return (isinstance(grid, list) and 0 < len(grid) <= 30 and all(isinstance(row, list) for row in grid)
            and 0 < len(grid[0]) <= 30 and all(len(row) == len(grid[0]) for row in grid)
            and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row))


def parse_reply(text):
    """Accept a single JSON object, optionally fenced; reject prose/truncation."""
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Reply must be one JSON object")
    return value


def audit_target(target):
    """Conservative automated checks; final acceptance also needs host execution."""
    errors = []
    explanation, program = target.get("explanation", ""), target.get("program", "")
    if not isinstance(explanation, str) or len(explanation.strip()) < 40:
        errors.append("missing or too short standalone explanation")
    elif re.search(r"\b(previous|earlier|prior) (attempt|answer|response|trace|solution)|"
                   r"\b(feedback|student|teacher|ground.truth|gold (grid|answer))\b|"
                   r"\bas (discussed|explained|mentioned) (above|before)\b", explanation, re.I):
        errors.append("explanation depends on prior attempt or privileged feedback")
    if not isinstance(program, str) or len(program) > 100_000:
        return errors + ["invalid program string"]
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError) as exc:
        return errors + ["invalid Python: " + str(exc)]
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "transform"]
    if len(funcs) != 1 or len(funcs[0].args.args) != 1 or funcs[0].args.vararg or funcs[0].args.kwarg:
        errors.append("requires exactly one synchronous transform(grid)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name not in SAFE_IMPORTS for a in node.names):
            errors.append("import outside standard-library allowlist")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in SAFE_IMPORTS
                                                or any(a.name == "*" for a in node.names)):
            errors.append("import outside standard-library allowlist")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            errors.append("forbidden call: " + node.func.id)
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name.startswith("__"):
                errors.append("dunder access")
    if re.search(r"\b[0-9a-f]{8}\b", program):
        errors.append("task identifier embedded in program")
    return sorted(set(errors))


def execute(program, grids, timeout=12):
    """No repository, labels, host home, or network is visible to candidate Python."""
    command = ["bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
               "--ro-bind", "/lib64", "/lib64", "--ro-bind",
               str(Path(__file__).with_name("worker.py")), "/worker.py", "--proc", "/proc",
               "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--unshare-all",
               "--die-with-parent", "/usr/bin/python3", "-I", "/worker.py"]
    try:
        result = subprocess.run(command, input=json.dumps({"program": program, "grids": grids}),
                                text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            return {"error": f"sandbox rc={result.returncode}: {result.stderr[-500:]}"}
        return json.loads(result.stdout)
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def verify_training(target, task):
    errors = audit_target(target)
    if errors:
        return {"passed": False, "audit_errors": errors, "pairs": []}
    run = execute(target["program"], [p["input"] for p in task["train"]])
    if run.get("error"):
        return {"passed": False, "execution_error": run["error"], "pairs": []}
    pairs = []
    for index, (result, pair) in enumerate(zip(run["results"], task["train"])):
        valid = grid_ok(result.get("output"))
        passed = valid and result["output"] == pair["output"] and result["immutable"] and result["deterministic"]
        pairs.append({"index": index, "passed": passed, "valid_grid": valid,
                      "immutable": result["immutable"], "deterministic": result["deterministic"],
                      "output": result.get("output")})
    return {"passed": len(pairs) == len(task["train"]) and all(p["passed"] for p in pairs), "pairs": pairs}


def verify_predictions(target, task):
    """Label-free host execution: compare the program with the teacher's own grids."""
    run = execute(target["program"], [p["input"] for p in task["test"]])
    if run.get("error"):
        return {"passed": False, "execution_error": run["error"], "tests": []}
    predictions = target.get("predicted_test_outputs", [])
    tests = [{"index": i, "passed": i < len(predictions) and grid_ok(r.get("output"))
              and grid_ok(predictions[i]) and r["output"] == predictions[i]
              and r["immutable"] and r["deterministic"]}
             for i, r in enumerate(run.get("results", []))]
    return {"passed": len(tests) == len(predictions) == len(task["test"])
            and all(t["passed"] for t in tests), "tests": tests}


def load_panel(out):
    """Generation loads only this label-free file, never host/solutions.json."""
    panel = json.loads((Path(out) / "panel.json").read_text())
    if panel["schema"] != SCHEMA or panel["split"] != "training":
        raise ValueError("Requires C5 training-only panel")
    if digest(panel["tasks"]) != panel["tasks_sha256"]:
        raise ValueError("Panel task hash mismatch")
    if (len(set(panel["task_ids"])) != len(panel["task_ids"])
            or set(panel["task_ids"]) != set(panel["tasks"])
            or digest(panel["task_ids"]) != panel["task_ids_sha256"]):
        raise ValueError("Panel task-ID hash mismatch")
    if any("output" in pair for task in panel["tasks"].values() for pair in task["test"]):
        raise ValueError("Test labels must not occur in the generation panel")
    return panel
