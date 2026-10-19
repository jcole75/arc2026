#!/usr/bin/env python3
"""Measure solver-write and verifier timing from preserved OpenCode event traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics


MUTATING_TOOLS = {"write", "edit", "apply_patch", "patch"}
SHELL_MUTATION = re.compile(r"(?:>|tee\s+|sed\s+-i|write_text|cp\s+).*solver\.py|solver\.py.*(?:>|write_text)")


def load_events(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def tool_input(row: dict) -> tuple[str, dict, str]:
    if row.get("type") != "tool_use":
        return "", {}, ""
    part = row.get("part") or {}
    state = part.get("state") or {}
    value = state.get("input") or {}
    output = str(state.get("output") or "")
    return str(part.get("tool") or ""), value if isinstance(value, dict) else {}, output


def references_solver(value: dict) -> bool:
    return any(str(value.get(key) or "").endswith("solver.py")
               for key in ("filePath", "path", "file", "target"))


def is_mutation(row: dict) -> bool:
    tool, value, _ = tool_input(row)
    if tool in MUTATING_TOOLS and references_solver(value):
        return True
    command = str(value.get("command") or "") if tool in {"bash", "shell"} else ""
    return bool(SHELL_MUTATION.search(command))


def is_test(row: dict) -> bool:
    tool, value, _ = tool_input(row)
    command = str(value.get("command") or "") if tool in {"bash", "shell"} else ""
    return "tests.py" in command


def summarize_task(task_dir: Path) -> dict:
    sandbox = task_dir / ".sandbox"
    event_path = sandbox / "solver.events.jsonl"
    primary = load_events(event_path) if event_path.exists() else []
    rescue_path = sandbox / "no_write_rescue.events.jsonl"
    rescue = load_events(rescue_path) if rescue_path.exists() else []
    repair_path = sandbox / "first_candidate_thinking_repair.events.jsonl"
    repair = load_events(repair_path) if repair_path.exists() else []
    events = primary + rescue + repair
    timestamps = [int(row["timestamp"]) for row in primary
                  if isinstance(row.get("timestamp"), (int, float))]
    first = min(timestamps) if timestamps else None
    last = max(timestamps) if timestamps else None
    primary_mutations = [int(row["timestamp"]) for row in primary if is_mutation(row)]
    rescue_mutations = [int(row["timestamp"]) for row in rescue if is_mutation(row)]
    repair_mutations = [int(row["timestamp"]) for row in repair if is_mutation(row)]
    mutation_times = primary_mutations + rescue_mutations + repair_mutations
    test_rows = [row for row in events if is_test(row)]
    test_times = [int(row["timestamp"]) for row in test_rows]
    training_pass_times = [int(row["timestamp"]) for row in test_rows
                           if "TRAINING_ONLY_VERIFICATION=true" in tool_input(row)[2]]
    finishes = [((row.get("part") or {}).get("tokens") or {}) for row in events
                if row.get("type") == "step_finish"]
    step_durations = []
    step_started = None
    for row in events:
        timestamp = row.get("timestamp")
        if not isinstance(timestamp, (int, float)):
            continue
        if row.get("type") == "step_start":
            step_started = timestamp
        elif row.get("type") == "step_finish" and step_started is not None:
            step_durations.append((timestamp - step_started) / 1000)
            step_started = None
    tool_counts = {}
    for row in events:
        tool, _, _ = tool_input(row)
        if tool:
            tool_counts[tool] = tool_counts.get(tool, 0) + 1
    solver_path = task_dir / "solver.py"
    solver_text = solver_path.read_text(errors="replace") if solver_path.exists() else ""
    offset = lambda stamp: (stamp - first) / 1000 if first is not None and stamp is not None else None
    return {
        "task_id": task_dir.name.removeprefix("scratch_"),
        "event_count": len(events),
        "primary_event_count": len(primary),
        "rescue_event_count": len(rescue),
        "repair_event_count": len(repair),
        "first_event_unix": first / 1000 if first is not None else None,
        "trace_seconds": (last - first) / 1000 if first is not None and last is not None else None,
        "first_solver_mutation_seconds": offset(min(primary_mutations)) if primary_mutations else None,
        "first_any_solver_mutation_seconds": offset(min(mutation_times)) if mutation_times else None,
        "first_rescue_mutation_seconds": offset(min(rescue_mutations)) if rescue_mutations else None,
        "first_repair_mutation_seconds": offset(min(repair_mutations)) if repair_mutations else None,
        "first_verifier_call_seconds": offset(min(test_times)) if test_times else None,
        "first_training_pass_seconds": offset(min(training_pass_times)) if training_pass_times else None,
        "solver_mutation_count": len(primary_mutations),
        "all_stage_solver_mutation_count": len(mutation_times),
        "verifier_call_count": len(test_times),
        "training_pass_count": len(training_pass_times),
        "tool_call_count": sum(row.get("type") == "tool_use" for row in events),
        "tool_counts": tool_counts,
        "step_count": len(step_durations),
        "max_step_seconds": max(step_durations) if step_durations else None,
        "median_step_seconds": statistics.median(step_durations) if step_durations else None,
        "input_tokens": sum(int(row.get("input") or 0) for row in finishes),
        "output_tokens": sum(int(row.get("output") or 0) for row in finishes),
        "reasoning_tokens": sum(int(row.get("reasoning") or 0) for row in finishes),
        "max_step_output_tokens": max(
            (int(row.get("output") or 0) for row in finishes), default=None
        ),
        "final_solver_bytes": len(solver_text.encode()),
        "final_solver_modified": bool(solver_text) and "raise NotImplementedError" not in solver_text,
    }


def aggregate(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return {
        "count": len(values),
        "median": statistics.median(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scratch = args.run / "text/pilot/scratch"
    if not scratch.is_dir():
        scratch = args.run / "trace_scratch"
    task_dirs = sorted(path for path in scratch.glob("scratch_*") if path.is_dir())
    rows = [summarize_task(path) for path in task_dirs]
    payload = {
        "schema": "opencode-trace-latency-audit-v1",
        "run": str(args.run),
        "task_workspace_count": len(rows),
        "modified_solver_tasks": sum(row["final_solver_modified"] for row in rows),
        "tasks_with_training_pass_event": sum(row["training_pass_count"] > 0 for row in rows),
        "latency": {key: aggregate(rows, key) for key in (
            "trace_seconds", "first_solver_mutation_seconds", "first_any_solver_mutation_seconds",
            "first_rescue_mutation_seconds", "first_repair_mutation_seconds", "first_verifier_call_seconds",
            "first_training_pass_seconds", "max_step_seconds", "median_step_seconds",
            "max_step_output_tokens",
        )},
        "tasks": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: payload[key] for key in (
        "task_workspace_count", "modified_solver_tasks", "tasks_with_training_pass_event", "latency"
    )}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
