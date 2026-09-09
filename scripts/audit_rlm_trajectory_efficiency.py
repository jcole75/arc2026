#!/usr/bin/env python3
"""Bounded, label-safe metrics for archived OpenCode RLM trajectories.

This reads only each task's tool_trace.json and settings.json. It uses tool
output hashes and exception marker classes; it does not load records,
submission files, query labels, or prediction grids.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path

EXCEPTIONS = {
    name: re.compile(r"(?:^|\s)" + name + r":", re.IGNORECASE)
    for name in ("TypeError", "IndexError", "KeyError", "SyntaxError", "NameError", "TimeoutError")
}


def sha_text(value: object) -> str:
    text = value if isinstance(value, str) else repr(value)
    return hashlib.sha256(text.encode()).hexdigest()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    rank = fraction * (len(values) - 1)
    lo, hi = int(rank), min(len(values) - 1, int(rank) + 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--archive-root",
        type=Path,
        default=Path("/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907"),
    )
    ap.add_argument("--status", type=Path, default=Path("eval_out/opencode_rlm_public_eval120_uncapped_20260907/LIVE_STATUS.json"))
    args = ap.parse_args()
    tasks_root = args.archive_root / "distillation_archive" / "tasks"
    task_dirs = sorted(p for p in tasks_root.iterdir() if p.is_dir())

    solver_seconds: list[float] = []
    tool_events: list[int] = []
    pass_fractions: list[float] = []
    extra_failed_fractions: list[float] = []
    read_events = eligible_read_calls = unique_path_content = identical_repeats = repeat_tasks = 0
    excluded_failed_or_empty_reads = 0
    excluded_failed_or_empty_repeat_pairs = 0
    repeated_by_path: collections.Counter[str] = collections.Counter()
    tool_errors: collections.Counter[str] = collections.Counter()
    error_tasks: collections.defaultdict[str, set[str]] = collections.defaultdict(set)
    exception_tasks: collections.defaultdict[str, set[str]] = collections.defaultdict(set)
    exception_lines: collections.Counter[str] = collections.Counter()
    first_write_half = first_write_three_quarters = first_write_missing = 0
    stop_on_training_pass_tasks = 0
    task_rows = 0

    for task_dir in task_dirs:
        trace = json.loads((task_dir / "tool_trace.json").read_text())["0"]
        solver = next((stage for stage in trace.get("stages", []) if stage.get("name") == "solver"), None)
        if solver is None:
            continue
        task_rows += 1
        events = solver.get("tool_trace", [])
        seconds = float(solver.get("seconds") or 0.0)
        solver_seconds.append(seconds)
        tool_events.append(len(events))
        settings = json.loads((task_dir / "settings.json").read_text()).get("0", {}).get("settings", {})
        stop_on_training_pass_tasks += bool(settings.get("stop_on_training_pass"))

        snapshots = (solver.get("model_result") or {}).get("training_snapshot_journal") or []
        passing = [x for x in snapshots if isinstance(x, dict) and x.get("passed")]
        if passing and seconds:
            pass_fractions.append(float(passing[-1].get("elapsed_seconds") or 0.0) / seconds)
        for snapshot in snapshots:
            if isinstance(snapshot, dict) and not snapshot.get("passed") and int(snapshot.get("solver_bytes") or 0) > 212 and seconds:
                extra_failed_fractions.append(float(snapshot.get("elapsed_seconds") or 0.0) / seconds)

        reads: collections.Counter[tuple[str, str]] = collections.Counter()
        excluded_reads: collections.Counter[tuple[str, str]] = collections.Counter()
        code_indices: list[int] = []
        for index, event in enumerate(events):
            name = event.get("name")
            args_obj = event.get("arguments") or {}
            if event.get("status") != "completed":
                tool_errors[name] += 1
                error_tasks[name].add(task_dir.name)
            if name == "read":
                path = args_obj.get("filePath") or args_obj.get("path") or args_obj.get("file_path")
                if isinstance(path, str):
                    read_events += 1
                    output = event.get("output")
                    if event.get("status") != "completed" or not isinstance(output, str) or not output:
                        excluded_reads[(path, sha_text(output))] += 1
                    else:
                        reads[(path, sha_text(output))] += 1
                        eligible_read_calls += 1
            if name in ("write", "edit"):
                path = args_obj.get("filePath") or args_obj.get("path") or ""
                if isinstance(path, str) and path.endswith(".py"):
                    code_indices.append(index)
            if name == "bash":
                output = str(event.get("output") or "")
                for exception_name, pattern in EXCEPTIONS.items():
                    matches = sum(bool(pattern.search(line)) for line in output.splitlines())
                    if matches:
                        exception_lines[exception_name] += matches
                        exception_tasks[exception_name].add(task_dir.name)
        unique_path_content += len(reads)
        repeats = sum(count - 1 for count in reads.values() if count > 1)
        excluded_failed_or_empty_reads += sum(excluded_reads.values())
        excluded_failed_or_empty_repeat_pairs += sum(count - 1 for count in excluded_reads.values() if count > 1)
        identical_repeats += repeats
        if repeats:
            repeat_tasks += 1
        for (path, _), count in reads.items():
            if count > 1:
                repeated_by_path[path] += count - 1
        if code_indices:
            fraction = min(code_indices) / max(1, len(events))
            first_write_half += fraction >= 0.5
            first_write_three_quarters += fraction >= 0.75
        else:
            first_write_missing += 1

    status = json.loads(args.status.read_text()) if args.status.exists() else {}
    exception_union = set().union(*(values for values in exception_tasks.values())) if exception_tasks else set()
    result = {
        "schema": "opencode-rlm-trajectory-efficiency-metrics-v1",
        "run_id": status.get("run_id"),
        "live_status_generated_utc": status.get("generated_utc"),
        "archived_task_directories": task_rows,
        "stop_on_training_pass_tasks": stop_on_training_pass_tasks,
        "solver_stage_seconds": {
            "sum": sum(solver_seconds),
            "median": statistics.median(solver_seconds) if solver_seconds else None,
            "p90": percentile(solver_seconds, 0.9),
        },
        "tool_events": {
            "total": sum(tool_events),
            "median_per_task": statistics.median(tool_events) if tool_events else None,
            "p90_per_task": percentile([float(x) for x in tool_events], 0.9),
        },
        "training_snapshot_timing": {
            "passing_tasks": len(pass_fractions),
            "pass_fraction_median": statistics.median(pass_fractions) if pass_fractions else None,
            "pass_fraction_min": min(pass_fractions) if pass_fractions else None,
            "pass_fraction_max": max(pass_fractions) if pass_fractions else None,
            "additional_nonstub_failed_snapshots": len(extra_failed_fractions),
            "additional_failed_fraction_median": statistics.median(extra_failed_fractions) if extra_failed_fractions else None,
            "additional_failed_fraction_p10": percentile(extra_failed_fractions, 0.1),
            "additional_failed_fraction_p90": percentile(extra_failed_fractions, 0.9),
        },
        "explicit_python_write_sequence": {
            "after_half_tool_events": first_write_half,
            "after_three_quarters_tool_events": first_write_three_quarters,
            "missing": first_write_missing,
            "definition": "write/edit events with a .py filePath only; bash redirections and wall-clock source creation are excluded",
        },
        "unchanged_read_repeats": {
            "read_events_total": read_events,
            "eligible_completed_nonempty_read_calls": eligible_read_calls,
            "excluded_failed_or_empty_read_events": excluded_failed_or_empty_reads,
            "excluded_failed_or_empty_repeat_pairs": excluded_failed_or_empty_repeat_pairs,
            "unique_path_content_observations": unique_path_content,
            "identical_repeats": identical_repeats,
            "tasks_with_repeats": repeat_tasks,
            "repeat_counts_by_path": dict(sorted(repeated_by_path.items())),
            "definition": "same task + path + SHA-256 of a nonempty output from a completed read; failed/empty reads are excluded, and this is not a claim that every read was a whole-file read",
        },
        "training_exception_markers": {
            "tasks_with_any": len(exception_union),
            "task_counts": {name: len(values) for name, values in sorted(exception_tasks.items())},
            "line_counts": dict(sorted(exception_lines.items())),
        },
        "tool_errors": {
            "counts": dict(sorted(tool_errors.items())),
            "task_counts": {name: len(values) for name, values in sorted(error_tasks.items())},
        },
        "label_safety": {
            "query_labels_read": False,
            "host_scores_read": False,
            "submission_contents_read": False,
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
