#!/usr/bin/env python3
"""Summarize a Qwen3.5 ARC LoRA run, including evaluator-faithful cell accuracy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Any

from qwen38_arc_session_report import cell_stats


SPLITS = ("base_dev", "base_holdout30", "dev", "holdout30")
LOG_LABELS = {
    "base_dev": "base-dev",
    "base_holdout30": "base-holdout30",
    "dev": "sft-dev",
    "holdout30": "sft-holdout30",
}


def summarize_split(result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("rows_detail") or []
    row_level_available = bool(rows)
    cell_correct = 0
    cell_total = 0
    shape_rows = 0
    for row in rows:
        stats = cell_stats(row.get("prediction"), row.get("target"))
        cell_correct += int(stats["cell_correct"])
        cell_total += int(stats["cell_total"])
        shape_rows += int(stats["shape_match"])
    row_count = int(result.get("rows", len(rows)))
    exact_rows = int(result.get("exact_rows", 0))
    parse_rows = int(result.get("parse_rows", 0))
    task_count = int(result.get("tasks", 0))
    exact_tasks = int(result.get("exact_tasks", 0))
    elapsed = float(result.get("elapsed_seconds", 0.0))
    generated_tokens = int(result.get("generated_tokens", 0))
    cap_metadata_available = bool(rows) and all("hit_token_cap" in row for row in rows)
    capped_queries = sum(bool(row.get("hit_token_cap")) for row in rows) if cap_metadata_available else None
    return {
        "queries": row_count,
        "exact_queries": exact_rows,
        "exact_query_rate": exact_rows / row_count if row_count else 0.0,
        "parsed_queries": parse_rows,
        "parse_rate": parse_rows / row_count if row_level_available and row_count else None,
        "shape_correct_queries": shape_rows,
        "shape_accuracy": shape_rows / row_count if row_level_available and row_count else None,
        "cell_correct": cell_correct,
        "cell_total": cell_total,
        "cell_accuracy": cell_correct / cell_total if row_level_available and cell_total else None,
        "tasks": task_count,
        "exact_tasks": exact_tasks,
        "exact_task_rate": exact_tasks / task_count if task_count else 0.0,
        "elapsed_seconds": elapsed,
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / elapsed if elapsed else 0.0,
        "capped_queries": capped_queries,
        "cap_rate": capped_queries / row_count if capped_queries is not None and row_count else None,
        "row_level_metrics_available": row_level_available,
    }


def cap_stats_from_log(log_path: Path, label: str, expected_rows: int, cap: int) -> dict[str, Any] | None:
    if not log_path.is_file():
        return None
    pattern = re.compile(
        rf"^\[{re.escape(label)}\]\s+(\d+)/(\d+)\s+queries\s+.*\bgen_tokens=(\d+)\b"
    )
    cumulative: list[int] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            cumulative.append(int(match.group(3)))
    if len(cumulative) != expected_rows:
        return None
    previous = 0
    per_query = []
    for value in cumulative:
        per_query.append(value - previous)
        previous = value
    if any(value < 0 or value > cap for value in per_query):
        return None
    capped = sum(value >= cap for value in per_query)
    return {
        "capped_queries": capped,
        "cap_rate": capped / expected_rows if expected_rows else 0.0,
        "cap_metadata_source": "run_log_cumulative_tokens",
    }


def build_report(run: dict[str, Any], source: Path) -> dict[str, Any]:
    splits = {name: summarize_split(run[name]) for name in SPLITS if name in run}
    cap = int((run.get("hyperparameters") or {}).get("max_new_tokens", 0))
    log_path = source.parent.parent / "run.log"
    if cap > 0:
        for name, row in splits.items():
            if row["capped_queries"] is not None:
                row["cap_metadata_source"] = "rows_detail"
                continue
            recovered = cap_stats_from_log(log_path, LOG_LABELS[name], int(row["queries"]), cap)
            if recovered is not None:
                row.update(recovered)
    comparisons: dict[str, Any] = {}
    for name, base_name in (("dev", "base_dev"), ("holdout30", "base_holdout30")):
        if name not in splits or base_name not in splits:
            continue
        current, base = splits[name], splits[base_name]
        comparisons[name] = {
            "exact_queries_delta": current["exact_queries"] - base["exact_queries"],
            "exact_tasks_delta": current["exact_tasks"] - base["exact_tasks"],
            "cell_accuracy_delta": (
                current["cell_accuracy"] - base["cell_accuracy"]
                if current["cell_accuracy"] is not None and base["cell_accuracy"] is not None
                else None
            ),
            "parse_rate_delta": (
                current["parse_rate"] - base["parse_rate"]
                if current["parse_rate"] is not None and base["parse_rate"] is not None
                else None
            ),
        }
    dev = comparisons.get("dev")
    return {
        "status": run.get("status"),
        "source_run_json": str(source),
        "source_run_log": str(log_path) if log_path.is_file() else None,
        "selection_contract": "Select or reject adapters using task-disjoint dev only; holdout30 is report-only.",
        "single_run_warning": "A single post-training result is not sufficient evidence of repeatability.",
        "dev_improved_exact_tasks": bool(dev and dev["exact_tasks_delta"] > 0),
        "splits": splits,
        "comparisons": comparisons,
        "training": {
            "seconds": run.get("train_seconds"),
            "updates": run.get("updates"),
            "train_batch_size": run.get("train_batch_size"),
            "inference_batch_size": run.get("inference_batch_size"),
            "hyperparameters": run.get("hyperparameters"),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Qwen3.5-27B ARC LoRA result",
        "",
        report["selection_contract"],
        "",
        "| Split | Exact queries | Exact tasks | Cell accuracy | Parse rate | Runtime |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in SPLITS:
        if name not in report["splits"]:
            continue
        row = report["splits"][name]
        cell_text = (
            f"{100 * row['cell_accuracy']:.2f}%"
            if row["cell_accuracy"] is not None
            else "unavailable"
        )
        parse_text = (
            f"{100 * row['parse_rate']:.2f}%"
            if row["parse_rate"] is not None
            else "unavailable"
        )
        lines.append(
            f"| {name} | {row['exact_queries']}/{row['queries']} "
            f"({100 * row['exact_query_rate']:.2f}%) | {row['exact_tasks']}/{row['tasks']} "
            f"({100 * row['exact_task_rate']:.2f}%) | {cell_text} | "
            f"{parse_text} | {row['elapsed_seconds'] / 3600:.2f} h |"
        )
    lines.extend(["", f"Warning: {report['single_run_warning']}", ""])
    return "\n".join(lines)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_json", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = json.loads(args.run_json.read_text(encoding="utf-8"))
    report = build_report(run, args.run_json)
    output = args.output or args.run_json.with_name("score_report.json")
    atomic_write(output, json.dumps(report, indent=2) + "\n")
    atomic_write(output.with_suffix(".md"), render_markdown(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
