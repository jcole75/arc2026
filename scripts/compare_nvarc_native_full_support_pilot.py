#!/usr/bin/env python3
"""Compare a scored native full-support pilot with scored groupwise input-only arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def subset_score(score: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    per_task = score["per_task"]
    if not set(task_ids) <= set(per_task):
        raise ValueError("input score does not cover the native pilot panel")
    exact_tasks = [task_id for task_id in task_ids if per_task[task_id]["solved"]]
    query_scores = [float(query["best"]) for task_id in task_ids for query in per_task[task_id]["queries"]]
    return {
        "exact_tasks": exact_tasks,
        "exact_task_count": len(exact_tasks),
        "task_count": len(task_ids),
        "macro_best_attempt_cell_accuracy": sum(query_scores) / len(query_scores),
    }


def peak_gpu_used_mib(paths: Path | list[Path]) -> int:
    if isinstance(paths, Path):
        paths = [paths]
    values = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 3:
                values.append(int(float(fields[2])))
    if not values:
        raise ValueError("no GPU memory samples")
    return max(values)


def native_training_receipts(paths: Path | list[Path], task_ids: list[str]) -> dict[str, Any]:
    if isinstance(paths, Path):
        paths = [paths]
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "training stats for " not in line or "TrainOutput(" not in line:
                continue
            task_match = re.search(r"training stats for (?:group \[([^]]+)]|puzzle ([^:]+)):", line)
            step_match = re.search(r"global_step=(\d+)", line)
            loss_match = re.search(r"training_loss=([^, )]+)", line)
            runtime_match = re.search(r"'train_runtime': ([^, }]+)", line)
            flops_match = re.search(r"'total_flos': ([^, }]+)", line)
            if not all((task_match, step_match, loss_match, runtime_match, flops_match)):
                raise ValueError("unable to parse native training receipt")
            rows.append(
                {
                    "task_id": task_match.group(1) or task_match.group(2),
                    "optimizer_steps": int(step_match.group(1)),
                    "training_loss": float(loss_match.group(1)),
                    "train_runtime": float(runtime_match.group(1)),
                    "total_flos": float(flops_match.group(1)),
                }
            )
    row_ids = [row["task_id"] for row in rows]
    if len(row_ids) != len(set(row_ids)) or set(row_ids) != set(task_ids):
        raise ValueError("native training receipts do not exactly cover the pilot panel")
    by_task = {row["task_id"]: row for row in rows}
    rows = [by_task[task_id] for task_id in task_ids]
    return {
        "per_task": rows,
        "optimizer_steps": sum(row["optimizer_steps"] for row in rows),
        "train_runtime": sum(row["train_runtime"] for row in rows),
        "total_flos": sum(row["total_flos"] for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-score", type=Path, required=True)
    parser.add_argument("--native-summary", type=Path, required=True)
    parser.add_argument("--native-gpu-samples", type=Path, action="append", required=True)
    parser.add_argument("--native-log", type=Path, action="append", required=True)
    parser.add_argument("--input-analysis", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()

    native_score_path = args.native_score.resolve()
    native_summary_path = args.native_summary.resolve()
    native_gpu_paths = [path.resolve() for path in args.native_gpu_samples]
    native_log_paths = [path.resolve() for path in args.native_log]
    native_receipt = json.loads(native_score_path.read_text(encoding="utf-8"))
    native_summary = json.loads(native_summary_path.read_text(encoding="utf-8"))
    if native_receipt.get("status") != "complete":
        raise ValueError("native score is incomplete")
    if native_receipt.get("solutions_opened_after_prediction_audit") is not True:
        raise ValueError("native score lacks label-boundary receipt")
    if native_summary.get("prediction_only") is not True or native_summary.get("score") is not None:
        raise ValueError("native prediction summary is not label-safe")
    native_score = native_receipt["score"]
    task_ids = list(native_score["per_task"])
    native_elapsed = float(native_summary["elapsed_seconds"])
    native_exact = set(native_score["exact_tasks"])

    records = []
    seen = set()
    analysis_hashes = {}
    for source_arg in args.input_analysis:
        source = source_arg.resolve()
        analysis_hashes[str(source)] = sha256(source)
        analysis = json.loads(source.read_text(encoding="utf-8"))
        if analysis.get("status") != "complete":
            raise ValueError(f"input analysis incomplete: {source}")
        for record in analysis["records"]:
            arm = record["arm"]
            if arm in seen:
                raise ValueError(f"duplicate input arm: {arm}")
            seen.add(arm)
            score = subset_score(record["score"], task_ids)
            input_exact = set(score["exact_tasks"])
            ttt_seconds = float(record["ttt_seconds"])
            decode_seconds = float(record["decode_seconds"])
            input_task_count = int(record["score"]["task_count"])
            input_seconds_per_task = (ttt_seconds + decode_seconds) / input_task_count
            native_seconds_per_task = native_elapsed / len(task_ids)
            records.append(
                {
                    "arm": arm,
                    "pilot_score": score,
                    "native_exact_tasks": sorted(native_exact),
                    "input_unique_exact_tasks": sorted(input_exact - native_exact),
                    "native_unique_exact_tasks": sorted(native_exact - input_exact),
                    "union_exact_tasks": sorted(native_exact | input_exact),
                    "union_exact_task_count": len(native_exact | input_exact),
                    "observed_input_panel_task_count": input_task_count,
                    "observed_input_ttt_seconds": ttt_seconds,
                    "observed_input_decode_seconds": decode_seconds,
                    "observed_input_optimizer_updates": record.get("global_optimizer_updates"),
                    "observed_input_training_examples": record.get("training_examples"),
                    "observed_input_training_examples_per_task": record.get("training_examples_per_task"),
                    "input_seconds_per_task": input_seconds_per_task,
                    "native_seconds_per_task": native_seconds_per_task,
                    "input_throughput_speedup_vs_native": (native_seconds_per_task / input_seconds_per_task),
                    "input_torch_peak_allocated_mib": max(
                        int(record["peak_ttt_allocated_bytes"]),
                        int(record["peak_decode_allocated_bytes"]),
                    )
                    / 2**20,
                }
            )

    output = {
        "schema": "nvarc-native-full-support-vs-input-only-pilot-v2",
        "status": "complete",
        "task_ids": task_ids,
        "native": {
            "score": {
                key: native_score[key]
                for key in (
                    "exact_tasks",
                    "exact_task_count",
                    "task_count",
                    "macro_best_attempt_cell_accuracy",
                )
            },
            "elapsed_seconds": native_elapsed,
            "seconds_per_task": native_elapsed / len(task_ids),
            "nvidia_peak_used_mib": peak_gpu_used_mib(native_gpu_paths),
            "training": native_training_receipts(native_log_paths, task_ids),
        },
        "records": records,
        "hashes": {
            "native_score_sha256": sha256(native_score_path),
            "native_summary_sha256": sha256(native_summary_path),
            "native_gpu_samples_sha256": {str(path): sha256(path) for path in native_gpu_paths},
            "native_log_sha256": {str(path): sha256(path) for path in native_log_paths},
            "input_analysis_sha256": analysis_hashes,
        },
        "memory_metric_note": (
            "native memory is device-wide nvidia-smi used memory; input memory is PyTorch "
            "peak allocated memory, so compare cautiously"
        ),
    }
    atomic_write(args.output.resolve(), json.dumps(output, indent=2, sort_keys=True) + "\n")
    if args.markdown_output:
        rows = [
            "| Arm | Exact | Cell | Unique vs full | Union | Throughput speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for record in records:
            score = record["pilot_score"]
            rows.append(
                f"| {record['arm']} | {score['exact_task_count']}/{score['task_count']} | "
                f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
                f"{len(record['input_unique_exact_tasks'])} | {record['union_exact_task_count']} | "
                f"{record['input_throughput_speedup_vs_native']:.2f}x |"
            )
        native = output["native"]
        text = (
            "# Native full-support versus input-only pilot\n\n"
            f"Native full support: {native['score']['exact_task_count']}/{len(task_ids)} exact, "
            f"{100 * native['score']['macro_best_attempt_cell_accuracy']:.2f}% macro cell, "
            f"{native['seconds_per_task']:.2f} seconds/task.\n\n" + "\n".join(rows) + "\n"
        )
        atomic_write(args.markdown_output.resolve(), text)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
