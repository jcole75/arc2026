#!/usr/bin/env python3
"""Seal a fully attempted NVARC partition containing explicit fallback outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--expected-updates", type=int, required=True)
    parser.add_argument("--expected-decode-batches", type=int, required=True)
    args = parser.parse_args()

    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    require(source != output, "recovery output must preserve the source directory")
    require(not output.exists(), "recovery output already exists")
    summary_path = source / "summary.json"
    submission_path = source / "submission.json"
    run_log_path = source / "run.log"
    exit_path = source / "RUNNER_EXIT_CODE"
    for path in (summary_path, submission_path, run_log_path, exit_path):
        require(path.is_file(), f"missing source artifact: {path}")

    summary = load(summary_path)
    submission = load(submission_path)
    challenges = load(args.challenges.resolve())
    log = run_log_path.read_text(encoding="utf-8")
    task_ids = summary.get("task_ids")
    require(isinstance(task_ids, list) and task_ids, "source task list missing")
    require(set(submission) == set(task_ids), "submission task coverage drift")
    require(
        summary.get("prediction_only") is True and summary.get("solutions_path") is None, "source is not label-free"
    )
    require(summary.get("runtime_errors") == [], "source contains runtime errors")
    require(exit_path.read_text(encoding="utf-8").strip() == "1", "unexpected source exit status")
    require("decoded/result key coverage does not match the selected panel" in log, "unexpected source failure")

    expected_keys = {
        f"{task_id}_{query_index}" for task_id in task_ids for query_index in range(len(challenges[task_id]["test"]))
    }
    decoded = set(summary.get("decoded_result_keys") or [])
    results = set(summary.get("result_keys") or [])
    require(decoded == results, "decoded/result drift before recovery")
    fallbacks = expected_keys - results
    require(fallbacks, "source has no fallback result to recover")

    task_evidence = []
    for task_id in task_ids:
        finished = re.findall(rf"finished {re.escape(task_id)} in ([0-9.]+)s", log)
        updates = re.findall(rf"training stats for puzzle {re.escape(task_id)}: TrainOutput\(global_step=(\d+)", log)
        decode_batches = len(re.findall(rf"decoding \['{re.escape(task_id)}_", log))
        require(len(finished) == 1, f"missing/duplicate finish receipt: {task_id}")
        require(updates == [str(args.expected_updates)], f"update receipt drift: {task_id}")
        require(decode_batches == args.expected_decode_batches, f"decode batch receipt drift: {task_id}")
        task_evidence.append(
            {
                "task_id": task_id,
                "elapsed_seconds": float(finished[0]),
                "optimizer_updates": int(updates[0]),
                "decode_batches_attempted": decode_batches,
            }
        )

    output.mkdir(parents=True)
    copied = []
    for name in (
        "GPU_BEFORE.xml",
        "RUNNER_EXIT_CODE",
        "STARTED",
        "gpu_samples.csv",
        "preregistration.json",
        "run.log",
        "submission.json",
    ):
        source_path = source / name
        if source_path.is_file():
            shutil.copy2(source_path, output / name)
            copied.append(name)
    shutil.copy2(summary_path, output / "summary.original_incomplete.json")

    recovered = dict(summary)
    recovered.update(
        {
            "output_dir": str(output),
            "run_valid": True,
            "worker_queue_drained": True,
            "fallback_result_keys": sorted(fallbacks),
            "completion_policy": (
                "all tasks completed configured updates and decode batches; "
                "zero-valid-decode queries retain canonical submission fallback"
            ),
            "recovered_from_completed_prediction": True,
            "source_run_dir": str(source),
        }
    )
    atomic_json(output / "summary.json", recovered)
    receipt = {
        "schema": "nvarc-completed-fallback-partition-recovery-v1",
        "status": "recovered_prediction_only",
        "source_run_dir": str(source),
        "output_run_dir": str(output),
        "fallback_result_keys": sorted(fallbacks),
        "task_evidence": task_evidence,
        "copied_files": copied,
        "source_hashes": {
            "summary_sha256": sha256(summary_path),
            "submission_sha256": sha256(submission_path),
            "run_log_sha256": sha256(run_log_path),
            "runner_exit_code_sha256": sha256(exit_path),
        },
        "recovered_hashes": {
            "summary_sha256": sha256(output / "summary.json"),
            "submission_sha256": sha256(output / "submission.json"),
            "run_log_sha256": sha256(output / "run.log"),
        },
    }
    atomic_json(output / "fallback_recovery_receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
