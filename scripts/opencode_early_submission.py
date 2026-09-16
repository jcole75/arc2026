#!/usr/bin/env python3
"""Publish immutable, label-free top-two submissions from completed host candidates.

This observer never executes code or opens solutions. It records when it actually
observes durable candidates; source timestamps are never used as answer times.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.opencode_early_answer_worker import challenge_projection_sha256, publish_immutable
from scripts.opencode_early_candidate_selection import parse_candidate, select_top2_distinct
from scripts.opencode_early_snapshot_queue import sanitize_task


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path):
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise ValueError(f"symlink in artifact path: {path}")
    data = path.read_bytes()
    return data, json.loads(data)


def publish_submission(*, worker_root: Path, output_root: Path,
                       challenges_path: Path, run_id: str, run_started_unix: float):
    """Freeze one observed state; identical retries return its original receipt.

    run_started_unix must be the controller's startup-inclusive timestamp, not
    first inference or this observer's start. Invalid complete artifacts fail
    closed; incomplete artifacts without a COMPLETE marker are ignored.
    """
    if (isinstance(run_started_unix, bool) or not math.isfinite(run_started_unix)
            or run_started_unix < 0 or run_started_unix > time.time()):
        raise ValueError("invalid startup-inclusive run timestamp")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id is required")
    challenge_bytes, challenges = _read(challenges_path)
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("nonempty challenge mapping is required")
    for task in challenges.values():
        sanitize_task(task)  # Reject query labels rather than silently dropping them.
    challenge_sha = _sha(challenge_bytes)
    output_root.mkdir(parents=True, exist_ok=True)
    if output_root.is_symlink() or any(p.is_symlink() for p in output_root.parents):
        raise ValueError("output root must not contain symlinks")
    with (output_root / ".publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _publish_locked(worker_root, output_root, challenges, challenge_sha,
                               run_id, float(run_started_unix))


def _publish_locked(worker_root, output_root, challenges, challenge_sha, run_id, run_started):  # noqa: PLR0912
    grouped = {task_id: [] for task_id in challenges}
    evidence = []
    for marker_path in sorted(worker_root.glob("candidates/*/*.COMPLETE.json")):
        marker_bytes, marker = _read(marker_path)
        if (marker.get("schema_version") != "opencode-early-answer-complete-v1"
                or marker.get("status") != "complete"):
            raise ValueError("invalid worker completion marker")
        candidate_id = marker_path.name.removesuffix(".COMPLETE.json")
        candidate_path = marker_path.with_name(candidate_id + ".candidate.json")
        receipt_path = marker_path.with_name(candidate_id + ".receipt.json")
        candidate_bytes, candidate = _read(candidate_path)
        receipt_bytes, receipt = _read(receipt_path)
        if (_sha(candidate_bytes) != marker.get("candidate_sha256")
                or _sha(receipt_bytes) != marker.get("receipt_sha256")
                or any(obj.get("candidate_id") != candidate_id
                       for obj in (candidate, receipt, marker))):
            raise ValueError("worker candidate hash/identity mismatch")
        task_id = candidate.get("task_id")
        if (task_id not in challenges or marker_path.parent.name != task_id
                or receipt.get("task_id") != task_id
                or receipt.get("run_id") != run_id
                or receipt.get("challenge_manifest_sha256") != challenge_sha
                or receipt.get("source_sha256") != candidate.get("source_sha256")
                or receipt.get("training_metrics") != candidate.get("training_metrics")
                or receipt.get("model_feedback_sent") is not False
                or receipt.get("query_labels_or_solutions_loaded") is not False
                or receipt.get("status") not in {"published", "published_partial"}):
            raise ValueError("worker candidate provenance mismatch")
        projection = [{"test_index": i, "input": pair["input"]}
                      for i, pair in enumerate(challenges[task_id]["test"])]
        if receipt.get("challenge_projection_sha256") != challenge_projection_sha256(task_id, projection):
            raise ValueError("worker query inputs differ from panel")
        grouped[task_id].append(parse_candidate(candidate))
        evidence.append({"candidate_id": candidate_id, "task_id": task_id,
                         "marker_sha256": _sha(marker_bytes),
                         "candidate_sha256": _sha(candidate_bytes),
                         "receipt_sha256": _sha(receipt_bytes)})

    observed = time.time()  # All listed COMPLETE artifacts have now been read.
    submission, selection = {}, {}
    available_queries = 0
    for task_id, task in challenges.items():
        indices = list(range(len(task["test"])))
        result = select_top2_distinct(grouped[task_id], indices) if grouped[task_id] else None
        selected = result.selected if result else ()
        submission[task_id] = []
        for index in indices:
            guesses = {"attempt_1": [], "attempt_2": []}
            for slot, candidate in enumerate(selected, start=1):
                grid = candidate.prediction_map().get(index)
                if grid is not None:
                    guesses[f"attempt_{slot}"] = [list(row) for row in grid]
            available_queries += int(any(guesses.values()))
            submission[task_id].append(guesses)
        selection[task_id] = result.label_safe_manifest() if result else {
            "task_id": task_id, "selection_pool": "no_available_predictions",
            "selected_candidate_ids": [], "expected_test_indices": indices,
        }

    state = {"schema_version": "opencode-early-submission-v1", "run_id": run_id,
             "selector_sha256": _sha(Path(__file__).with_name("opencode_early_candidate_selection.py").read_bytes()),
             "run_started_unix": run_started, "challenge_sha256": challenge_sha,
             "worker_evidence": evidence, "selection": selection,
             "submission_sha256": _sha(_bytes(submission)),
             "selection_uses_query_labels": False,
             "expected_tasks": len(challenges),
             "expected_queries": sum(len(t["test"]) for t in challenges.values()),
             "available_queries": available_queries}
    snapshot_id = _sha(_bytes(state))
    directory = output_root / "snapshots" / snapshot_id
    complete_path = directory / "COMPLETE.json"
    if complete_path.exists():
        _, complete = _read(complete_path)
        for name in ("submission", "manifest", "receipt"):
            payload, _ = _read(directory / f"{name}.json")
            if _sha(payload) != complete.get(f"{name}_sha256"):
                raise ValueError("existing checkpoint hash mismatch")
        return json.loads((directory / "receipt.json").read_bytes())

    publish_immutable(directory / "submission.json", _bytes(submission))
    publish_immutable(directory / "manifest.json", _bytes(state))
    durable = time.time()  # Submission and its selection evidence are durable.
    receipt_path = directory / "receipt.json"
    if receipt_path.exists():
        receipt_bytes, receipt = _read(receipt_path)
        if receipt.get("snapshot_id") != snapshot_id:
            raise ValueError("interrupted checkpoint identity mismatch")
    else:
        receipt = {"schema_version": "opencode-early-submission-receipt-v1",
                   "snapshot_id": snapshot_id, "run_id": run_id,
                   "observed_complete_candidates_unix": observed,
                   "submission_durable_unix": durable,
                   "startup_inclusive_seconds": durable - run_started,
                   "timestamp_basis": "host_observed_durable_submission",
                   "submission_path": str((directory / "submission.json").resolve()),
                   "manifest_path": str((directory / "manifest.json").resolve()),
                   "available_queries": available_queries,
                   "expected_queries": state["expected_queries"],
                   "task_terminality": "unknown",
                   # This receipt is published from the label-free worker
                   # view.  Keep the explicit false sentinel so downstream
                   # loaders can distinguish a safe empty/partial snapshot
                   # from an older receipt that omitted the assertion.
                   "query_labels_or_solutions_loaded": False,
                   "scoring_performed": False}
        receipt_bytes = _bytes(receipt)
        publish_immutable(receipt_path, receipt_bytes)
    publish_immutable(complete_path, _bytes({
        "schema_version": "opencode-early-submission-complete-v1", "status": "complete",
        "snapshot_id": snapshot_id, "submission_sha256": state["submission_sha256"],
        "manifest_sha256": _sha(_bytes(state)), "receipt_sha256": _sha(receipt_bytes)}))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-started-unix", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(publish_submission(worker_root=args.worker_root,
        output_root=args.output_root, challenges_path=args.challenges,
        run_id=args.run_id, run_started_unix=args.run_started_unix), sort_keys=True))


if __name__ == "__main__":
    main()
