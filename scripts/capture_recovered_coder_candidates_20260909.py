#!/usr/bin/env python3
"""Read-only remote capture, isolated host execution, immutable sidecar answers.

This does not modify the frozen coder run, its submission, or its score.
All eligible tasks are scanned uniformly; no query labels are loaded here.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time

import capture_opencode_rlm_early_sources as capture
from opencode_early_answer_worker import WorkerConfig, publish_immutable, run_queued_request
from opencode_early_snapshot_queue import create_task_sink, iter_complete_requests, sanitize_task
from opencode_early_submission import publish_submission

RUN_ID = "opencode_rlm_pseudocode_recovery_coders_random15_20260909"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
BUNDLE = ARCHIVE / "bundle"
REMOTE = "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID
OUTPUT = Path("/media/jcole75/8T/arc2026-runs/opencode_recovery_live_candidate_capture_20260909")
ORIGINAL_SHA = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def scan(stage: str, task_ids: list[str], known: dict, counts: dict) -> dict:
    request = {
        "scratch_root": f"{REMOTE}/{stage}/scratch",
        "records_path": f"{REMOTE}/{stage}/output/records.json",
        "task_ids": task_ids,
        "known_hashes": known,
        "expected_query_counts": counts,
        "max_source_bytes": capture.MAX_SOURCE_BYTES,
    }
    encoded = base64.b64encode(json.dumps(request).encode()).decode()
    source = capture._REMOTE_SCAN_SOURCE.replace("__PAYLOAD__", encoded)
    cmd = ["ssh", "-i", "/home/jcole75/.ssh/tpu_key", "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=10", "ubuntu@192.222.56.189",
           "sudo", "-n", "python3", "-"]
    result = subprocess.run(cmd, input=source, text=True, capture_output=True, timeout=50)
    if result.returncode:
        raise RuntimeError(f"remote source scan failed: {result.stderr[-500:]} {result.stdout[-500:]}")
    payload = json.loads(result.stdout)
    if not payload.get("ok"):
        raise RuntimeError(f"remote source scan failed: {payload.get('error')}")
    return payload


def run_once(stage: str, execution_id: str = "driver_start_v2") -> dict:
    if stage not in {"coder27", "coder9"}:
        raise ValueError("unknown coder stage")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", execution_id):
        raise ValueError("invalid execution id")
    plan_bytes = (BUNDLE / "PLAN.json").read_bytes()
    plan_sha = sha(plan_bytes)
    if plan_sha != "ec902e503ea1d4dafb782d9976448b84bdc86f6e059dcb7dfd1fbfe8ab17f1a7":
        raise ValueError("frozen recovery plan changed")
    plan = json.loads(plan_bytes)
    if plan.get("run_id") != RUN_ID:
        raise ValueError("wrong recovery run")
    raw = (BUNDLE / "original_challenges.json").read_bytes()
    if sha(raw) != ORIGINAL_SHA:
        raise ValueError("original 15-task panel changed")
    panel = json.loads(raw)
    for task in panel.values():
        sanitize_task(task)
    eligible_bytes = (BUNDLE / "challenges.json").read_bytes()
    if sha(eligible_bytes) != plan["challenge_sha256"]:
        raise ValueError("eligible challenge hash changed")
    eligible = json.loads(eligible_bytes)
    for key, task in eligible.items():
        if panel.get(key) != task:
            raise ValueError("eligible task differs from original panel")
    status = json.loads((ARCHIVE / stage / "STATUS.json").read_text())
    started = status["clocks"]["container_start_invoked_unix"]
    teacher = json.loads((BUNDLE / "teacher_clock.json").read_text())
    teacher_seconds = teacher["terminal_unix"] - teacher["container_start_invoked_unix"]
    root = OUTPUT / stage
    queue = root / "source_queue"
    execution_root = root / "executions" / execution_id
    worker = execution_root / "worker"
    predictions = execution_root / "predictions"
    config = WorkerConfig()
    implementation = {name: sha(Path(__file__).with_name(name).read_bytes()) for name in (
        Path(__file__).name, "opencode_early_answer_worker.py",
        "opencode_early_snapshot_queue.py", "opencode_early_submission.py",
        "opencode_early_candidate_selection.py", "capture_opencode_rlm_early_sources.py")}
    execution_binding = {"stage": stage, "execution_id": execution_id,
                         "plan_sha256": plan_sha, "challenge_sha256": ORIGINAL_SHA,
                         "implementation_sha256": implementation,
                         "worker_config": asdict(config)}
    binding_bytes = json.dumps(execution_binding, sort_keys=True, default=str).encode()
    binding_path = execution_root / "EXECUTION.json"
    if execution_root.exists() and not binding_path.exists():
        raise ValueError("existing execution has no immutable implementation binding")
    publish_immutable(binding_path, binding_bytes)
    known = {task_id: [] for task_id in eligible}
    for saved in iter_complete_requests(queue):
        request = saved["request"]
        if request["task_id"] in known:
            known[request["task_id"]].append(request["source_sha256"])
    observed = time.time()
    payload = scan(stage, sorted(eligible), known,
                   {key: len(task["test"]) for key, task in eligible.items()})
    if not isinstance(payload.get("candidates"), list):
        raise ValueError("remote candidates must be a list")
    rows = []
    for item in payload["candidates"]:
        if not isinstance(item, dict) or not isinstance(item.get("task_id"), str):
            raise ValueError("malformed remote candidate")
        source_digest = item.get("source_sha256")
        if not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest):
            raise ValueError("malformed source hash")
        if not item.get("source_b64") and source_digest not in known.get(item["task_id"], []):
            raise ValueError("remote omitted bytes for an unknown source")
        task_id = item["task_id"]
        if task_id not in eligible:
            raise ValueError("remote returned a task outside the fixed cohort")
        if item.get("source_b64"):
            source = base64.b64decode(item["source_b64"], validate=True)
            if sha(source) != item["source_sha256"]:
                raise ValueError("remote source digest mismatch")
            sink = create_task_sink(
                queue_root=queue, task_id=task_id, task=panel[task_id],
                challenge_path=BUNDLE / "original_challenges.json", challenge_sha256=ORIGINAL_SHA,
                provenance_path=BUNDLE / "PLAN.json", provenance_sha256=plan_sha,
                provenance={"producer": "read_only_remote_capture", "stage": stage},
                run_id=RUN_ID + "-" + stage + "-sidecar",
            )
            event = {"observed_unix": time.time(), "remote_observed_unix": item["remote_observed_unix"],
                     "source_sha256": sha(source), "source_bytes": len(source),
                     "lifecycle_evidence": "read_only_remote_source_scan",
                     "stage_returned_at_observation": None}
            sink(source, event)
    # Replay every durable source, including files no longer present remotely.
    # Fresh execution roots never reuse the invalid first attempt's fit cache.
    checkpoints = []
    for saved in iter_complete_requests(queue):
        queued = saved["request"]
        if queued["task_id"] not in eligible:
            raise ValueError("queued task outside frozen cohort")
        result = run_queued_request(queue / saved["paths"]["request"], worker, config)
        rows.append({"task_id": queued["task_id"], "source_sha256": queued["source_sha256"],
                         "status": result.get("status"), "candidate_id": result.get("candidate_id"),
                         "failure_kind": result.get("failure_kind"),
                         "error": result.get("error"),
                         "source_observation_timing": "host capture; task process activity is not inferred from missing records"})
        # Freeze useful answers as each source finishes, before the scan ends.
        if result.get("candidate_published") or result.get("status") == "published":
            checkpoints.append(publish_submission(
                worker_root=worker, output_root=predictions,
                challenges_path=BUNDLE / "original_challenges.json",
                run_id=RUN_ID + "-" + stage + "-sidecar", run_started_unix=started,
            ))
    receipt = publish_submission(
        worker_root=worker, output_root=predictions,
        challenges_path=BUNDLE / "original_challenges.json",
        run_id=RUN_ID + "-" + stage + "-sidecar", run_started_unix=started,
    )
    result = {
        "status": "complete", "stage": stage, "execution_id": execution_id,
        "observed_unix": observed,
        "finished_unix": time.time(), "tasks_scanned": len(eligible),
        "full_panel_tasks": len(panel), "worker_results": rows, "prediction_receipt": receipt,
        "published_checkpoints": checkpoints,
        "infrastructure_failures": sum(r["failure_kind"] == "infrastructure_error" for r in rows),
        "execution_valid": all(r["failure_kind"] in {None, "candidate_rejection"} for r in rows),
        "capture_script_sha256": sha(Path(__file__).read_bytes()),
        "teacher_seconds_charged_separately": teacher_seconds,
        "teacher_plus_coder_seconds": teacher_seconds + receipt["startup_inclusive_seconds"],
        "query_labels_read": False, "remote_writes": False,
        "frozen_submission_modified": False,
        "scope": "sidecar observation only; timestamps are not backdated to source mtime",
    }
    atomic_json(execution_root / "scans" / f"{time.time_ns()}.json", result)
    atomic_json(execution_root / "LATEST.json", result)
    atomic_json(root / "LATEST.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["coder27", "coder9"], required=True)
    parser.add_argument("--execution-id", default="driver_start_v2")
    args = parser.parse_args()
    result = run_once(args.stage, args.execution_id)
    print(json.dumps({key: value for key, value in result.items() if key != "worker_results"}, indent=2))
