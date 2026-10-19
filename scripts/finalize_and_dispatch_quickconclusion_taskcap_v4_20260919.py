#!/usr/bin/env python3
"""Seal the task-cap result and conditionally dispatch its exact replication."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4"
LOCAL = ROOT / "eval_out" / RUN_ID
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
AUDIT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_legitimacy_terminal_v4_20260919.json"
RESULT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_result_v4_20260919.json"
GATE = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_terminal_gate_v4_20260919.json"
DISPATCHER = ROOT / "scripts/dispatch_quickconclusion_full120_taskcap1200_rep2_20260919.py"
CONTROL_OUTPUTS_PER_HOUR = 2.997078444982512
CONTROL_OFFICIAL_TOP2_POINTS = 1.3333333333333333


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha(path: Path) -> str:
    """Return the digest used by runner checkpoint metadata and host scoring."""
    value = json.loads(path.read_text())
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def ready() -> bool:
    required = (
        LOCAL / "TERMINAL",
        LOCAL / "BUDGET_RESULT.json",
        LOCAL / "HOST_SCORE.json",
        LOCAL / "text/pilot/records.json",
        LOCAL / "text/pilot/submission.json",
    )
    return all(path.is_file() for path in required)


def seal_result() -> dict[str, object]:
    budget = read(LOCAL / "BUDGET_RESULT.json")
    score = read(LOCAL / "HOST_SCORE.json")
    records = read(LOCAL / "text/pilot/records.json")
    submission_path = LOCAL / "text/pilot/submission.json"
    records_path = LOCAL / "text/pilot/records.json"
    if budget.get("run_id") != RUN_ID or budget.get("status") not in {"budget_censored", "complete"}:
        raise RuntimeError("budget result is not the expected terminal run")
    pre = budget.get("pre_stop_snapshot", {}).get("files", {})
    post = budget.get("post_stop_snapshot", {}).get("files", {})
    for name, path in (("records.json", records_path), ("submission.json", submission_path)):
        pre_file, post_file = pre.get(name, {}), post.get(name, {})
        if not pre_file.get("stable_read") or not post_file.get("stable_read"):
            raise RuntimeError(f"{name}: unstable terminal snapshot")
        if pre_file.get("sha256") != post_file.get("sha256") or post_file.get("sha256") != sha(path):
            raise RuntimeError(f"{name}: pre/post/local terminal hashes differ")
    submission_file_sha = sha(submission_path)
    submission_canonical_sha = canonical_json_sha(submission_path)
    if records.get("metadata", {}).get("last_checkpoint_submission_sha256") != submission_canonical_sha:
        raise RuntimeError("records checkpoint does not bind the terminal submission")
    if score.get("run_id") != RUN_ID or score.get("submission_sha256") != submission_canonical_sha:
        raise RuntimeError("host score does not bind the terminal submission")
    plan = read(BUNDLE / "PLAN.json")
    if plan.get("query_labels_deployed") is not False:
        raise RuntimeError("plan does not explicitly exclude query labels")

    subprocess.run([
        "python3", str(ROOT / "scripts/audit_opencode_solver_legitimacy_20260919.py"),
        "--records", str(records_path),
        "--challenges", str(BUNDLE / "challenges.json"),
        "--host-score", str(LOCAL / "HOST_SCORE.json"),
        "--output", str(AUDIT),
        "--run-id", RUN_ID,
    ], check=True)
    audit = read(AUDIT)
    legitimacy_passed = audit.get("replication_legitimacy_gate_passed") is True
    rows = score.get("task_rows", [])
    official_top1 = sum(float(row.get("top1_hits", 0)) / int(row["query_count"]) for row in rows)
    official_top2 = sum(float(row.get("top2_hits", 0)) / int(row["query_count"]) for row in rows)
    charged = float(budget["actual_elapsed_seconds"])
    top1 = int(score["top1_hits"])
    top2 = int(score["top2_hits"])
    rate = top2 * 3600.0 / charged
    token_path = LOCAL / "TOKEN_SUMMARY_PER_TASK.json"
    result = {
        "schema": "opencode-quickconclusion-full120-taskcap-result-v1",
        "status": "complete" if legitimacy_passed else "complete_legitimacy_gate_failed",
        "run_id": RUN_ID,
        "budget_status": budget["status"],
        "startup_through_cleanup_seconds": charged,
        "returned_task_groups": int(score["complete_tasks"]),
        "task_count": int(score["task_count"]),
        "query_count": int(score["query_count"]),
        "top1_exact_outputs": top1,
        "top2_exact_outputs": top2,
        "top2_exact_outputs_per_hour": rate,
        "official_top1_points": official_top1,
        "official_top2_points": official_top2,
        "score_sealed": True,
        "legitimacy_audit_passed": legitimacy_passed,
        "query_labels_deployed": False,
        "evidence_sha256": {
            "BUDGET_RESULT.json": sha(LOCAL / "BUDGET_RESULT.json"),
            "HOST_SCORE.json": sha(LOCAL / "HOST_SCORE.json"),
            "records.json": sha(records_path),
            "submission.json": submission_file_sha,
            "submission.canonical.json": submission_canonical_sha,
            "legitimacy_audit": sha(AUDIT),
            "TOKEN_SUMMARY_PER_TASK.json": sha(token_path) if token_path.is_file() else None,
        },
        "token_summary_available": token_path.is_file(),
        "terminal_unix": time.time(),
    }
    write_json(RESULT, result)
    return result


def maybe_dispatch(result: dict[str, object]) -> bool:
    passed = (
        result["score_sealed"] is True
        and result["legitimacy_audit_passed"] is True
        and result["query_labels_deployed"] is False
        and float(result["top2_exact_outputs_per_hour"]) > CONTROL_OUTPUTS_PER_HOUR
        and float(result["official_top2_points"]) >= CONTROL_OFFICIAL_TOP2_POINTS
    )
    if not passed:
        return False
    gate = dict(result)
    gate.update({
        "schema": "opencode-quickconclusion-full120-taskcap-terminal-gate-v1",
        "status": "terminal_gate_passed",
        "source_run_id": RUN_ID,
        "result_sha256": sha(RESULT),
    })
    write_json(GATE, gate)
    for _ in range(20):
        process = subprocess.run(
            ["python3", str(DISPATCHER)], cwd=ROOT, text=True, capture_output=True
        )
        if process.returncode == 0:
            print(process.stdout, end="")
            return True
        if "source run is still active" not in process.stderr:
            raise RuntimeError(
                f"replication dispatch failed: {process.stderr.strip() or process.stdout.strip()}"
            )
        time.sleep(10)
    raise RuntimeError("source service remained active after its sealed terminal result")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while not ready():
        if not args.wait:
            print(json.dumps({"status": "waiting_for_terminal"}))
            return 3
        time.sleep(15)
    # Require unchanged terminal hashes across one observer interval before sealing.
    first = (sha(LOCAL / "BUDGET_RESULT.json"), sha(LOCAL / "HOST_SCORE.json"))
    time.sleep(16)
    second = (sha(LOCAL / "BUDGET_RESULT.json"), sha(LOCAL / "HOST_SCORE.json"))
    if first != second:
        if not args.wait:
            raise RuntimeError("terminal evidence changed during seal interval")
        return main()
    result = seal_result()
    dispatched = maybe_dispatch(result)
    print(json.dumps({"result": result, "replication_dispatched": dispatched}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
