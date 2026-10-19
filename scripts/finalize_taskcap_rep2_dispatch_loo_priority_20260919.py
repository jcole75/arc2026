#!/usr/bin/env python3
"""Seal task-cap replication 2 and dispatch the selected LOO successor."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
LOCAL = ROOT / "eval_out" / RUN_ID
BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
AUDIT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_legitimacy_v1_20260919.json"
RESULT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_result_v1_20260919.json"
DECISION = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_terminal_decision_v1_20260919.json"
DISPATCHER = ROOT / "scripts/dispatch_opencode_loo_priority_full120_20260919.py"
CONTROL_RATE = 2.997078444982512
CONTROL_POINTS = 1.3333333333333333
SOURCE_RESULT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_result_v4_20260919.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(path: Path) -> str:
    value = json.loads(path.read_text())
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def terminal_ready() -> bool:
    return all(path.is_file() for path in (
        LOCAL / "TERMINAL", LOCAL / "BUDGET_RESULT.json", LOCAL / "HOST_SCORE.json",
        LOCAL / "text/pilot/records.json", LOCAL / "text/pilot/submission.json",
    ))


def seal() -> dict:
    budget = read(LOCAL / "BUDGET_RESULT.json")
    score = read(LOCAL / "HOST_SCORE.json")
    records_path = LOCAL / "text/pilot/records.json"
    submission_path = LOCAL / "text/pilot/submission.json"
    records = read(records_path)
    if budget.get("run_id") != RUN_ID or budget.get("status") not in {"budget_censored", "complete"}:
        raise RuntimeError("unexpected terminal budget result")
    pre = budget.get("pre_stop_snapshot", {}).get("files", {})
    post = budget.get("post_stop_snapshot", {}).get("files", {})
    for name, path in (("records.json", records_path), ("submission.json", submission_path)):
        if (not pre.get(name, {}).get("stable_read") or not post.get(name, {}).get("stable_read")
                or pre[name].get("sha256") != post[name].get("sha256")
                or post[name].get("sha256") != sha(path)):
            raise RuntimeError(f"{name} terminal snapshots are not stable and identical")
    canonical = canonical_sha(submission_path)
    if records.get("metadata", {}).get("last_checkpoint_submission_sha256") != canonical:
        raise RuntimeError("records do not bind the terminal submission")
    if score.get("run_id") != RUN_ID or score.get("submission_sha256") != canonical:
        raise RuntimeError("host score does not bind the terminal submission")
    subprocess.run([
        "python3", str(ROOT / "scripts/audit_opencode_solver_legitimacy_20260919.py"),
        "--records", str(records_path), "--challenges", str(BUNDLE / "challenges.json"),
        "--host-score", str(LOCAL / "HOST_SCORE.json"), "--output", str(AUDIT),
        "--run-id", RUN_ID,
    ], check=True)
    audit = read(AUDIT)
    rows = score.get("task_rows") or []
    charged = float(budget["actual_elapsed_seconds"])
    outputs = int(score["top2_hits"])
    points = sum(float(row.get("top2_hits", 0)) / int(row["query_count"]) for row in rows)
    rate = outputs * 3600.0 / charged
    result = {
        "schema": "opencode-quickconclusion-full120-taskcap-replication-result-v1",
        "status": "complete",
        "run_id": RUN_ID,
        "budget_status": budget["status"],
        "startup_through_cleanup_seconds": charged,
        "returned_task_groups": int(score["complete_tasks"]),
        "task_count": int(score["task_count"]),
        "query_count": int(score["query_count"]),
        "top1_exact_outputs": int(score["top1_hits"]),
        "top2_exact_outputs": outputs,
        "top2_exact_outputs_per_hour": rate,
        "official_top2_points": points,
        "score_sealed": True,
        "legitimacy_audit_passed": audit.get("replication_legitimacy_gate_passed") is True,
        "query_labels_deployed": False,
        "evidence_sha256": {
            "BUDGET_RESULT.json": sha(LOCAL / "BUDGET_RESULT.json"),
            "HOST_SCORE.json": sha(LOCAL / "HOST_SCORE.json"),
            "records.json": sha(records_path),
            "submission.json": sha(submission_path),
            "submission.canonical.json": canonical,
            "legitimacy_audit": sha(AUDIT),
        },
        "terminal_unix": time.time(),
    }
    write(RESULT, result)
    return result


def decide(result: dict, *, successor: str = "loo") -> dict:
    cap_passed = (
        result["score_sealed"] is True
        and result["legitimacy_audit_passed"] is True
        and result["query_labels_deployed"] is False
        and float(result["top2_exact_outputs_per_hour"]) > CONTROL_RATE
        and float(result["official_top2_points"]) >= CONTROL_POINTS
    )
    source = read(SOURCE_RESULT)
    pooled_seconds = float(source["startup_through_cleanup_seconds"]) + float(result["startup_through_cleanup_seconds"])
    pooled_outputs = int(source["top2_exact_outputs"]) + int(result["top2_exact_outputs"])
    decision = {
        "schema": "opencode-taskcap-rep2-terminal-decision-v1",
        "status": "terminal_decision_sealed",
        "source_run_id": RUN_ID,
        "result_sha256": sha(RESULT),
        "legitimacy_audit_passed": result["legitimacy_audit_passed"],
        "query_labels_deployed": False,
        "cap_replication_gate_passed": cap_passed,
        "selected_variant": "capped" if cap_passed else "uncapped",
        "control_reference": {
            "top2_exact_outputs_per_hour": CONTROL_RATE,
            "official_top2_points": CONTROL_POINTS,
        },
        "replication": {
            "top2_exact_outputs": result["top2_exact_outputs"],
            "top2_exact_outputs_per_hour": result["top2_exact_outputs_per_hour"],
            "official_top2_points": result["official_top2_points"],
        },
        "two_cap_run_pooled": {
            "top2_exact_outputs": pooled_outputs,
            "startup_through_cleanup_seconds": pooled_seconds,
            "top2_exact_outputs_per_hour": pooled_outputs * 3600.0 / pooled_seconds,
        },
        "next_action": (
            "dispatch fresh charged LOO-priority successor"
            if successor == "loo"
            else "preserve prepared LOO-priority successor; hand GPU to harness-adaptation RL"
        ),
        "sealed_unix": time.time(),
    }
    write(DECISION, decision)
    return decision


def dispatch(decision: dict) -> None:
    variant = str(decision["selected_variant"])
    for _ in range(30):
        process = subprocess.run(
            ["python3", str(DISPATCHER), "--variant", variant],
            cwd=ROOT, text=True, capture_output=True,
        )
        if process.returncode == 0:
            print(process.stdout, end="")
            return
        text = process.stderr + process.stdout
        if "source replication remote TERMINAL marker is missing" not in text:
            raise RuntimeError(f"LOO successor dispatch failed: {text.strip()}")
        time.sleep(10)
    raise RuntimeError("replication terminal did not become remotely visible for successor dispatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--successor", choices=("loo", "rl"), default="loo")
    args = parser.parse_args()
    while not terminal_ready():
        if not args.wait:
            print(json.dumps({"status": "waiting_for_terminal"}))
            return 3
        time.sleep(15)
    first = (sha(LOCAL / "BUDGET_RESULT.json"), sha(LOCAL / "HOST_SCORE.json"))
    time.sleep(16)
    second = (sha(LOCAL / "BUDGET_RESULT.json"), sha(LOCAL / "HOST_SCORE.json"))
    if first != second:
        raise RuntimeError("terminal evidence changed during the seal interval")
    result = seal()
    decision = decide(result, successor=args.successor)
    if args.successor == "loo":
        dispatch(decision)
    print(json.dumps({"result": result, "decision": decision}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
