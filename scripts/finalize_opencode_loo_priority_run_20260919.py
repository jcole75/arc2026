#!/usr/bin/env python3
"""Seal, audit, and decide a terminal LOO-priority full120 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAP_DECISION = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_terminal_decision_v1_20260919.json"
CAP_RESULT = ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_rep2_result_v1_20260919.json"
UNCAPPED_RUN = ROOT / "eval_out/opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def reference_metrics(variant: str) -> dict:
    if variant == "capped":
        result = read(CAP_RESULT)
        return {
            "run_id": result["run_id"],
            "top2_exact_outputs_per_hour": float(result["top2_exact_outputs_per_hour"]),
            "official_top2_points": float(result["official_top2_points"]),
        }
    budget = read(UNCAPPED_RUN / "BUDGET_RESULT.json")
    score = read(UNCAPPED_RUN / "HOST_SCORE.json")
    points = sum(
        float(row.get("top2_hits") or 0) / int(row["query_count"])
        for row in score.get("task_rows") or [] if int(row.get("query_count") or 0) > 0
    )
    return {
        "run_id": UNCAPPED_RUN.name,
        "top2_exact_outputs_per_hour": int(score["top2_hits"]) * 3600.0 / float(budget["actual_elapsed_seconds"]),
        "official_top2_points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--variant", choices=("capped", "uncapped"), required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    cap_decision = read(CAP_DECISION)
    if cap_decision.get("selected_variant") != args.variant:
        raise RuntimeError("selector variant differs from sealed cap decision")
    run = ROOT / "eval_out" / args.run_id
    required = (
        run / "TERMINAL", run / "BUDGET_RESULT.json", run / "HOST_SCORE.json",
        run / "text/pilot/records.json", run / "text/pilot/submission.json",
        run / "text/loo_priority_screen/SCREEN_RECEIPT.json",
        run / "text/loo_priority_screen/task_order_manifest.json",
    )
    while not all(path.is_file() for path in required):
        if not args.wait:
            print(json.dumps({"status": "waiting_for_terminal"}))
            return 3
        time.sleep(15)
    first = (sha(run / "BUDGET_RESULT.json"), sha(run / "HOST_SCORE.json"))
    time.sleep(16)
    if first != (sha(run / "BUDGET_RESULT.json"), sha(run / "HOST_SCORE.json")):
        raise RuntimeError("terminal selector evidence changed during seal interval")

    bundle = Path("/media/jcole75/8T/arc2026-runs") / f"{args.run_id}_prepared/bundle"
    audit = ROOT / f"docs/experiments/{args.run_id}_legitimacy.json"
    subprocess.run([
        "python3", str(ROOT / "scripts/audit_opencode_solver_legitimacy_20260919.py"),
        "--records", str(run / "text/pilot/records.json"),
        "--challenges", str(bundle / "challenges.json"),
        "--host-score", str(run / "HOST_SCORE.json"),
        "--output", str(audit), "--run-id", args.run_id,
    ], check=True)
    result_path = ROOT / f"docs/experiments/{args.run_id}_result.json"
    subprocess.run([
        "python3", str(ROOT / "scripts/analyze_opencode_loo_priority_run.py"),
        "--run-root", str(run), "--run-id", args.run_id, "--output", str(result_path),
    ], check=True)
    result = read(result_path)
    legitimacy = read(audit).get("replication_legitimacy_gate_passed") is True
    reference = reference_metrics(args.variant)
    promoted = (
        legitimacy
        and float(result["top2_exact_outputs_per_hour"]) > reference["top2_exact_outputs_per_hour"]
        and float(result["official_top2_points"]) >= reference["official_top2_points"]
    )
    decision = {
        "schema": "opencode-loo-priority-full120-terminal-decision-v1",
        "status": "terminal_decision_sealed",
        "run_id": args.run_id,
        "variant": args.variant,
        "result_sha256": sha(result_path),
        "legitimacy_audit_sha256": sha(audit),
        "legitimacy_audit_passed": legitimacy,
        "query_labels_deployed": False,
        "reference": reference,
        "treatment": {
            "top2_exact_outputs": result["top2_exact_outputs"],
            "top2_exact_outputs_per_hour": result["top2_exact_outputs_per_hour"],
            "official_top2_points": result["official_top2_points"],
            "screen_wall_seconds": result["screen_wall_seconds"],
        },
        "promotion_gate_passed": promoted,
        "decision": "prepare_and_run_fresh_replication" if promoted else "reject_priority_treatment",
        "sealed_unix": time.time(),
    }
    decision_path = ROOT / f"docs/experiments/{args.run_id}_terminal_decision.json"
    write(decision_path, decision)
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
