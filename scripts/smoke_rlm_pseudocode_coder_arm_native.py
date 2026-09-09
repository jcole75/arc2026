#!/usr/bin/env python3
"""Exercise real coder-arm subprocesses on an existing synthetic teacher panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys

import run_rlm_pseudocode_coder_arm as coder
from smoke_rlm_pseudocode_crossmodel_native import start_endpoint, stop_endpoint


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--teacher-smoke", type=Path, required=True)
    parser.add_argument("--opencode-bin", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    panel = args.teacher_smoke.resolve() / "challenges.json"
    handoff = args.teacher_smoke.resolve() / "panel/handoff.json"
    tasks = json.loads(panel.read_text())
    baseline = root / "empty_baseline.json"
    baseline.write_text(
        json.dumps(
            {
                task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
                for task_id, task in tasks.items()
            }
        )
    )
    reports = []
    for arm in ("coder27", "coder9"):
        model = "synthetic-" + arm
        server, thread, endpoint = start_endpoint(root / (arm + "-http"), model)
        server.per_session_script = True
        try:
            config = coder._parser().parse_args(
                [
                    "--challenges",
                    str(panel),
                    "--pseudocode-handoff",
                    str(handoff),
                    "--panel-sha256",
                    digest(panel),
                    "--handoff-sha256",
                    digest(handoff),
                    "--nvarc-submission",
                    str(baseline),
                    "--output",
                    str(root / arm),
                    "--scratch-root",
                    str(root / (arm + "-scratch")),
                    "--base-url",
                    endpoint,
                    "--model-id",
                    model,
                    "--arm-name",
                    arm,
                    "--python-executable",
                    sys.executable,
                    "--opencode-bin",
                    args.opencode_bin,
                    "--bwrap-bin",
                    "/usr/bin/bwrap",
                ]
            )
            result = coder.run_coder_arm(config)
            if result["status"] != "complete":
                raise RuntimeError(result.get("error"))
            submission = json.loads((root / arm / "submission.json").read_text())
            records = json.loads((root / arm / "records.json").read_text())["records"]
            predictions_match = all(row["attempt_1"] == [[4, 3]] for rows in submission.values() for row in rows)
            clean = all(record.get("audit", {}).get("protocol_clean") is True for record in records)
            passed = predictions_match and clean and len(records) == len(tasks)
            reports.append(
                {
                    "arm": arm,
                    "passed": passed,
                    "requests": len(server.requests),
                    "records": len(records),
                    "protocol_clean": clean,
                    "synthetic_predictions_match": predictions_match,
                    "handoff_sha256": result["provenance"]["inputs"]["handoff_sha256"],
                    "policy": result["policy"],
                    "launcher_sha256": digest(Path(coder.__file__)),
                }
            )
        finally:
            stop_endpoint(server, thread)
    receipt = {
        "schema": "rlm-coder-arm-native-smoke-v1",
        "passed": all(r["passed"] for r in reports),
        "arms": reports,
        "gpu_requests": 0,
        "synthetic_only": True,
        "official_score_claimed": False,
        "watchdog_seconds": 120,
        "candidate_root_policy_uncapped": True,
    }
    (root / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if not receipt["passed"]:
        raise SystemExit("Native coder wrapper smoke failed")


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("Synthetic CPU coder-wrapper watchdog expired")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    try:
        main()
    finally:
        signal.alarm(0)
