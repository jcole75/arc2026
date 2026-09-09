#!/usr/bin/env python3
"""Two concurrent native teacher tasks against a scripted CPU endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal

from run_opencode_rlm_pseudocode_teacher_panel import run_teacher_panel
from smoke_rlm_pseudocode_crossmodel_native import TASK, TEXT, evaluator, start_endpoint, stop_endpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--opencode-bin", required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    calls = [
        (
            "bash",
            {
                "command": "python3 arc_training_repl.py <<'PY'\nprint(len(train))\nPY",
                "description": "Inspect supplied training data",
            },
        ),
        (
            "bash",
            {
                "command": "python3 arc_training_repl.py <<'PY'\n"
                "print(llm_query('Describe row transformation', train[0]))\nPY",
                "description": "Consult the training-only helper",
            },
        ),
        ("write", {"filePath": "/workspace/pseudocode.txt", "content": TEXT}),
    ]
    model = "synthetic-panel-teacher"
    server, thread, endpoint = start_endpoint(root / "http", model, calls, True)
    server.per_session_script = True
    try:
        config = argparse.Namespace(
            output=root / "panel",
            base_url=endpoint,
            model_id=model,
            model_family="synthetic",
            seed=20260909,
            concurrency=2,
            board_encoding="digits",
            variant="xhigh",
            opencode_bin=args.opencode_bin,
            bwrap_bin=args.bwrap_bin,
            sandbox_network_mode="isolated",
            opencode_sandbox=True,
        )
        panel = {"abcdef12": TASK, "abcdef13": TASK}
        (root / "challenges.json").write_text(json.dumps(panel))
        result = run_teacher_panel(root / "challenges.json", config, protocol=evaluator)
        if result["status"] != "complete":
            raise RuntimeError(result.get("error"))
        records = json.loads((root / "panel/records.json").read_text())["tasks"]
        times = [(r["started_unix"], r["finished_unix"]) for r in records.values()]
        overlap = min(end for _, end in times) - max(start for start, _ in times)
        clean = all(
            r["result"]["protocol_audit"]["protocol_clean"] is True and r["result"]["protected_fixture_mutations"] == []
            for r in records.values()
        )
        workspace_training_only = all(
            json.loads((root / "panel" / task_id / "workspace/arc_data.json").read_text()) == {"train": TASK["train"]}
            for task_id in panel
        )
        helper_answers = []
        for task_id in panel:
            events = (root / "panel" / task_id / "workspace/rlm_calls.jsonl").read_text().splitlines()
            helper_answers.extend(json.loads(line) for line in events if json.loads(line).get("event") == "finished")
        helpers_delivered = len(helper_answers) == 2 and all(
            event.get("complete_answer_delivered") is True and event.get("content") == TEXT
            for event in helper_answers
        )
        passed = (
            len(records) == 2
            and len(server.requests) == 10
            and overlap > 0
            and clean
            and workspace_training_only
            and helpers_delivered
            and len(list((root / "http").glob("request-*.json"))) == 10
            and result["effective_concurrency"] == 2
        )
        receipt = {
            "schema": "rlm-teacher-panel-native-smoke-v1",
            "passed": passed,
            "scripted_cpu_endpoint": True,
            "gpu_requests": 0,
            "official_score_claimed": False,
            "task_count": len(records),
            "requests": len(server.requests),
            "native_task_overlap_seconds": overlap,
            "protocol_clean": clean,
            "workspace_training_only": workspace_training_only,
            "both_helper_answers_delivered": helpers_delivered,
            "handoff": result["handoff"],
            "watchdog_seconds": 120,
        }
        snapshot = root / "source_snapshot"
        snapshot.mkdir()
        hashes = {}
        for name in [
            "run_opencode_rlm_pseudocode_teacher.py",
            "run_opencode_rlm_pseudocode_teacher_panel.py",
            "opencode_rlm_pseudocode_handoff.py",
            "smoke_rlm_pseudocode_coder_native.py",
            "smoke_rlm_pseudocode_teacher_panel_native.py",
        ]:
            source = Path(__file__).parent / name
            shutil.copy2(source, snapshot / name)
            hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        receipt["source_hashes"] = hashes
        (root / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        if not passed:
            raise SystemExit("Native panel smoke failed")
    finally:
        stop_endpoint(server, thread)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("Synthetic CPU panel watchdog expired")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    try:
        main()
    finally:
        signal.alarm(0)
        evaluator.harness.terminate_active_opencode_process_groups(signal.SIGTERM)
