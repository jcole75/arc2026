#!/usr/bin/env python3
"""CPU-only smoke for the complete atomic-commit ARC evaluator path."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smoke_opencode_atomic_commit_tool import FakeOpenAIHandler  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--opencode-bin", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.workspace.mkdir(parents=True, exist_ok=False)
    challenges = args.workspace / "challenges.json"
    solutions = args.workspace / "solutions.json"
    output = args.workspace / "results.json"
    scratch = args.workspace / "scratch"
    challenges.write_text(
        json.dumps(
            {
                "smoke": {
                    "train": [{"input": [[1]], "output": [[2]]}],
                    "test": [{"input": [[2]]}],
                }
            }
        )
        + "\n"
    )
    solutions.write_text(json.dumps({"smoke": [[[3]]]}) + "\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    server.requests = []  # type: ignore[attr-defined]
    server.hits = []  # type: ignore[attr-defined]
    server.solver_source = (  # type: ignore[attr-defined]
        "def transform(grid):\n    return [[cell + 1 for cell in row] for row in grid]\n"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    command = [
        sys.executable,
        str(ROOT / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
        "--items",
        "smoke:0",
        "--challenges",
        str(challenges),
        "--solutions",
        str(solutions),
        "--base-url",
        base_url,
        "--model-id",
        "atomic-smoke",
        "--context-size",
        "16384",
        "--output-limit",
        "4096",
        "--stage-timeout",
        "30",
        "--code-only",
        "--prompt-only-test-inputs",
        "--atomic-commit-tool",
        "--detailed-training-feedback",
        "--scratch-root",
        str(scratch),
        "--output",
        str(output),
        "--opencode-bin",
        str(args.opencode_bin),
        "--opencode-sandbox",
        "--sandbox-network-mode",
        "isolated",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
    report = {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "model_requests": len(server.requests),  # type: ignore[attr-defined]
    }
    (args.workspace / "SMOKE_DEBUG.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if completed.returncode != 0:
        raise SystemExit(json.dumps(report, sort_keys=True))
    document = json.loads(output.read_text())
    records = document.get("records") or []
    if len(records) != 1:
        raise SystemExit(f"expected one result record, got {len(records)}")
    record = records[0]
    if record.get("correct") is not True:
        raise SystemExit(f"increment smoke did not score exactly: {record}")
    stages = record.get("stages") or []
    journals = [
        row for stage in stages for row in ((stage.get("model_result") or {}).get("atomic_commit_journal") or [])
    ]
    if not any(row.get("status") == "FULL_PASS" for row in journals):
        raise SystemExit("atomic evaluator did not retain a full-pass commit receipt")
    result = {
        "status": "PASS",
        "model_requests": len(server.requests),  # type: ignore[attr-defined]
        "correct": record["correct"],
        "top1_correct": record.get("top1_correct"),
        "atomic_commits": len(journals),
        "full_pass_commits": sum(row.get("status") == "FULL_PASS" for row in journals),
    }
    (args.workspace / "SMOKE_RESULT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
