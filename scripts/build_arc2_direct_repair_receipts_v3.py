#!/usr/bin/env python3
"""Build repair receipts with independent raw output for every visible pair."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


OPEN_FENCE = re.compile(r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n")
CLOSE_FENCE = re.compile(r"```[ \t]*(?:\r?\n)?")


def normalized_code(content: str) -> str:
    lines = content.splitlines(keepends=True)
    if len(lines) >= 3 and OPEN_FENCE.fullmatch(lines[0]) and CLOSE_FENCE.fullmatch(lines[-1]):
        return "".join(lines[1:-1])
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-attempts", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--diagnostic-python", type=Path, required=True)
    parser.add_argument("--verifier-module", type=Path, required=True)
    parser.add_argument("--sandbox-module", type=Path, required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--skip-visible-pass", action="store_true")
    args = parser.parse_args()
    challenges = json.loads(args.challenges.read_text())
    command = [
        str(args.diagnostic_python), str(args.diagnostic),
        "--verifier-module", str(args.verifier_module),
        "--sandbox-module", str(args.sandbox_module),
        "--expected-verifier-sha256", args.expected_verifier_sha256,
        "--expected-sandbox-sha256", args.expected_sandbox_sha256,
        "--timeout", str(args.timeout), "--memory-mb", str(args.memory_mb),
    ]
    projected = []
    for line in args.scored_attempts.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prior = row["normalized"]["verification"]
        if args.skip_visible_pass and bool(prior.get("demo_exact")):
            continue
        task_id = str(row["task_id"])
        code = normalized_code(str(row["completion"]))
        payload = {"code": code, "train": challenges[task_id]["train"]}
        completed = subprocess.run(
            command,
            input=json.dumps(payload, separators=(",", ":")),
            text=True,
            capture_output=True,
            timeout=max(30.0, args.timeout * len(payload["train"]) + 15.0),
            check=False,
        )
        if completed.returncode != 0:
            diagnostic = {
                "schema_version": "arc2-candidate-output-diagnostic-v1",
                "syntax_ok": False,
                "contract_ok": False,
                "pairs": [],
                "error": f"diagnostic_process_rc:{completed.returncode}:{completed.stderr[-1000:]}",
            }
        else:
            diagnostic = json.loads(completed.stdout)
        projected.append(
            {
                "task_id": task_id,
                "prior_sample_index": int(row["sample_index"]),
                "candidate_code": code,
                "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "visible_diagnostic": diagnostic,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in projected)
    )
    print(json.dumps({"status": "complete", "repair_tasks": len(projected), "output": str(args.output)}))


if __name__ == "__main__":
    main()
