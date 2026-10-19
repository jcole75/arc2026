#!/usr/bin/env python3
"""Build repair receipts with concrete visible-training candidate outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from run_arc2_direct_code_screen_v1 import verify_candidate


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
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--verifier-python", type=Path, required=True)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--skip-visible-pass", action="store_true")
    args = parser.parse_args()
    challenges = json.loads(args.challenges.read_text())
    verifier_args = [
        "--executor-runtime-manifest", str(args.executor_runtime_manifest),
        "--expected-runtime-manifest-sha256", args.expected_runtime_manifest_sha256,
        "--expected-verifier-sha256", args.expected_verifier_sha256,
        "--expected-sandbox-sha256", args.expected_sandbox_sha256,
        "--timeout", "2", "--memory-mb", "2048",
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
        train = challenges[task_id]["train"]
        # The verifier requires a nonempty test list. Duplicate one visible pair;
        # only train-side fields are projected into the receipt below.
        verification = verify_candidate(
            args.verifier_python, args.verifier, verifier_args, code, train, [train[0]]
        )
        projected.append(
            {
                "task_id": task_id,
                "prior_sample_index": int(row["sample_index"]),
                "candidate_code": code,
                "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "visible_receipt": {
                    "syntax_ok": bool(verification.get("syntax_ok")),
                    "contract_ok": bool(verification.get("contract_ok")),
                    "pair_exact": [bool(v) for v in verification.get("train_pair_exact") or []],
                    "pair_pixel_accuracy": [float(v) for v in verification.get("train_pair_pixel_accuracy") or []],
                    "pair_execution_ok": [bool(v) for v in verification.get("train_pair_execution_ok") or []],
                    "pair_predictions": verification.get("train_pair_predictions") or [],
                    "pair_errors": verification.get("train_pair_errors") or [],
                },
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in projected)
    )
    print(json.dumps({"status": "complete", "repair_tasks": len(projected), "output": str(args.output)}))


if __name__ == "__main__":
    main()
