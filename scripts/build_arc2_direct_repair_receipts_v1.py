#!/usr/bin/env python3
"""Project a scored direct-code pass into a label-safe repair input.

Only candidate source and visible-training diagnostics are retained. Held-out
training results and labels are deliberately absent from the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


OPEN_FENCE = re.compile(r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n")
CLOSE_FENCE = re.compile(r"```[ \t]*(?:\r?\n)?")


def exact_outer_fence_strip(content: str) -> str:
    lines = content.splitlines(keepends=True)
    if len(lines) >= 3 and OPEN_FENCE.fullmatch(lines[0]) and CLOSE_FENCE.fullmatch(lines[-1]):
        return "".join(lines[1:-1])
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-visible-pass", action="store_true")
    args = parser.parse_args()

    projected = []
    for line in args.scored_attempts.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        verification = row["normalized"]["verification"]
        if args.skip_visible_pass and bool(verification.get("demo_exact")):
            continue
        code = exact_outer_fence_strip(str(row["completion"]))
        projected.append(
            {
                "task_id": str(row["task_id"]),
                "prior_sample_index": int(row["sample_index"]),
                "candidate_code": code,
                "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "visible_receipt": {
                    "syntax_ok": bool(verification.get("syntax_ok")),
                    "contract_ok": bool(verification.get("contract_ok")),
                    "pair_exact": [
                        bool(value) for value in (verification.get("train_pair_exact") or [])
                    ],
                    "pair_pixel_accuracy": [
                        float(value)
                        for value in (verification.get("train_pair_pixel_accuracy") or [])
                    ],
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
