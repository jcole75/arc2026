#!/usr/bin/env python3
"""Append extra hard50 seed-18 arms after the first replication queue."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from run_arc15_hard50_seed_replicate import BASE, log, run_arm, write_ledger


def main() -> int:
    ledger_path = BASE / "replicate_ledger.json"
    results = {}
    if ledger_path.is_file():
        payload = json.loads(ledger_path.read_text())
        results = payload.get("runs", {})
    for label, group, extra, steps in (
        ("h25_2500", 25, 0, 2500),
        ("h50_joint_2500", 50, 0, 2500),
        ("h50_joint_2000", 50, 0, 2000),
    ):
        results[label] = run_arm(label, group, extra, steps)
        write_ledger(results)
    log("extra hard50 arms complete")
    print(json.dumps({"runs": {k: results[k] for k in ("h25_2500", "h50_joint_2500", "h50_joint_2000")}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
