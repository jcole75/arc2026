#!/usr/bin/env python3
"""Run a one-update continuation smoke, then updates 13 through 48."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--initial-campaign", type=Path, required=True)
    args = parser.parse_args()

    bundle = args.bundle.resolve()
    root = args.root.resolve()
    root.mkdir(exist_ok=False)
    runner = bundle / "rlvr/run_rlvr_harness_continuation_20260920.py"
    source = bundle / "harness"
    initial = args.initial_campaign.resolve()
    adapter = initial / "update_012/policy_adapter"
    optimizer = initial / "update_012/optimizer.pt"
    expected_adapter = "9838d9f64360dbfb0475e8a49b14f02a88518028decefdc5d19845b35504b7bb"
    if sha(adapter / "adapter_model.safetensors") != expected_adapter:
        raise RuntimeError("checkpoint-12 adapter identity mismatch")
    if not optimizer.is_file() or not (args.predecessor / "TERMINAL").is_file():
        raise RuntimeError("continuation prerequisites are incomplete")

    common = [
        sys.executable, str(runner), "--source", str(source),
        "--predecessor", str(args.predecessor.resolve()),
        "--initial-adapter", str(adapter), "--initial-optimizer", str(optimizer),
        "--initial-update", "12", "--exclude-campaign", str(initial),
        "--seconds", "600",
    ]
    plan = {
        "schema": "arc2-rlvr-harness-continuation-r17-orchestrator-v1",
        "initial_adapter_sha256": expected_adapter,
        "initial_optimizer_sha256": sha(optimizer),
        "smoke": {"new_updates": 1, "max_groups": 4, "seed": 20260921},
        "campaign": {"new_updates": 36, "target_total_updates": 48,
                     "max_groups": 72, "seed": 20260922},
        "fresh_campaign_starts_from_update_12": True,
        "smoke_adapter_is_not_reused": True,
        "campaign_excludes_smoke_tasks": True,
        "promotion_claim": False,
    }
    write(root / "PLAN.json", plan)
    write(root / "STATUS.json", {"phase": "smoke_starting", "started_unix": time.time()})
    smoke = root / "smoke"
    subprocess.run(common + ["--output", str(smoke), "--updates", "1",
                             "--max-groups", "4", "--seed", "20260921", "--smoke"],
                   check=True)
    result = read(smoke / "update_013/RESULT.json")
    if (result.get("status") != "PASS" or result.get("optimizer_updates") != 13
            or result.get("changed_adapter_tensors", 0) <= 0):
        raise RuntimeError("continuation smoke did not produce verified update 13")
    write(root / "STATUS.json", {"phase": "campaign_starting", "smoke_result": result})
    campaign = root / "campaign"
    subprocess.run(common + ["--output", str(campaign), "--updates", "36",
                             "--max-groups", "72", "--seed", "20260922",
                             "--predecessor", str(smoke),
                             "--exclude-campaign", str(smoke)], check=True)
    if not (campaign / "TERMINAL").is_file():
        raise RuntimeError("48-update continuation did not terminate successfully")
    write(root / "STATUS.json", {"phase": "completed", "finished_unix": time.time(),
                                 "final_status": read(campaign / "STATUS.json")})
    (root / "TERMINAL").write_text(str(time.time()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
