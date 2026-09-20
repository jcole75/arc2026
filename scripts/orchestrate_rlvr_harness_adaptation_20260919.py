#!/usr/bin/env python3
"""Run a realistic one-update smoke, then the bounded 12-update campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--smoke-group", type=Path)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=False)
    source = args.bundle / "harness"
    runner = args.bundle / "rlvr/run_rlvr_harness_adaptation_20260919.py"
    status = args.root / "ORCHESTRATOR_STATUS.json"

    def phase(name, **extra):
        write(status, {"phase": name, "updated_unix": time.time(), **extra})

    smoke = args.root / "smoke"
    smoke_command = [
        "/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/venv-lego/bin/python",
        "-u", str(runner), "--source", str(source), "--output", str(smoke),
        "--updates", "1", "--max-groups", "4", "--seconds", "600",
        "--seed", "20260919", "--predecessor", str(args.predecessor), "--smoke",
    ]
    if args.smoke_group:
        group = args.smoke_group.resolve()
        value = json.loads(group.read_text())
        identity = value.get("identity") or {}
        if not value.get("valid") or int(value.get("valid_siblings") or 0) != 4:
            raise ValueError("reused smoke group must contain four valid siblings")
        if identity.get("policy_sha256") != "5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033":
            raise ValueError("reused smoke group is not bound to the frozen initial policy")
        smoke.mkdir()
        write(smoke / "STARTED.json", {
            "started_unix": time.time(),
            "mode": "reuse_immutable_verified_group_after_backend_gate_correction",
            "source_group": str(group),
            "source_group_sha256": digest(group),
        })
        phase("smoke_update_from_verified_group", source_group=str(group))
        completed = subprocess.run([
            smoke_command[0], "-u",
            str(args.bundle / "rlvr/rlvr_harness_adaptation_update.py"),
            "--group", str(group),
            "--adapter", "/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/checkpoints/step_0/policy_adapter",
            "--output", str(smoke / "update_001"), "--lr", "2e-6",
            "--max-sequence-tokens", "20000",
        ])
    else:
        phase("smoke_queued")
        completed = subprocess.run(smoke_command)
    if completed.returncode != 0 or not (smoke / "update_001/RESULT.json").is_file():
        phase("smoke_failed", returncode=completed.returncode)
        return 1
    smoke_result = json.loads((smoke / "update_001/RESULT.json").read_text())
    if smoke_result.get("status") != "PASS" or smoke_result.get("changed_adapter_tensors", 0) <= 0:
        phase("smoke_failed_verification", result=smoke_result)
        return 1

    campaign = args.root / "campaign"
    phase("campaign_starting", smoke_result=str(smoke / "update_001/RESULT.json"))
    campaign_command = [
        smoke_command[0], "-u", str(runner), "--source", str(source),
        "--output", str(campaign), "--updates", "12", "--max-groups", "40",
        "--seconds", "600", "--seed", "20260920", "--predecessor", str(args.predecessor),
    ]
    completed = subprocess.run(campaign_command)
    phase(
        "campaign_completed" if completed.returncode == 0 else "campaign_failed",
        returncode=completed.returncode,
        terminal=(campaign / "TERMINAL").is_file(),
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
