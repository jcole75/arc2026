#!/usr/bin/env python3
"""Seal evidence that the GH200 trainer resumed from an exact gated checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def systemctl_property(service: str, name: str) -> str:
    return subprocess.check_output(
        ["systemctl", "show", service, f"--property={name}", "--value"],
        text=True,
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--trainer-service", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.long_root.resolve()
    step = args.step
    gate = root / f"checkpoint_early_gates_seen_task_heldout_pair_airv32/step_{step:04d}"
    if not (gate / "GATE_PASSED").is_file():
        raise ValueError("gate has not passed")
    if load(gate / "verification.json").get("gate_decision") != "continue":
        raise ValueError("gate verification is not a continue decision")
    if systemctl_property(args.trainer_service, "ActiveState") != "active":
        raise ValueError("trainer is not active after the passed gate")
    if int(systemctl_property(args.trainer_service, "NRestarts")) != 0:
        raise ValueError("trainer service restart count is nonzero")

    train_root = root / "train/factorized"
    checkpoint = train_root / f"checkpoint-step-{step:08d}"
    expected_source = str((checkpoint / "model").resolve())
    latest = load(train_root / "latest_checkpoint.json")
    config = load(train_root / "config.json")
    progress = load(train_root / "progress.json")
    if int(latest.get("step", -1)) != step or Path(latest["path"]).resolve() != checkpoint:
        raise ValueError("latest checkpoint pointer does not match resumed step")
    for label, payload in (("config", config), ("progress", progress)):
        if int(payload.get("start_step", -1)) != step:
            raise ValueError(f"{label} does not record the gated resume step")
        if payload.get("model_source") != expected_source:
            raise ValueError(f"{label} does not record the gated model source")
    if int(progress.get("completed_steps", -1)) < step:
        raise ValueError("progress regressed below the resume step")

    cgroup = systemctl_property(args.trainer_service, "ControlGroup")
    commands = []
    for value in (Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "cgroup.procs").read_text().split():
        command_path = Path("/proc") / value / "cmdline"
        if command_path.is_file():
            command = command_path.read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            if "train_nvarc_qwen2b_taskid_continue.py" in command:
                commands.append(command)
    if len(commands) != 1 or " --resume" not in commands[0]:
        raise ValueError("owned trainer command does not contain exactly one --resume process")
    if str(train_root) not in commands[0]:
        raise ValueError("resumed process does not target the owned factorized run")

    receipt = {
        "schema": "nvarc-qwen2b-checkpoint-resume-verification-v1",
        "status": "verified_exact_resume",
        "checkpoint_step": step,
        "trainer_service": args.trainer_service,
        "service_restarts": 0,
        "completed_steps_observed": int(progress["completed_steps"]),
        "model_source": expected_source,
        "resume_flag_present": True,
        "checkpoint_manifest_sha256": digest(checkpoint / "SHA256_MANIFEST.json"),
        "latest_checkpoint_sha256": digest(train_root / "latest_checkpoint.json"),
        "config_sha256": digest(train_root / "config.json"),
        "progress_sha256": digest(train_root / "progress.json"),
        "gate_verification_sha256": digest(gate / "verification.json"),
        "trainer_command_sha256": hashlib.sha256(commands[0].encode()).hexdigest(),
        "verifier_sha256": digest(Path(__file__).resolve()),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    output.with_name("RESUME_VERIFY_COMPLETE").touch()
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
