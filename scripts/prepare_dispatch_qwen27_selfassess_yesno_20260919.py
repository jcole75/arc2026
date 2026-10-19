#!/usr/bin/env python3
"""Freeze and queue the label-safe Qwen-27B YES/NO routing screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
RUN_ID = "qwen27_selfassess_yesno_public30_d4x4_20260919_v1"
SOURCE = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_allocation_multi_test_first_seed20260918_20260915_v1_prepared/bundle/challenges.json")
PREPARED = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
REMOTE_RUN = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
UNIT = "arc-qwen27-selfassess-yesno-public30-d4x4-20260919-v1"
RECEIPT = ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_dispatch_20260919.json"
FILES = {
    "challenges.json": SOURCE,
    "run_arc2_self_assess_votes_v1.py": ROOT / "scripts/run_arc2_self_assess_votes_v1.py",
    "serve_gh200_qwen27_self_assess_votes_20260919.sh": ROOT / "scripts/serve_gh200_qwen27_self_assess_votes_20260919.sh",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(*argv: str) -> str:
    return subprocess.check_output([*SSH, shlex.join(argv)], text=True, timeout=60).strip()


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    if PREPARED.parent.exists() or RECEIPT.exists():
        raise FileExistsError("prepared bundle or dispatch receipt already exists")
    PREPARED.mkdir(parents=True)
    for name, source in FILES.items():
        shutil.copy2(source, PREPARED / name)
    challenges = json.loads((PREPARED / "challenges.json").read_text())
    if len(challenges) != 30:
        raise RuntimeError("expected frozen public30 panel")
    for task in challenges.values():
        if any(set(pair) != {"input", "output"} for pair in task["train"]):
            raise RuntimeError("malformed training pair")
        if any(set(pair) != {"input"} for pair in task["test"]):
            raise RuntimeError("query output leaked into challenge bundle")
    hashes = {name: digest(PREPARED / name) for name in FILES}
    plan = {
        "schema": "qwen27-selfassess-yesno-plan-v1",
        "status": "prepared_not_started",
        "run_id": RUN_ID,
        "unit": UNIT + ".service",
        "predecessor": "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1",
        "task_count": len(challenges),
        "task_ids": list(challenges),
        "views": ["identity", "r90", "r180", "r270", "flip", "flip_r90", "flip_r180", "flip_r270"],
        "samples_per_view": 4,
        "votes_per_task": 32,
        "strict_output": ["YES", "NO"],
        "historical_outcomes_deployed": False,
        "query_outputs_deployed": False,
        "files": hashes,
        "prepared_unix": time.time(),
    }
    atomic_json(PREPARED / "PLAN.json", plan)
    manifest_names = [*FILES, "PLAN.json"]
    (PREPARED / "SHA256SUMS").write_text("".join(
        f"{digest(PREPARED / name)}  {name}\n" for name in manifest_names
    ))
    if remote("systemctl", "--user", "show", UNIT + ".service", "-p", "LoadState", "--value") != "not-found":
        raise RuntimeError("remote unit already exists")
    if subprocess.run([*SSH, shlex.join(["test", "-e", REMOTE_RUN])], timeout=15).returncode == 0:
        raise FileExistsError(REMOTE_RUN)
    remote("mkdir", "-p", REMOTE_RUN + "/bundle")
    subprocess.run([
        "rsync", "-a", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
        str(PREPARED) + "/", f"{HOST}:{REMOTE_RUN}/bundle/",
    ], check=True, timeout=300)
    remote("sh", "-c", f"cd {shlex.quote(REMOTE_RUN + '/bundle')} && sha256sum -c --quiet SHA256SUMS")
    dispatch = remote(
        "systemd-run", "--user", "--unit=" + UNIT,
        "--property=KillMode=control-group",
        "/usr/bin/bash", REMOTE_RUN + "/bundle/serve_gh200_qwen27_self_assess_votes_20260919.sh",
    )
    payload = {
        **plan,
        "schema": "qwen27-selfassess-yesno-dispatch-v1",
        "status": "queued_after_quickconclusion_treatment",
        "remote_run": REMOTE_RUN,
        "bundle_manifest_sha256": digest(PREPARED / "SHA256SUMS"),
        "dispatch": dispatch,
        "dispatched_unix": time.time(),
    }
    atomic_json(RECEIPT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
