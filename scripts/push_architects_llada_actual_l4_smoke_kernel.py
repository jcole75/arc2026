#!/usr/bin/env python3
"""Push the exact private, offline LLaDA actual-L4 smoke; never submit it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts/create_architects_llada_actual_l4_smoke_notebook.py"
SOURCE = ROOT / "notebooks/architects-llada-nvarc-v2-step16-positive2-actual-l4.ipynb"
PLAN = (
    ROOT
    / "docs/experiments/architects_llada_nvarc_v2_step16_ttt_positive2_actual_l4_plan_20260831.json"
)
DATASET = "jcole75/architects-llada-recursive-nvarc-v2-step16"
KERNEL_ID = "jcole75/architects-llada-step16-positive2-actual-l4"
PUSH_RECEIPT = ROOT / "eval_out/architects_llada_actual_l4_smoke_push_receipt_20260831.json"
KAGGLE_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--min-remaining-gpu-hours", type=float, default=4.0)
    parser.add_argument("--authorized-smoke", action="store_true")
    args = parser.parse_args()
    if not args.authorized_smoke:
        raise SystemExit("actual-L4 smoke push requires --authorized-smoke")
    if PUSH_RECEIPT.exists():
        raise SystemExit(f"refusing duplicate push; receipt already exists: {PUSH_RECEIPT}")
    subprocess.run([sys.executable, str(GENERATOR)], cwd=ROOT, check=True)
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    metadata = notebook.get("metadata") or {}
    contract = metadata.get("architects_llada_actual_l4_smoke") or {}
    if contract.get("plan_sha256") != sha256(PLAN):
        raise SystemExit("notebook/plan identity mismatch")
    if contract.get("submission_authorized") is not False:
        raise SystemExit("smoke notebook must forbid submission")
    kaggle = metadata.get("kaggle") or {}
    if kaggle.get("accelerator") != "nvidiaL4" or kaggle.get("isInternetEnabled") is not False:
        raise SystemExit("smoke notebook runtime metadata mismatch")
    command = [
        sys.executable,
        str(ROOT / "scripts/push_kaggle_kernel.py"),
        "--source",
        str(SOURCE),
        "--kernel-id",
        KERNEL_ID,
        "--title",
        "Architects LLaDA Step16 Positive2 Actual L4",
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        "--dataset-source",
        DATASET,
        "--machine-shape",
        "NvidiaL4",
        "--accelerator",
        "NvidiaL4",
        "--docker-image",
        KAGGLE_DOCKER_IMAGE,
        "--docker-image-pinning-type",
        "original",
        "--no-default-datasets",
        "--no-default-models",
        "--offline",
        "--min-remaining-gpu-hours",
        str(args.min_remaining_gpu_hours),
        "--timeout",
        str(args.timeout),
    ]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode == 0:
        status = subprocess.run(
            [sys.executable, "-m", "kaggle", "kernels", "status", KERNEL_ID],
            cwd=ROOT,
            check=False,
            text=True,
            capture_output=True,
        )
        receipt = {
            "protocol": "architects-llada-actual-l4-smoke-push-receipt-v1",
            "pushed_at_unix": time.time(),
            "kernel_id": KERNEL_ID,
            "notebook_sha256": sha256(SOURCE),
            "plan_sha256": sha256(PLAN),
            "dataset_ref": DATASET,
            "submission_authorized": False,
            "status_returncode": status.returncode,
            "status_stdout": status.stdout,
            "status_stderr": status.stderr,
        }
        PUSH_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        temporary = PUSH_RECEIPT.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        temporary.replace(PUSH_RECEIPT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
