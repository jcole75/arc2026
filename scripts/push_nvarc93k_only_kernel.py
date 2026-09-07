#!/usr/bin/env python3
"""Push the exact repeatable NVARC93k-only fallback after the submission gate."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
EXPECTED_NOTEBOOK_SHA256 = "b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19"
KERNEL_ID = "jcole75/nvarc93k-repeatable-n4-2-l4x4-20260901"
TITLE = "NVARC93k Repeatable N4-2 L4x4 20260901"
COMPETITION = "arc-prize-2026-arc-agi-2"
NVARC_MODEL = "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
NVARC_UTILITY_KERNEL = "sorokin/pip-install-unsloth-flash-patch"
NVARC_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
)
SUBMISSION_WINDOW = datetime(2026, 9, 1, 19, 0, tzinfo=ZoneInfo("America/Chicago"))


def push_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts/push_kaggle_kernel.py"),
        "--source",
        str(NOTEBOOK),
        "--kernel-id",
        args.kernel_id,
        "--title",
        args.title,
        "--competition-source",
        COMPETITION,
        "--model-source",
        NVARC_MODEL,
        "--kernel-source",
        NVARC_UTILITY_KERNEL,
        "--docker-image",
        NVARC_DOCKER_IMAGE,
        "--docker-image-pinning-type",
        "original",
        "--machine-shape",
        "NvidiaL4",
        "--accelerator",
        "NvidiaL4",
        "--no-default-datasets",
        "--offline",
        "--min-remaining-gpu-hours",
        str(args.min_remaining_gpu_hours),
        "--timeout",
        str(args.timeout),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-id", default=KERNEL_ID)
    parser.add_argument("--title", default=TITLE)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument("--min-remaining-gpu-hours", type=float, default=4.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not NOTEBOOK.is_file():
        raise SystemExit(f"missing exact fallback notebook: {NOTEBOOK}")
    notebook_sha256 = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    if notebook_sha256 != EXPECTED_NOTEBOOK_SHA256:
        raise SystemExit(
            f"refusing notebook hash drift: expected={EXPECTED_NOTEBOOK_SHA256} "
            f"actual={notebook_sha256}"
        )
    now = datetime.now(tz=SUBMISSION_WINDOW.tzinfo)
    if not args.dry_run and now < SUBMISSION_WINDOW:
        raise SystemExit(
            f"refusing Kaggle GPU push before {SUBMISSION_WINDOW.isoformat()}; current={now.isoformat()}"
        )
    command = push_command(args)
    if args.dry_run:
        print(" ".join(command))
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
