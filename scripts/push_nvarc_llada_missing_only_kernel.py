#!/usr/bin/env python3
"""Build and push the private NVARC plus LLaDA missing-only Kaggle kernel."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts/create_nvarc_llada_missing_only_notebook.py"
NOTEBOOK = ROOT / "notebooks/arc2026-nvarc93k-llada-missing-only-kaggle.ipynb"
KERNEL_ID = "jcole75/nvarc93k-plus-llada-step8-candidate2-l4x4"
TITLE = "NVARC 93k plus LLaDA Step8 Candidate2 L4x4"
COMPETITION = "arc-prize-2026-arc-agi-2"
NVARC_MODEL = "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
NVARC_UTILITY_KERNEL = "sorokin/pip-install-unsloth-flash-patch"
LLADA_DATASET = "jcole75/architects-llada-recursive-nvarc-v2-seed20260901-step8"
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
        "--dataset-source",
        LLADA_DATASET,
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


def generator_command(args: argparse.Namespace) -> list[str]:
    """Build the notebook with the exact policy selected for deployment."""
    return [
        sys.executable,
        str(GENERATOR),
        "--checkpoint",
        str(args.checkpoint),
        "--llada-reserve-seconds",
        str(args.llada_reserve_seconds),
        "--inference-batch-size",
        str(args.inference_batch_size),
        "--merge-policy",
        args.merge_policy,
        "--output",
        str(NOTEBOOK),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=int, required=True, choices=(0, 16, 24, 32, 48, 64))
    parser.add_argument("--llada-reserve-seconds", type=int, required=True)
    parser.add_argument("--inference-batch-size", type=int, required=True, choices=(1, 2, 4))
    parser.add_argument(
        "--merge-policy",
        choices=("hard-missing", "fixed-second", "fixed-second-llada2"),
        default="hard-missing",
        help="Exact primary/fallback merge contract embedded in the generated notebook.",
    )
    parser.add_argument("--kernel-id", default=KERNEL_ID)
    parser.add_argument("--title", default=TITLE)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument(
        "--min-remaining-gpu-hours",
        type=float,
        default=4.5,
        help="Fail closed unless at least one four-L4 wall-hour plus margin remains.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    now = datetime.now(tz=SUBMISSION_WINDOW.tzinfo)
    if not args.dry_run and now < SUBMISSION_WINDOW:
        raise SystemExit(
            f"refusing Kaggle GPU push before {SUBMISSION_WINDOW.isoformat()}; current={now.isoformat()}"
        )
    subprocess.run(generator_command(args), check=True)
    command = push_command(args)
    if args.dry_run:
        print(" ".join(command))
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
