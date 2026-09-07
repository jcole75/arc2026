#!/usr/bin/env python3
"""Push the private Qwen93k -> DRM-g3 -> Giotto Kaggle cascade."""

from __future__ import annotations

import argparse
import subprocess
import sys

from upload_to_kaggle import PROJECT_ROOT


SOURCE = "notebooks/arc2026-qwen93k-drm-g3-giotto-cascade-kaggle.ipynb"
KERNEL_ID = "jcole75/arc-2026-qwen93k-drm-g3-giotto-cascade"
TITLE = "ARC 2026 Qwen93k DRM g3 Giotto Cascade"
PINNED_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
)
DATASETS = (
    "jcole75/arc2026-solution-code",
    "jcole75/arc2026-nvarc-wheelhouse",
    "jcole75/arc2026-nvarc-wheelhouse-overlay",
    "jcole75/giotto-longt5-arc-model",
    "jcole75/arc-1-5-json",
    "jcole75/arc2026-p100-wheelhouse",
    "jcole75/arc2026-drm-w1280-code-20260817",
    "jcole75/arc2026-drm-w1280-step1600k",
    "jcole75/arc2026-drm-wheelhouse",
    "jcole75/arc2026-drm-wheelhouse-cp311",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=43_200)
    return parser.parse_args()


def command(timeout: int) -> list[str]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "push_kaggle_kernel.py"),
        "--source",
        SOURCE,
        "--kernel-id",
        KERNEL_ID,
        "--title",
        TITLE,
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        "--kernel-source",
        "sorokin/pip-install-unsloth-flash-patch",
        "--model-source",
        "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1",
        "--machine-shape",
        "NvidiaL4",
        "--accelerator",
        "NvidiaL4",
        "--docker-image",
        PINNED_DOCKER_IMAGE,
        "--docker-image-pinning-type",
        "original",
        "--no-default-datasets",
        "--no-default-models",
        "--offline",
        "--timeout",
        str(timeout),
    ]
    for dataset in DATASETS:
        cmd.extend(["--dataset-source", dataset])
    return cmd


def main() -> int:
    args = parse_args()
    return subprocess.run(command(args.timeout), cwd=PROJECT_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
