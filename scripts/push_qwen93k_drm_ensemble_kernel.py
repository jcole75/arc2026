#!/usr/bin/env python3
"""Package and push the private Qwen 93k + DRM W1280 ensemble notebook."""

from __future__ import annotations

import argparse
import subprocess
import sys

from upload_to_kaggle import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="notebooks/arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb",
    )
    parser.add_argument(
        "--kernel-id",
        default="jcole75/arc-2026-qwen93k-drm-w1280-safe-ensemble",
    )
    parser.add_argument(
        "--title",
        default="ARC 2026 Qwen93k + DRM W1280 Safe Ensemble",
    )
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--timeout", type=int, default=43200)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "push_kaggle_kernel.py"),
        "--source",
        args.source,
        "--kernel-id",
        args.kernel_id,
        "--title",
        args.title,
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        "--dataset-source",
        "jcole75/arc2026-drm-w1280-code-20260817",
        "--dataset-source",
        "jcole75/arc2026-drm-w1280-step1600k",
        "--dataset-source",
        "jcole75/arc2026-drm-wheelhouse",
        "--dataset-source",
        "jcole75/arc2026-drm-wheelhouse-cp311",
        "--kernel-source",
        "sorokin/pip-install-unsloth-flash-patch",
        "--model-source",
        "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1",
        "--machine-shape",
        "NvidiaL4",
        "--accelerator",
        "NvidiaL4",
        "--docker-image",
        "gcr.io/kaggle-private-byod/python@sha256:"
        "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868",
        "--docker-image-pinning-type",
        "original",
        "--no-default-datasets",
        "--offline",
        "--timeout",
        str(args.timeout),
    ]
    if args.public:
        cmd.append("--public")
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
