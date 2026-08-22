#!/usr/bin/env python3
"""Push the private proven W1280 DRM L4x4 Kaggle kernel."""

from __future__ import annotations

import argparse
import sys

import push_kaggle_kernel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel-id",
        default="jcole75/arc-2026-drm-w1280-best-3500-airv128",
    )
    parser.add_argument(
        "--title",
        default="ARC 2026 DRM W1280 Best 3.5K AIRV128",
    )
    parser.add_argument("--timeout", type=int, default=43200)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.argv = [
        "push_kaggle_kernel.py",
        "--source",
        "notebooks/arc-2026-drm-w1280-best-kaggle.ipynb",
        "--kernel-id",
        args.kernel_id,
        "--title",
        args.title,
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        "--dataset-source",
        "jcole75/arc2026-drm-w1280-code-20260814",
        "--dataset-source",
        "jcole75/arc2026-drm-w1280-step1600k",
        "--dataset-source",
        "jcole75/arc2026-drm-wheelhouse",
        "--machine-shape",
        "NvidiaL4",
        "--accelerator",
        "NvidiaL4",
        "--no-default-datasets",
        "--no-default-models",
        "--offline",
        "--timeout",
        str(args.timeout),
    ]
    return push_kaggle_kernel.main()


if __name__ == "__main__":
    raise SystemExit(main())
