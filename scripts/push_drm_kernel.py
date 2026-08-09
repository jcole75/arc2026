#!/usr/bin/env python3
"""Push the dedicated DRM L4x4 Kaggle kernel with its required datasets."""

from __future__ import annotations

import argparse
import sys

import push_kaggle_kernel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel-id", default="jcole75/arc-2026-drm-2048-adamatan2"
    )
    parser.add_argument("--title", default="ARC 2026 DRM 2048 AdamATan2")
    parser.add_argument("--code-dataset", default="jcole75/arc2026-solution-code", help="Code dataset.")
    parser.add_argument("--model-dataset", default="jcole75/arc2026-drm-model")
    parser.add_argument("--wheelhouse-dataset", default="jcole75/arc2026-drm-wheelhouse")
    parser.add_argument(
        "--no-wheelhouse",
        action="store_true",
        help="Do not attach the optional DRM dependency wheelhouse.",
    )
    parser.add_argument("--cpu", action="store_true", help="Disable GPU in kernel metadata.")
    parser.add_argument("--accelerator", default="NvidiaL4", help="Accelerator type (default: NvidiaL4).")
    parser.add_argument(
        "--timeout",
        type=int,
        default=43200,
        help="Maximum Kaggle kernel execution time in seconds (default: 12 hours).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset_args = []
    if args.code_dataset.strip():
        dataset_args.extend(["--dataset-source", args.code_dataset.strip()])
    if args.model_dataset.strip():
        dataset_args.extend(["--dataset-source", args.model_dataset.strip()])
    if not args.no_wheelhouse and args.wheelhouse_dataset.strip():
        dataset_args.extend(["--dataset-source", args.wheelhouse_dataset.strip()])
    extra_flags = []
    if args.cpu:
        extra_flags.append("--cpu")
    else:
        extra_flags.extend(["--machine-shape", args.accelerator, "--accelerator", args.accelerator])
    sys.argv = [
        "push_kaggle_kernel.py",
        "--source",
        "notebooks/arc-2026-drm-kaggle.ipynb",
        "--kernel-id",
        args.kernel_id,
        "--title",
        args.title,
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        *dataset_args,
        *extra_flags,
        "--no-default-datasets",
        "--no-default-models",
        "--offline",
        "--timeout",
        str(args.timeout),
    ]
    return push_kaggle_kernel.main()


if __name__ == "__main__":
    raise SystemExit(main())
