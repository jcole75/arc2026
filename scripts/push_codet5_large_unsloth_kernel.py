#!/usr/bin/env python3
"""Push the private CodeT5-large Unsloth Kaggle kernel bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys

from export_kaggle_notebook import load_dataset_id
from upload_to_kaggle import PROJECT_ROOT

DEFAULT_SOURCE = "notebooks/arc-2026-codet5-large-v70-full-code-30k-350-p100-unsloth.ipynb"
DEFAULT_KERNEL_ID = "jcole75/arc-2026-codet5-large-v70-30k-350-p100-unsloth"
DEFAULT_TITLE = "ARC 2026 CodeT5-Large v70 30k 350 P100 Unsloth"
DEFAULT_ACCELERATOR = "NvidiaTeslaP100"
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaP100"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"
DEFAULT_WHEELHOUSE_DATASET = "jcole75/arc2026-p100-wheelhouse"
DEFAULT_NVARC_WHEELHOUSE_DATASET = "jcole75/arc2026-nvarc-wheelhouse"
DEFAULT_MODEL_DATASETS = (
    "jcole75/codet5-large",
    "jcole75/codet5-large-v3",
    "jcole75/arc-1-5-json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push the CodeT5-large Unsloth Kaggle kernel.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Notebook to package.")
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID, help="Kernel id.")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Kernel title.")
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR, help="Kaggle accelerator override.")
    parser.add_argument("--online", action="store_true", help="Keep internet access enabled in kernel metadata.")
    parser.add_argument("--public", action="store_true", help="Push the kernel as public.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional Kaggle kernel push timeout.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    push_script = PROJECT_ROOT / "scripts" / "push_kaggle_kernel.py"
    cmd = [
        sys.executable,
        str(push_script),
        "--source",
        args.source,
        "--kernel-id",
        args.kernel_id,
        "--title",
        args.title,
        "--competition-source",
        DEFAULT_COMPETITION_SOURCE,
        "--dataset-source",
        load_dataset_id(),
        "--dataset-source",
        DEFAULT_WHEELHOUSE_DATASET,
        "--dataset-source",
        DEFAULT_NVARC_WHEELHOUSE_DATASET,
        "--machine-shape",
        DEFAULT_MACHINE_SHAPE,
        "--no-default-datasets",
        "--no-default-models",
    ]
    for dataset_id in DEFAULT_MODEL_DATASETS:
        cmd.extend(["--dataset-source", dataset_id])
    if args.accelerator:
        cmd.extend(["--accelerator", args.accelerator])
    if not args.online:
        cmd.append("--offline")
    if args.public:
        cmd.append("--public")
    if args.timeout is not None:
        cmd.extend(["--timeout", str(args.timeout)])

    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
