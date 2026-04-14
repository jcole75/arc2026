#!/usr/bin/env python3
"""Push the private Giotto Kaggle kernel bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys

from export_kaggle_notebook import load_dataset_id
from upload_to_kaggle import PROJECT_ROOT

DEFAULT_SOURCE = "notebooks/arc-2026-kaggle.ipynb"
DEFAULT_KERNEL_ID = "jcole75/arc-prize-2026-giotto"
DEFAULT_TITLE = "ARC Prize 2026 - Giotto"
DEFAULT_ACCELERATOR = "NvidiaTeslaP100"
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaP100"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"
DEFAULT_WHEELHOUSE_DATASET = "jcole75/arc2026-p100-wheelhouse"
DEFAULT_MODEL_DATASET = "jcole75/giotto-longt5-arc-model"
DEFAULT_ARC_DATASET = "jcole75/arc-1-5-json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push the Giotto Kaggle kernel.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Notebook to package.")
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID, help="Kernel id.")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Kernel title.")
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR, help="Kaggle accelerator override.")
    parser.add_argument("--offline", action="store_true", help="Disable internet access in kernel metadata.")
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
        DEFAULT_MODEL_DATASET,
        "--dataset-source",
        DEFAULT_ARC_DATASET,
        "--machine-shape",
        DEFAULT_MACHINE_SHAPE,
        "--no-default-datasets",
        "--no-default-models",
    ]
    if args.accelerator:
        cmd.extend(["--accelerator", args.accelerator])
    if args.offline:
        cmd.append("--offline")
    if args.public:
        cmd.append("--public")
    if args.timeout is not None:
        cmd.extend(["--timeout", str(args.timeout)])

    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
