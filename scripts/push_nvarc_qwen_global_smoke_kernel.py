#!/usr/bin/env python3
"""Push the fast smoke-test Kaggle kernel for the global NVARC Qwen notebook runtime."""

from __future__ import annotations

import argparse
import subprocess
import sys

from upload_to_kaggle import PROJECT_ROOT

DEFAULT_SOURCE = "notebooks/nvarc-qwen-global-smoke-kaggle.ipynb"
DEFAULT_KERNEL_ID = "jcole75/nvarc-qwen-global-smoke-arc-2026"
DEFAULT_TITLE = "NVARC Qwen Global Smoke ARC 2026"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaT4x2"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"
DEFAULT_MODEL_SOURCE = "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"
DEFAULT_CODE_DATASET = "jcole75/arc2026-solution-code"
DEFAULT_NVARC_WHEELHOUSE_DATASET = "jcole75/arc2026-nvarc-wheelhouse"
DEFAULT_NVARC_WHEELHOUSE_OVERLAY_DATASET = "jcole75/arc2026-nvarc-wheelhouse-overlay"
DEFAULT_P100_WHEELHOUSE_DATASET = "jcole75/arc2026-p100-wheelhouse"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push the smoke-test Kaggle kernel for the global NVARC Qwen notebook runtime."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Notebook to package.")
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID, help="Kernel id.")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Kernel title.")
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR, help="Kaggle accelerator override.")
    parser.add_argument("--machine-shape", default=DEFAULT_MACHINE_SHAPE, help="Kaggle machine shape override.")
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
        "--model-source",
        DEFAULT_MODEL_SOURCE,
        "--dataset-source",
        DEFAULT_CODE_DATASET,
        "--dataset-source",
        DEFAULT_NVARC_WHEELHOUSE_DATASET,
        "--dataset-source",
        DEFAULT_NVARC_WHEELHOUSE_OVERLAY_DATASET,
        "--dataset-source",
        DEFAULT_P100_WHEELHOUSE_DATASET,
        "--machine-shape",
        args.machine_shape,
        "--no-default-datasets",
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
