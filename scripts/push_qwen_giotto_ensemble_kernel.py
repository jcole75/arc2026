#!/usr/bin/env python3
"""Package and push the private NVARC-Qwen + Giotto L4x4 notebook."""

from __future__ import annotations

import argparse
import subprocess
import sys

from export_kaggle_notebook import load_dataset_id
from upload_to_kaggle import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="notebooks/arc2026-qwen4b-giotto-ensemble-kaggle.ipynb")
    parser.add_argument("--kernel-id", default="jcole75/arc2026-qwen4b-giotto-ensemble")
    parser.add_argument("--title", default="ARC 2026 Qwen4B + Giotto L4x4 Ensemble")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--timeout", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "push_kaggle_kernel.py"),
        "--source", args.source,
        "--kernel-id", args.kernel_id,
        "--title", args.title,
        "--competition-source", "arc-prize-2026-arc-agi-2",
        "--dataset-source", load_dataset_id(),
        "--dataset-source", "jcole75/arc2026-nvarc-wheelhouse",
        "--dataset-source", "jcole75/arc2026-nvarc-wheelhouse-overlay",
        "--dataset-source", "jcole75/giotto-longt5-arc-model",
        "--dataset-source", "jcole75/arc-1-5-json",
        "--model-source", "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
        "--machine-shape", "NvidiaL4",
        "--accelerator", "NvidiaL4",
        "--no-default-datasets",
        "--offline",
    ]
    if args.public:
        cmd.append("--public")
    if args.timeout is not None:
        cmd.extend(["--timeout", str(args.timeout)])
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
