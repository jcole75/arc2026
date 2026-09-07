#!/usr/bin/env python3
"""Push the private NVARC/OpenCode L4x4 Kaggle notebook."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "notebooks/arc2026-nvarc-opencode-qwen38-l4x4-kaggle.ipynb"
DEFAULT_GENERATOR = ROOT / "scripts/create_nvarc_opencode_ensemble_notebook.py"
DEFAULT_KERNEL_ID = "jcole75/nvarc-plus-opencode-qwen3-8-l4x4"
DEFAULT_TITLE = "NVARC plus OpenCode Qwen3.8 L4x4"

DATASETS = (
    "jcole75/arc2026-qwen38-opencode-runtime",
    # Exact filename and 17,923,394,624-byte Unsloth UD-Q4_K_XL asset.
    "selahattinkabasakal/qwen3-8-gguf",
)
# Exact model source used by the latest scored 29.86 NVARC+DRM submission.
NVARC_MODEL = "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
NVARC_UTILITY_KERNEL = "sorokin/pip-install-unsloth-flash-patch"
NVARC_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
)
COMPETITION = "arc-prize-2026-arc-agi-2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument("--min-remaining-gpu-hours", type=float, default=50.0)
    parser.add_argument(
        "--no-regenerate",
        action="store_true",
        help="Push the exact source notebook without invoking its generator.",
    )
    parser.add_argument("--public", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.public:
        raise SystemExit("NVARC/OpenCode production kernel must remain private")
    if args.source.resolve() == DEFAULT_SOURCE.resolve() and not getattr(
        args, "no_regenerate", False
    ):
        subprocess.run([sys.executable, str(DEFAULT_GENERATOR)], check=True)
    if not args.source.is_file():
        raise SystemExit(f"notebook does not exist: {args.source}")
    command = [
        sys.executable,
        str(ROOT / "scripts/push_kaggle_kernel.py"),
        "--source", str(args.source),
        "--kernel-id", args.kernel_id,
        "--title", args.title,
        "--competition-source", COMPETITION,
        "--model-source", NVARC_MODEL,
        "--kernel-source", NVARC_UTILITY_KERNEL,
        "--docker-image", NVARC_DOCKER_IMAGE,
        "--docker-image-pinning-type", "original",
        "--machine-shape", "NvidiaL4",
        "--accelerator", "NvidiaL4",
        "--no-default-datasets",
        "--offline",
        "--min-remaining-gpu-hours", str(args.min_remaining_gpu_hours),
        "--timeout", str(args.timeout),
    ]
    for dataset in DATASETS:
        command.extend(["--dataset-source", dataset])
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
