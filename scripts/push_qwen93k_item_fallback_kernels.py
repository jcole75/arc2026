#!/usr/bin/env python3
"""Push the item-exact NVARC fallback kernels built from the Qwen93k baseline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class KernelVariant:
    source: str
    kernel_id: str
    title: str
    datasets: tuple[str, ...]
    models: tuple[str, ...] = ()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOLUTION_CODE = "jcole75/arc2026-solution-code"
NVARC_WHEELHOUSE = "jcole75/arc2026-nvarc-wheelhouse"
NVARC_WHEELHOUSE_OVERLAY = "jcole75/arc2026-nvarc-wheelhouse-overlay"
DRM_DATASETS = (
    "jcole75/arc2026-drm-w1280-code-20260817",
    "jcole75/arc2026-drm-w1280-step1600k",
    "jcole75/arc2026-drm-wheelhouse",
    "jcole75/arc2026-drm-wheelhouse-cp311",
)
NVARC_MODEL = "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"
UNSLOTH_UTILITY = "sorokin/pip-install-unsloth-flash-patch"
PINNED_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
)


VARIANTS = {
    "codet5": KernelVariant(
        source="notebooks/arc2026-nvarc4b-codet5large-drm-missing-only-kaggle.ipynb",
        kernel_id="jcole75/arc-2026-nvarc4b-codet5-large-drm-item-fallback",
        title="ARC 2026 NVARC4B CodeT5-Large DRM Item Fallback",
        datasets=(
            SOLUTION_CODE,
            NVARC_WHEELHOUSE,
            NVARC_WHEELHOUSE_OVERLAY,
            "jcole75/codet5-large",
            "jcole75/codet5-large-v3",
            "jcole75/arc-1-5-json",
            *DRM_DATASETS,
        ),
    ),
    "giotto": KernelVariant(
        source="notebooks/arc2026-nvarc4b-giotto-missing-only-kaggle.ipynb",
        kernel_id="jcole75/arc-2026-nvarc4b-giotto-item-fallback",
        title="ARC 2026 NVARC4B Giotto Item Fallback",
        datasets=(
            SOLUTION_CODE,
            NVARC_WHEELHOUSE,
            NVARC_WHEELHOUSE_OVERLAY,
            "jcole75/giotto-longt5-arc-model",
            "jcole75/arc-1-5-json",
        ),
    ),
    "architects": KernelVariant(
        source="notebooks/arc2026-nvarc4b-architects2025-drm-missing-only-kaggle.ipynb",
        kernel_id="jcole75/arc-2026-nvarc4b-architects-2025-drm-item-fallback",
        title="ARC 2026 NVARC4B ARChitects 2025 DRM Item Fallback",
        datasets=(
            SOLUTION_CODE,
            NVARC_WHEELHOUSE,
            NVARC_WHEELHOUSE_OVERLAY,
            "dfranzen/arc-2025-updated",
            "dfranzen/env-offline-fa274-fixed",
            "jcole75/arc-1-5-json",
            *DRM_DATASETS,
        ),
        models=(
            "dfranzen/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit/Transformers/default/1",
            "dfranzen/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-size230k-4b/Transformers/default/1",
        ),
    ),
    "drm": KernelVariant(
        source="notebooks/arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb",
        kernel_id="jcole75/arc-2026-qwen93k-drm-w1280-safe-ensemble",
        title="ARC 2026 Qwen93k + DRM W1280 Safe Ensemble",
        datasets=DRM_DATASETS,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=("all", *VARIANTS),
        default="all",
        help="Kernel variant to push (default: all).",
    )
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--timeout", type=int, default=43200)
    return parser.parse_args()


def command_for(variant: KernelVariant, *, public: bool, timeout: int) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "push_kaggle_kernel.py"),
        "--source",
        variant.source,
        "--kernel-id",
        variant.kernel_id,
        "--title",
        variant.title,
        "--competition-source",
        "arc-prize-2026-arc-agi-2",
        "--kernel-source",
        UNSLOTH_UTILITY,
        "--model-source",
        NVARC_MODEL,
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
    for dataset in variant.datasets:
        command.extend(["--dataset-source", dataset])
    for model in variant.models:
        command.extend(["--model-source", model])
    if public:
        command.append("--public")
    return command


def main() -> int:
    args = parse_args()
    names = tuple(VARIANTS) if args.variant == "all" else (args.variant,)
    for name in names:
        print(f"\nPushing item-exact fallback kernel: {name}", flush=True)
        result = subprocess.run(
            command_for(VARIANTS[name], public=args.public, timeout=args.timeout),
            cwd=PROJECT_ROOT,
            check=False,
        )
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
