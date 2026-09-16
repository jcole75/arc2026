#!/usr/bin/env python3
"""Build a local Kaggle bundle for the visible full-120 L4 evaluation.

This command generates and exports the notebook only.  It does not push or
start a Kaggle kernel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from create_opencode_kaggle_l4_full_eval_c16_20260909 import OUT, main as build_notebook
from export_kaggle_notebook import export_kernel_bundle


ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    "jcole75/qwen38-27b-nvfp4-hf-snapshot",
    "jcole75/qwen38-vllm0271-cu130-packs-20260822bm",
    "jcole75/arc2026-qwen38-opencode-runtime",
]
COMPETITION = "arc-prize-2026-arc-agi-2"
DOCKER = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="dist/kaggle-kernels")
    parser.add_argument("--kernel-id", default="jcole75/opencode-rlm-l4x4-full-eval-c16")
    parser.add_argument("--title", default="OpenCode RLM L4x4 Full Public Evaluation c16")
    args = parser.parse_args()

    build_notebook()
    bundle = export_kernel_bundle(
        source=OUT,
        output_dir=(ROOT / args.output_dir).resolve(),
        kernel_id=args.kernel_id,
        title=args.title,
        competition_sources=[COMPETITION],
        dataset_sources=DATASETS,
        kernel_sources=[],
        model_sources=[],
        machine_shape="NvidiaL4",
        notebook_accelerator="NvidiaL4",
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=False,
        is_private=True,
        docker_image=DOCKER,
        docker_image_pinning_type="original",
    )
    print(f"Exported local full-eval bundle: {bundle}")
    print("Push status: not pushed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
