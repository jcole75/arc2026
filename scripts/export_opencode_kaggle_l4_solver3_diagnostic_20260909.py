#!/usr/bin/env python3
"""Generate and export the private four-L4 solver diagnostic bundle.

This wrapper pins the three offline datasets and the ARC competition attachment.
Kaggle requires that attachment for L4x4 eligibility. Competition files remain
outside the solver's minimal PRoot filesystem; scoring is performed host-side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from create_opencode_kaggle_l4_solver3_diagnostic_20260909 import OUT, main as build_notebook
from export_kaggle_notebook import export_kernel_bundle


ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    "jcole75/qwen38-27b-nvfp4-hf-snapshot",
    "jcole75/qwen38-vllm0271-cu130-packs-20260822bm",
    "jcole75/arc2026-qwen38-opencode-runtime",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="dist/kaggle-kernels")
    parser.add_argument("--kernel-id", default="jcole75/opencode-rlm-l4x4-budgeted-diagnostic")
    parser.add_argument("--title", default="OpenCode RLM L4x4 Budgeted Diagnostic")
    args = parser.parse_args()

    build_notebook()
    bundle = export_kernel_bundle(
        source=OUT,
        output_dir=(ROOT / args.output_dir).resolve(),
        kernel_id=args.kernel_id,
        title=args.title,
        competition_sources=["arc-prize-2026-arc-agi-2"],
        dataset_sources=DATASETS,
        kernel_sources=[],
        model_sources=[],
        machine_shape="NvidiaL4",
        notebook_accelerator="NvidiaL4",
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=False,
        is_private=True,
        docker_image="gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
        docker_image_pinning_type="original",
    )
    print(f"Exported private diagnostic bundle: {bundle}")
    print(f"Datasets: {', '.join(DATASETS)}")
    print("Competition source: arc-prize-2026-arc-agi-2 (required for L4x4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
