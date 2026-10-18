#!/usr/bin/env python3
"""Build C28 notebooks and offline kernel bundles. Never calls Kaggle or a GPU."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import build_notebook as builder
from export_kaggle_notebook import export_kernel_bundle
import notebook_fp8_lora as fp8


def build_all(root: Path = builder.ROOT) -> list[dict]:
    options = builder.Options(llm="fp8-lora", streams=16, tier=32, adapter_dataset=fp8.C1F_DATASET,
                              adapter_rank=16, nvarc_seconds_per_key=1800, nvarc_inference_permute=2,
                              nvarc_rescore_permute=2, nvarc_dfs_timeout=1080.0)
    reports = []
    baseline = json.loads((builder.ROOT / "notebooks/arc2026-n16-auto-nvarclong-nvslot2-v030-20261017.ipynb").read_text())
    for canary, slug in ((True, fp8.CANARY_SLUG), (False, fp8.CANDIDATE_SLUG)):
        notebook, report = builder.build_notebook(replace(options, no_nvarc=canary, speed_canary=canary))
        source = root / "notebooks" / (slug + ".ipynb")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(builder.notebook_bytes(notebook))
        settings = builder.literal(notebook, "SETTINGS")
        datasets = [settings[key] for key in ("runtime_dataset", "model_dataset", "wheel_dataset", "adapter_dataset")]
        with tempfile.TemporaryDirectory(prefix="c28-export-") as temporary:
            bundle = export_kernel_bundle(
                source=source, output_dir=Path(temporary), kernel_id="jcole75/" + slug, title=slug,
                competition_sources=["arc-prize-2026-arc-agi-2"], dataset_sources=datasets,
                kernel_sources=[] if canary else ["sorokin/pip-install-unsloth-flash-patch"],
                model_sources=[] if canary else ["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
                machine_shape="NvidiaL4", notebook_accelerator="nvidiaL4", enable_gpu=True,
                enable_tpu=False, enable_internet=False, is_private=True, docker_image=fp8.DOCKER_IMAGE)
            destination = root / "kernels" / slug / "push"
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copytree(bundle, destination, dirs_exist_ok=True)
        comparison = builder.check_notebook(notebook, baseline)
        report.update(output=str(source), bundle=str(destination), staged_only=True,
                      comparison="39.31 n16/auto/long NVARC baseline",
                      settings_diff_vs_3931=comparison["settings_diff"],
                      bundle_sha256=builder.sha256((destination / source.name).read_bytes()))
        reports.append(report)
    return reports


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=2))
