#!/usr/bin/env python3
"""Generate the proven width-1280 DRM Kaggle submission notebook."""

from __future__ import annotations

import json
from pathlib import Path

from create_drm_submission_notebook import SINGLE_CELL_CODE


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "arc-2026-drm-w1280-best-kaggle.ipynb"
SCRIPT_PATH = PROJECT_ROOT / "notebooks" / "arc-2026-drm-w1280-best-kaggle.py"


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one occurrence of {old!r}, found {count}")
    return source.replace(old, new, 1)


def build_code() -> str:
    """Specialize the shared hardened DRM notebook for the proven W1280 run."""
    code = SINGLE_CELL_CODE
    replacements = (
        (
            'CODE_DATASET_SLUG = os.getenv("DRM_CODE_DATASET_SLUG", "arc2026-solution-code")',
            'CODE_DATASET_SLUG = os.getenv("DRM_CODE_DATASET_SLUG", "arc2026-drm-w1280-code-20260814")',
        ),
        (
            'MODEL_DATASET_SLUG = os.getenv("DRM_MODEL_DATASET_SLUG", "arc2026-drm-model")',
            'MODEL_DATASET_SLUG = os.getenv("DRM_MODEL_DATASET_SLUG", "arc2026-drm-w1280-step1600k")',
        ),
        (
            "# Validated width-2048 step-1.525M recipe.  The width-1280 Combined-EMA arm\n"
            "# won at 1,000 short-adaptation steps but deteriorated by 4,000 steps; its\n"
            "# unvalidated width-2048/3,500-step transfer likewise collapsed locally.  Use\n"
            "# the measured width-2048 elastic+edit Adam-atan2 control instead.",
            "# Proven width-1280 step-1.6M recipe.  Local holdout30 used one 30-task\n"
            "# cohort, batch 32, 3,500 Adam-Atan2 updates, 500-step warmup, EMA 0.999,\n"
            "# online D4/color/translation augmentation, and AIRV-128.  On the hidden\n"
            "# 120-task rerun, one auto cohort per L4 preserves about 30 tasks/process.",
        ),
        (
            '"DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"',
            '"DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"',
        ),
        ('"DRM_TTT_BATCH_SIZE": "12"', '"DRM_TTT_BATCH_SIZE": "32"'),
        (
            '"DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "64"',
            '"DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "128"',
        ),
        ('"DRM_EVAL_BATCH_SIZE": "32"', '"DRM_EVAL_BATCH_SIZE": "128"'),
        ('"DRM_SEED": "42"', '"DRM_SEED": "0"'),
    )
    for old, new in replacements:
        code = _replace_once(code, old, new)
    code = _replace_once(
        code,
        '"DRM_TTT_SAMPLING_MODE": "materialized_epochs",',
        '"DRM_TTT_SAMPLING_MODE": "materialized_epochs",\n'
        '    "DRM_TTT_BUDGET_MODE": "per-cohort",',
    )
    return code


def generate_notebook() -> None:
    code = build_code()
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "drm-w1280-best-submission",
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12.13"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    script_header = (
        "# ---\n# jupyter:\n#   jupytext:\n#     text_representation:\n"
        "#       extension: .py\n#       format_name: percent\n"
        "#       format_version: '1.3'\n#   kernelspec:\n"
        "#     display_name: Python 3\n#     language: python\n"
        "#     name: python3\n# ---\n\n"
    )
    SCRIPT_PATH.write_text(script_header + code, encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    print(f"Wrote {SCRIPT_PATH}")


if __name__ == "__main__":
    generate_notebook()
