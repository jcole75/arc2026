#!/usr/bin/env python3
"""Generate the T5Gemma2 1B longmix internal TTT/AIRV Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path

from create_t5gemma2_submission_notebook import (
    COPY_CODE_CELL,
    MODEL_RESOLVE_CELL,
    PREFLIGHT_CELL,
    RUN_CELL,
    code_cell,
    markdown_cell,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "t5gemma2-1b-longmix-internal-tttairv-se2-kaggle.ipynb"


USER_CONFIG_CELL = r'''# USER CONFIG - edit this cell before saving/running on Kaggle.
# Blank TEST_MODE means auto: public visible Kaggle runs use the evaluation split,
# while hidden KAGGLE_IS_COMPETITION_RERUN=true runs use the competition test split.
import os

USER_CONFIG = {
    # Base dataset is the existing private 10k upload; model dataset is the
    # adapter-only upload for the latest completed longmix checkpoint.
    "T5GEMMA2_BASE_DATASET": "t5gemma2-1b-numericchars-repretrain10k",
    "T5GEMMA2_MODEL_DATASET": "t5gemma2-1b-longmix-chunk0082-adapter",
    "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH": "",  # auto-resolved to a writable adapter copy below
    "MODEL_PATHS": "",  # auto-resolved to the same writable adapter copy below
    "MODEL_CONFIG_MODULES": "t5gemma2_1b_numericchars_nvarc_ttt_airv_grid",

    # Scope and time. Public visible run: 4 tasks from the ARC-AGI-2 eval split.
    # Hidden private rerun ignores this subset and processes the active test split.
    "TEST_MODE": "",
    "TEST_MODE_NUM_TASKS": "4",
    "TEST_MODE_SAMPLE_SEED": "42",
    "TEST_MODE_TASK_IDS": "16b78196,16de56c4,221dfab4,247ef758",
    "ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS": "true",
    "TOTAL_TIME_HOURS": "12",
    "BUFFER_TIME_MINUTES": "15",

    # Internal TTT/AIRV path, not Giotto. TTT is per parent-task group.
    # Inference is per test item, so a parent task with 3 test outputs gets
    # 3 * *_INFERENCE_ITEMS_PER_TEST_ITEM prompts.
    "GLOBAL_TTT_ENABLED": "true",
    "SE": "2",
    "T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP": "500",
    "T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": "50",
    "T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP": "500",
    "T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": "50",
    "T5GEMMA2_1B_TASK_GROUP_SIZE": "1",
    "T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS": "true",
    "T5GEMMA2_1B_GROUPED_SELF_ENSEMBLE_PER_GROUP": "true",

    # One process per GPU. Parallelism comes from the grouped persistent-LoRA
    # task queue, not FSDP/DDP across GPUs.
    "T5GEMMA2_1B_TRAIN_NUM_PROCESSES": "1",
    "T5GEMMA2_1B_TRAIN_BATCH_SIZE": "1",
    "T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS": "2",
    "T5GEMMA2_1B_EVAL_BATCH_SIZE": "50",
    "T5GEMMA2_1B_USE_DYNAMIC_BATCHING": "false",
    "T5GEMMA2_1B_MAX_TOKENS_PER_BATCH": "120000",
    "T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE": "128",
    "T5GEMMA2_1B_MAX_INPUT_LENGTH": "2048",
    "T5GEMMA2_1B_MAX_TARGET_LENGTH": "1024",
    "T5GEMMA2_1B_MAX_GENERATION_LENGTH": "1024",
    "T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING": "true",
    "T5GEMMA2_1B_LEFT_TRUNCATION": "true",
    "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY": "anchor_then_left_trunc",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS": "true",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK": "none",
    "T5GEMMA2_1B_GROUP_TTT_BATCHES": "false",
    "T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT": "false",
    "T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS": "false",
    "T5GEMMA2_1B_FAST_BACKEND": "transformers",

    # Base-model-resident LoRA path. This keeps one worker per visible GPU for
    # independent grouped TTT/AIRV units instead of one FSDP/DDP job across GPUs.
    "ARC_PERSISTENT_LORA_TTT": "1",
    "ARC_PARALLEL_PERSISTENT_LORA_TTT": "1",
    "ARC_PERSISTENT_LORA_WORKERS_PER_GPU": "1",
    "ARC_PERSISTENT_LORA_INFERENCE": "1",
    "ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE": "0",
    "ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING": "0",
    "ACCELERATE_USE_FSDP": "false",
    "ACCELERATE_USE_DEEPSPEED": "false",
    "ACCELERATE_USE_MEGATRON_LM": "false",

    # Runtime hygiene.
    "ARC_DISABLE_UNSLOTH_IMPORT": "1",
    "ARC_FORCE_T5GEMMA2_DROPVISION_PATCH": "1",
    "ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE": "0",
    "ARC_SAFE_UNIFORM_CROP": "1",
    "T5GEMMA2_1B_SAFE_UNIFORM_CROP": "1",
    "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
    "PRESERVE_FINETUNED_MODEL": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_DATASETS_DISABLE_MEMORY_MAPPING": "1",
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",
}

for key, value in USER_CONFIG.items():
    if value is None:
        continue
    text = str(value).strip()
    if not text:
        os.environ.pop(key, None)
    else:
        os.environ[key] = text

rerun_value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
is_rerun = rerun_value in {"1", "true", "t", "yes", "y", "on"}
os.environ.setdefault("TEST_MODE", "false" if is_rerun else "true")

print("Editable USER_CONFIG applied.")
print("KAGGLE_IS_COMPETITION_RERUN:", os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "<unset>"))
print("MODEL_CONFIG_MODULES:", os.environ.get("MODEL_CONFIG_MODULES"))
print("T5GEMMA2_BASE_DATASET:", os.environ.get("T5GEMMA2_BASE_DATASET"))
print("T5GEMMA2_MODEL_DATASET:", os.environ.get("T5GEMMA2_MODEL_DATASET"))
print("TEST_MODE:", os.environ.get("TEST_MODE", "<unset>"))
print("SE:", os.environ.get("SE"))
print("T5Gemma public TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5Gemma private TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5Gemma train batch/GA/procs:", os.environ.get("T5GEMMA2_1B_TRAIN_BATCH_SIZE"), os.environ.get("T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS"), os.environ.get("T5GEMMA2_1B_TRAIN_NUM_PROCESSES"))
print("Parallel persistent LoRA:", os.environ.get("ARC_PARALLEL_PERSISTENT_LORA_TTT"), "workers_per_gpu=", os.environ.get("ARC_PERSISTENT_LORA_WORKERS_PER_GPU"))
'''


SUMMARY_CELL = r'''import os
from src.modules import config

print("Environment:", config.ENVIRONMENT)
print("Kaggle competition rerun env:", os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "<unset>"))
print("TEST_MODE:", config.TEST_MODE)
print("TEST_MODE_TASK_IDS:", os.environ.get("TEST_MODE_TASK_IDS", "<sample>"))
print("TEST_MODE_NUM_TASKS:", os.environ.get("TEST_MODE_NUM_TASKS", "<unset>"))
print("DATA_PATH:", config.DATA_PATH)
print("MODEL_CONFIG_MODULES:", os.environ.get("MODEL_CONFIG_MODULES"))
print("MODEL_PATHS:", config.MODEL_PATHS)
print("TOTAL_TIME_SECONDS:", config.TOTAL_TIME)
print("BUFFER_TIME_SECONDS:", config.BUFFER_TIME)
print("SE:", os.environ.get("SE"))
print("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_TASK_GROUP_SIZE:", os.environ.get("T5GEMMA2_1B_TASK_GROUP_SIZE"))
print("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS:", os.environ.get("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS"))
print("T5GEMMA2_1B_GROUPED_SELF_ENSEMBLE_PER_GROUP:", os.environ.get("T5GEMMA2_1B_GROUPED_SELF_ENSEMBLE_PER_GROUP"))
print("T5GEMMA2_1B_MAX_INPUT_LENGTH:", os.environ.get("T5GEMMA2_1B_MAX_INPUT_LENGTH"))
print("T5GEMMA2_1B_MAX_TARGET_LENGTH:", os.environ.get("T5GEMMA2_1B_MAX_TARGET_LENGTH"))
print("T5GEMMA2_1B_MAX_GENERATION_LENGTH:", os.environ.get("T5GEMMA2_1B_MAX_GENERATION_LENGTH"))
print("T5GEMMA2_1B_TRAIN_BATCH_SIZE:", os.environ.get("T5GEMMA2_1B_TRAIN_BATCH_SIZE"))
print("T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS:", os.environ.get("T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS"))
print("T5GEMMA2_1B_TRAIN_NUM_PROCESSES:", os.environ.get("T5GEMMA2_1B_TRAIN_NUM_PROCESSES"))
print("T5GEMMA2_1B_EVAL_BATCH_SIZE:", os.environ.get("T5GEMMA2_1B_EVAL_BATCH_SIZE"))
print("ARC_PARALLEL_PERSISTENT_LORA_TTT:", os.environ.get("ARC_PARALLEL_PERSISTENT_LORA_TTT"))
print("ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE:", os.environ.get("ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE"))
print("ARC_PERSISTENT_LORA_WORKERS_PER_GPU:", os.environ.get("ARC_PERSISTENT_LORA_WORKERS_PER_GPU"))
'''


def build_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(
                "# ARC Prize 2026 - T5Gemma2 1B Longmix Internal TTT/AIRV SE2\n\n"
                "Submission notebook for the latest completed T5Gemma2 1B longmix checkpoint using "
                "the internal TTT/AIRV path, 2 self-ensemble runs, and one base-model-resident LoRA "
                "worker per L4 GPU."
            ),
            code_cell(COPY_CODE_CELL),
            code_cell(USER_CONFIG_CELL),
            code_cell(MODEL_RESOLVE_CELL),
            code_cell(PREFLIGHT_CELL),
            code_cell(SUMMARY_CELL),
            code_cell(RUN_CELL),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0",
            },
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


def main() -> int:
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2) + "\n")
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
