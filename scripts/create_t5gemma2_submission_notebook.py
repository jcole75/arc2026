#!/usr/bin/env python3
"""Generate the T5Gemma2 10k full-support Kaggle submission notebook."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "t5gemma2-1b-numericchars-10k-full8192-kaggle.ipynb"


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


COPY_CODE_CELL = r'''from pathlib import Path
import os
import shutil
import sys
import zipfile

owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
dataset_candidates = [
    Path("/kaggle/input/arc2026-solution-code"),
    Path("/kaggle/input/datasets") / owner / "arc2026-solution-code",
]
dataset_root = next((candidate for candidate in dataset_candidates if candidate.exists()), dataset_candidates[0])
working_root = Path(".")

if not dataset_root.exists():
    raise FileNotFoundError(f"Code dataset not mounted. Checked: {dataset_candidates}")

for name in ["src", "scripts", "notebooks", "data", "docs", "external", "tools"]:
    zip_path = dataset_root / f"{name}.zip"
    dir_path = dataset_root / name
    dst_path = working_root / name
    if dst_path.exists():
        shutil.rmtree(dst_path)
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(working_root)
        print(f"Extracted {zip_path}")
    elif dir_path.exists():
        shutil.copytree(dir_path, dst_path)
        print(f"Copied {dir_path}/")

for name in ["requirements.txt", "README.md", ".gitignore", "Makefile", "pyproject.toml", "entry_points.md"]:
    src = dataset_root / name
    if src.exists():
        shutil.copy2(src, working_root / name)
        print(f"Copied {src}")

if not (working_root / "src").exists():
    raise FileNotFoundError(f"src was not found in the mounted code dataset: {dataset_root}")

root_text = str(working_root.resolve())
if root_text not in sys.path:
    sys.path.insert(0, root_text)
'''


USER_CONFIG_CELL = r'''# USER CONFIG - edit this cell before saving/running on Kaggle.
# Blank TEST_MODE means auto: public visible Kaggle runs use the evaluation split,
# while hidden KAGGLE_IS_COMPETITION_RERUN=true runs use the competition test split.
import os

USER_CONFIG = {
    # Model dataset created by scripts/upload_t5gemma2_model_to_kaggle.py.
    "T5GEMMA2_MODEL_DATASET": "t5gemma2-1b-numericchars-repretrain10k",
    "T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH": "",  # auto-resolved to a writable adapter copy below
    "MODEL_PATHS": "",  # auto-resolved to the same writable adapter copy below
    "MODEL_CONFIG_MODULES": "t5gemma2_1b_numericchars_nvarc_ttt_airv_grid",

    # Scope and time. Public visible run: 4 tasks from the 30-task ARC-AGI-2 eval holdout.
    # Hidden private rerun ignores this subset and processes the active test split.
    "TEST_MODE": "",
    "TEST_MODE_NUM_TASKS": "4",
    "TEST_MODE_SAMPLE_SEED": "42",
    "TEST_MODE_TASK_IDS": "16b78196,16de56c4,221dfab4,247ef758",
    "ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS": "true",
    "TOTAL_TIME_HOURS": "12",
    "BUFFER_TIME_MINUTES": "15",

    # Full-support 8192 condition from the clean local 10-task run.
    # Public values apply to the visible/editor evaluation smoke; private values
    # apply when KAGGLE_IS_COMPETITION_RERUN=true. TTT is per parent-task group.
    # Inference is per test item, so a parent task with 3 test outputs gets
    # 3 * *_INFERENCE_ITEMS_PER_TEST_ITEM prompts.
    "GLOBAL_TTT_ENABLED": "true",
    "SE": "1",
    "T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP": "500",
    "T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": "50",
    "T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP": "500",
    "T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM": "50",
    "T5GEMMA2_1B_TASK_GROUP_SIZE": "1",
    "T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS": "true",
    # Use the full L4x4 allocation. With per-device batch 2 this gives an
    # effective TTT batch of 8 while preserving the 8192-token full-support path.
    "T5GEMMA2_1B_TRAIN_NUM_PROCESSES": "4",
    "T5GEMMA2_1B_TRAIN_BATCH_SIZE": "2",
    "T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS": "1",
    "T5GEMMA2_1B_EVAL_BATCH_SIZE": "20",
    "T5GEMMA2_1B_USE_DYNAMIC_BATCHING": "false",
    "T5GEMMA2_1B_MAX_TOKENS_PER_BATCH": "120000",
    "T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE": "128",
    "T5GEMMA2_1B_MAX_INPUT_LENGTH": "8192",
    "T5GEMMA2_1B_MAX_TARGET_LENGTH": "1024",
    "T5GEMMA2_1B_MAX_GENERATION_LENGTH": "1024",
    "T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING": "true",
    "T5GEMMA2_1B_LEFT_TRUNCATION": "true",
    "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS": "-1",
    "T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE": "original",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS": "true",
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK": "none",
    # Grouped TTT batching is a single-process paired-batch experiment. Leave it
    # off here because DDP needs the default distributed sampler.
    "T5GEMMA2_1B_GROUP_TTT_BATCHES": "false",
    "T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT": "false",
    "T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS": "false",
    "T5GEMMA2_1B_FAST_BACKEND": "transformers",

    # Runtime hygiene.
    "ARC_DISABLE_UNSLOTH_IMPORT": "1",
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
print("TEST_MODE:", os.environ.get("TEST_MODE", "<unset>"))
print("T5Gemma public TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5Gemma private TTT/AIRV:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"), os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
'''


MODEL_RESOLVE_CELL = r'''import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
model_dataset = os.environ.get("T5GEMMA2_MODEL_DATASET", "t5gemma2-1b-numericchars-repretrain10k").strip()
dataset_slug = model_dataset.split("/")[-1]
dataset_candidates = [
    Path("/kaggle/input") / dataset_slug,
    Path("/kaggle/input/datasets") / owner / dataset_slug,
]
dataset_root = next((candidate for candidate in dataset_candidates if candidate.exists()), dataset_candidates[0])
if not dataset_root.exists():
    raise FileNotFoundError(f"T5Gemma model dataset not mounted. Checked: {dataset_candidates}")

base_path = dataset_root / "base"
adapter_path = dataset_root / "adapter"
if not (base_path / "config.json").is_file():
    raise FileNotFoundError(f"Base model config not found under {base_path}")
if not (adapter_path / "adapter_config.json").is_file():
    raise FileNotFoundError(f"Adapter config not found under {adapter_path}")

runtime_adapter = Path("/kaggle/working/t5gemma2_1b_numericchars_repretrain10k_adapter_runtime")
if runtime_adapter.exists():
    shutil.rmtree(runtime_adapter)
shutil.copytree(adapter_path, runtime_adapter)

adapter_config_path = runtime_adapter / "adapter_config.json"
adapter_config = json.loads(adapter_config_path.read_text())
adapter_config["base_model_name_or_path"] = str(base_path)
adapter_config_path.write_text(json.dumps(adapter_config, indent=2) + "\n")

os.environ["T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH"] = str(runtime_adapter)
os.environ["MODEL_PATHS"] = str(runtime_adapter)

print("Resolved T5Gemma base:", base_path)
print("Resolved T5Gemma adapter:", runtime_adapter)
print("Adapter base_model_name_or_path:", json.loads(adapter_config_path.read_text())["base_model_name_or_path"])
'''


PREFLIGHT_CELL = r'''import os
import torch
import transformers

print("torch:", torch.__version__, "cuda:", getattr(torch.version, "cuda", None))
print("transformers:", transformers.__version__)
try:
    import peft
    print("peft:", peft.__version__)
except Exception as exc:
    raise RuntimeError("PEFT is required to load the T5Gemma2 LoRA adapter in this notebook.") from exc

try:
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2ForConditionalGeneration
    print("T5Gemma2 class import: ok")
except Exception as exc:
    raise RuntimeError("This Kaggle image does not have transformers with T5Gemma2 support.") from exc

print("CUDA visible devices:", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))
if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    for idx in range(torch.cuda.device_count()):
        print(f"GPU {idx}:", torch.cuda.get_device_name(idx))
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
print("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP"))
print("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM:", os.environ.get("T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"))
print("T5GEMMA2_1B_TASK_GROUP_SIZE:", os.environ.get("T5GEMMA2_1B_TASK_GROUP_SIZE"))
print("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS:", os.environ.get("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS"))
print("T5GEMMA2_1B_MAX_INPUT_LENGTH:", os.environ.get("T5GEMMA2_1B_MAX_INPUT_LENGTH"))
print("T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE:", os.environ.get("T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE"))
print("T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE:", os.environ.get("T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE"))
'''


RUN_CELL = r'''from src import main
main.main()
'''


def build_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(
                "# ARC Prize 2026 - T5Gemma2 1B 10k Full 8192 Support\n\n"
                "Submission notebook for the T5Gemma2 numericchars 10k checkpoint using full support prompts, "
                "8192-token context, 500 TTT items, and 50 matched AIRV inference prompts.\n"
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
