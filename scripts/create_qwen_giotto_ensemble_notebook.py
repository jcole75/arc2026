#!/usr/bin/env python3
"""Build the offline L4x4 NVARC-Qwen + Giotto ensemble notebook.

The combined notebook reuses the tested Qwen/CodeT5 runtime bootstrap, runs the
two model families sequentially, and applies a label-free cross-source
agreement policy after both candidate pools have been collected.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE_NOTEBOOK = ROOT / "notebooks" / "arc2026-qwen4b-codet5-policy-grid-kaggle.ipynb"
OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-qwen4b-giotto-ensemble-kaggle.ipynb"


USER_CONFIG_SOURCE = r'''# USER CONFIG - edit this cell before saving/running on Kaggle.
# Direct assignment is intentional: rerunning this cell applies edits immediately.
import os

rerun_value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
is_rerun = rerun_value in {"1", "true", "t", "yes", "y", "on"}

USER_CONFIG = {
    # Models and offline runtime.
    "NVARC_FAST_RERANK_PATHWAY": "external_parallel",
    "DEFAULT_QWEN_MODEL_NAME": "qwen3_4b_grids15_sft139",
    "NVARC_MODEL_PATH": "",
    "GIOTTO_LONGT5_MODEL_PATH": "/kaggle/input/giotto-longt5-arc-model",
    "MODEL_CONFIG_MODULES": "nvarc_qwen3_4b,giotto_longt5_submission_best",
    "NVARC_WHEELHOUSE_DATASET": "arc2026-nvarc-wheelhouse",
    "NVARC_WHEELHOUSE_OVERLAY_DATASET": "arc2026-nvarc-wheelhouse-overlay",
    "NVARC_ALLOW_INTERNET_INSTALL": "0",
    "NVARC_ALLOW_RUNTIME_UNINSTALLS": "0",
    "NVARC_STRICT_WHEEL_COMPAT": "0",

    # Public/editor mode samples challenges; the hidden competition rerun always
    # forces TEST_MODE=false and uses the complete hidden challenge file.
    "TEST_MODE": "false" if is_rerun else "true",
    "TEST_MODE_NUM_TASKS": "4",
    "TEST_MODE_TASK_IDS": "",
    "TEST_MODE_TTT_ITEMS": "40",
    "TEST_MODE_INFERENCE_ITEMS": "40",
    "GLOBAL_TTT_SAMPLES": "10000",
    "GLOBAL_INF_SAMPLES": "5000",
    "TOTAL_TIME_HOURS": "12" if is_rerun else "2.0",
    "BUFFER_TIME_MINUTES": "15" if is_rerun else "3",

    # Run NVARC first as the stronger primary family. Preserve all task keys for
    # Giotto instead of dropping high-confidence Qwen tasks before model 2.
    "NVARC_MAX_SEQ_LENGTH": "5120",
    "NVARC_TRAIN_AUGS": "4",
    "NVARC_EVAL_AUGS": "2",
    "NVARC_TRAIN_NUM_PROCESSES": "4",
    "NVARC_TRAIN_BATCH_SIZE": "1",
    "NVARC_GRADIENT_ACCUMULATION_STEPS": "1",
    "NVARC_EVAL_BATCH_SIZE": "8",
    "NVARC_NOTEBOOK_DFS_BATCH_SIZE": "8",
    "NVARC_LORA_R": "64",
    "NVARC_LORA_ALPHA": "128",
    "NVARC_LEARNING_RATE": "1e-4",
    "NVARC_LOAD_IN_4BIT": "0",
    "NVARC_LEFT_TRUNCATION": "true",
    "NVARC_MAX_SUPPORT_PAIRS": "",
    "NVARC_MAX_TTT_PROMPT_TOKENS": "",
    "NVARC_MAX_INFERENCE_PROMPT_TOKENS": "",
    "NVARC_CONFIDENCE_FILTER_ENABLED": "false",

    # Agreement-gated label-free final selection: preserve Qwen slot 1 and use
    # Giotto to promote an independently matching Qwen candidate into slot 2.
    "NVARC_CONSENSUS_SYNTHESIS_ENABLED": "true",
    "NVARC_CONSENSUS_POLICY": "qwen_giotto_agreement",
    "NVARC_CONSENSUS_QWEN_GIOTTO_AGREEMENT_TOP_K": "8",
    "NVARC_CONSENSUS_QWEN_GIOTTO_MIN_OCCURRENCE": "5",
    "NVARC_CONSENSUS_VERBOSE": "true",
    "NVARC_CONSENSUS_LOG_TASK_LIMIT": "40",
    "NVARC_CONSENSUS_SCORE_IF_SOLUTIONS": "true",

    # Current strongest Giotto submission profile (L4x4 task sharding).
    "GIOTTO_MAX_INPUT_LENGTH": "4096",
    "GIOTTO_MAX_TARGET_LENGTH": "1000",
    "GIOTTO_MAX_GENERATION_LENGTH": "1000",
    "GIOTTO_TRAIN_BATCH_SIZE": "2",
    "GIOTTO_MAX_TRAIN_BATCH_SIZE": "2",
    "GIOTTO_USE_GRADIENT_CHECKPOINTING": "true",
    "GIOTTO_USE_BF16": "true",
    "GIOTTO_USE_FP16": "false",
    "GIOTTO_EVAL_BATCH_SIZE": "4",
    "GIOTTO_NUM_PROCS": "4",
    "GIOTTO_FORCE_SINGLE_WORKER": "false",
    "GIOTTO_DISABLE_TASK_SHARDING": "false",
    "GIOTTO_GROUP_ALL_TASKS": "false",
    "GIOTTO_USE_LORA": "false",
    "GIOTTO_TRAIN_EPOCHS": "2",
    "GIOTTO_GENERATION_NUM_VIEWS": "12",
    "GIOTTO_GENERATION_BEAM_SIZE": "5",
    "GIOTTO_RETURN_TOP_K": "2",
    "GIOTTO_RERANK_POLICY": "score_first",
    "GIOTTO_TTT_USE_ALL_D4": "true",
    "GIOTTO_TTT_COLOR_PERMUTATIONS": "2",
    "GIOTTO_TTT_DEMO_REORDERS": "2",
    "GIOTTO_TTT_TRAVERSALS": "row_by_row",
    "GIOTTO_TTT_MAX_ITEMS": "0",
    "GIOTTO_MAX_SUPPORT_PAIRS": "1",
    "GIOTTO_TTT_MAX_SUPPORT_PAIRS": "1",
    "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS": "1",
    "GIOTTO_SCORING_USE_D4": "true",
    "GIOTTO_SCORING_TRAVERSALS": "row_by_row",
    "GIOTTO_SCORING_CANDIDATE_LIMIT": "12",
    "GIOTTO_CANDIDATE_POOL_TOP_K": "12",
    "GIOTTO_ADAPTIVE_ENABLED": "false",
    "GIOTTO_DEADLINE_GUARD_SECONDS": "180" if is_rerun else "60",
    "GIOTTO_SUBPROCESS_RESERVE_SECONDS": "60" if is_rerun else "30",

    # Divide the guarded runtime between sequential families. Unused NVARC time
    # remains available to Giotto because budgets are recomputed from time left.
    "MODEL_TIME_LIMIT_MINUTES": "",
    "MODEL_TIME_LIMITS_MINUTES": "",
    "MODEL_TIME_LIMITS_SECONDS": "",
    "MODEL_TIME_LIMIT_PROPORTIONAL": "true",
    "MODEL_TIME_WEIGHTS": "0.55,0.45",
    "GLOBAL_TTT_ENABLED": "true",
    "SAVE_STEPS": "2000",
    "ARC_TORCH_OPTIMIZER": "adamw",
    "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",
    "ARC_DATA_PATH_OVERRIDE": "",
}

for key, value in USER_CONFIG.items():
    text = str(value).strip()
    if text:
        os.environ[key] = text
    else:
        os.environ.pop(key, None)

print("Editable USER_CONFIG applied.")
print("Models:", os.environ["MODEL_CONFIG_MODULES"])
print("Competition rerun:", is_rerun)
print("Visible task sample:", os.environ.get("TEST_MODE_NUM_TASKS"))
'''


GIOTTO_ENV_BLOCK = r'''# Qwen + Giotto agreement-gated ensemble postprocessor.
os.environ.setdefault('NVARC_CONSENSUS_SYNTHESIS_ENABLED', 'true')
os.environ.setdefault('NVARC_CONSENSUS_POLICY', 'qwen_giotto_agreement')
os.environ.setdefault('NVARC_CONSENSUS_QWEN_GIOTTO_AGREEMENT_TOP_K', '8')
os.environ.setdefault('NVARC_CONSENSUS_QWEN_GIOTTO_MIN_OCCURRENCE', '5')
os.environ.setdefault('NVARC_CONSENSUS_VERBOSE', 'true')
os.environ.setdefault('NVARC_CONSENSUS_LOG_TASK_LIMIT', '40')
os.environ.setdefault('NVARC_CONSENSUS_SCORE_IF_SOLUTIONS', 'true')
os.environ.setdefault('NVARC_CONFIDENCE_FILTER_ENABLED', 'false')
os.environ.setdefault('GIOTTO_LONGT5_MODEL_PATH', '/kaggle/input/giotto-longt5-arc-model')
os.environ.setdefault('GIOTTO_MAX_INPUT_LENGTH', '4096')
os.environ.setdefault('GIOTTO_MAX_TARGET_LENGTH', '1000')
os.environ.setdefault('GIOTTO_MAX_GENERATION_LENGTH', '1000')
os.environ.setdefault('GIOTTO_TRAIN_BATCH_SIZE', '2')
os.environ.setdefault('GIOTTO_MAX_TRAIN_BATCH_SIZE', '2')
os.environ.setdefault('GIOTTO_USE_GRADIENT_CHECKPOINTING', 'true')
os.environ.setdefault('GIOTTO_USE_BF16', 'true')
os.environ.setdefault('GIOTTO_USE_FP16', 'false')
os.environ.setdefault('GIOTTO_EVAL_BATCH_SIZE', '4')
os.environ.setdefault('GIOTTO_NUM_PROCS', '4')
os.environ.setdefault('GIOTTO_FORCE_SINGLE_WORKER', 'false')
os.environ.setdefault('GIOTTO_DISABLE_TASK_SHARDING', 'false')
os.environ.setdefault('GIOTTO_GROUP_ALL_TASKS', 'false')
os.environ.setdefault('GIOTTO_USE_LORA', 'false')
os.environ.setdefault('GIOTTO_TRAIN_EPOCHS', '2')
os.environ.setdefault('GIOTTO_GENERATION_NUM_VIEWS', '12')
os.environ.setdefault('GIOTTO_GENERATION_BEAM_SIZE', '5')
os.environ.setdefault('GIOTTO_RETURN_TOP_K', '2')
os.environ.setdefault('GIOTTO_RERANK_POLICY', 'score_first')
os.environ.setdefault('GIOTTO_TTT_USE_ALL_D4', 'true')
os.environ.setdefault('GIOTTO_TTT_COLOR_PERMUTATIONS', '2')
os.environ.setdefault('GIOTTO_TTT_DEMO_REORDERS', '2')
os.environ.setdefault('GIOTTO_TTT_TRAVERSALS', 'row_by_row')
os.environ.setdefault('GIOTTO_TTT_MAX_ITEMS', '0')
os.environ.setdefault('GIOTTO_MAX_SUPPORT_PAIRS', '1')
os.environ.setdefault('GIOTTO_TTT_MAX_SUPPORT_PAIRS', '1')
os.environ.setdefault('GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS', '1')
os.environ.setdefault('GIOTTO_SCORING_USE_D4', 'true')
os.environ.setdefault('GIOTTO_SCORING_TRAVERSALS', 'row_by_row')
os.environ.setdefault('GIOTTO_SCORING_CANDIDATE_LIMIT', '12')
os.environ.setdefault('GIOTTO_CANDIDATE_POOL_TOP_K', '12')
os.environ.setdefault('GIOTTO_ADAPTIVE_ENABLED', 'false')
os.environ.setdefault('GIOTTO_DEADLINE_GUARD_SECONDS', '180' if is_rerun else '60')
os.environ.setdefault('GIOTTO_SUBPROCESS_RESERVE_SECONDS', '60' if is_rerun else '30')
os.environ.setdefault('ARC_SKIP_GIT_CHANGES_ARCHIVE', '1')
'''


SUMMARY_SOURCE = r'''# Show effective config summary.
import os
import torch
from src.modules import config

print('TEST_MODE:', config.TEST_MODE)
print('TEST_MODE_NUM_TASKS:', config.TEST_MODE_NUM_TASKS)
print('TEST_MODE_TASK_IDS:', config.TEST_MODE_TASK_IDS or '<sampled>')
print('DATA_PATH:', config.DATA_PATH)
print('MODEL_CONFIG_MODULES:', config.MODEL_CONFIG_MODULES)
print('MODEL_PATHS:', config.MODEL_PATHS)
print('VISIBLE_GPUS:', torch.cuda.device_count())
print('TOTAL_TIME_SECONDS:', config.TOTAL_TIME)
print('BUFFER_TIME_SECONDS:', config.BUFFER_TIME)
print('MODEL_TIME_LIMIT_PROPORTIONAL:', config.MODEL_TIME_LIMIT_PROPORTIONAL)
print('MODEL_TIME_WEIGHTS:', config.MODEL_TIME_WEIGHTS)
print('NVARC_FAST_RERANK_PATHWAY:', os.environ.get('NVARC_FAST_RERANK_PATHWAY'))
print('NVARC_CONFIDENCE_FILTER_ENABLED:', os.environ.get('NVARC_CONFIDENCE_FILTER_ENABLED'))
print('NVARC_CONSENSUS_POLICY:', os.environ.get('NVARC_CONSENSUS_POLICY'))
print('NVARC_TRAIN_AUGS / EVAL_AUGS:', os.environ.get('NVARC_TRAIN_AUGS'), os.environ.get('NVARC_EVAL_AUGS'))
print('GIOTTO_NUM_PROCS:', os.environ.get('GIOTTO_NUM_PROCS'))
print('GIOTTO_TRAIN_EPOCHS:', os.environ.get('GIOTTO_TRAIN_EPOCHS'))
print(
    'GIOTTO_VIEWS / BEAMS:',
    os.environ.get('GIOTTO_GENERATION_NUM_VIEWS'),
    os.environ.get('GIOTTO_GENERATION_BEAM_SIZE'),
)
print('GIOTTO_RERANK_POLICY:', os.environ.get('GIOTTO_RERANK_POLICY'))
print('GIOTTO_CANDIDATE_POOL_TOP_K:', os.environ.get('GIOTTO_CANDIDATE_POOL_TOP_K'))
print(
    'ENSEMBLE_NOTE:',
    'NVARC runs first on all items, Giotto runs second on the same items, '
    'then Qwen fills slot 1; Giotto can promote an exact cross-source match into slot 2.',
)
'''


def _lines(source: str) -> list[str]:
    return source.splitlines(keepends=True)


def build_notebook() -> dict:
    notebook = json.loads(BASE_NOTEBOOK.read_text())
    notebook["cells"][0]["source"] = _lines(
        "# ARC Prize 2026 - NVARC Qwen4B + Giotto LongT5\n\n"
        "Offline L4x4 ensemble. Both models process the same test items; final two-slot selection is label-free.\n"
    )
    notebook["cells"][2]["source"] = _lines(USER_CONFIG_SOURCE)

    runtime_source = "".join(notebook["cells"][3]["source"])
    runtime_source = runtime_source.replace(
        "nvarc_qwen3_4b,codet5_large",
        "nvarc_qwen3_4b,giotto_longt5_submission_best",
    )
    start = runtime_source.index("# Qwen4B + CodeT5 policy-grid submission postprocessor.")
    end = runtime_source.index("os.environ.setdefault('ARC_SKIP_GIT_CHANGES_ARCHIVE', '1')", start)
    end = runtime_source.index("\n", end) + 1
    runtime_source = runtime_source[:start] + GIOTTO_ENV_BLOCK + runtime_source[end:]
    runtime_source = runtime_source.replace(
        "os.environ.setdefault('MODEL_TIME_LIMIT_PROPORTIONAL', 'false')",
        "os.environ.setdefault('MODEL_TIME_LIMIT_PROPORTIONAL', 'true')",
    ).replace(
        "os.environ.setdefault('MODEL_TIME_WEIGHTS', '')",
        "os.environ.setdefault('MODEL_TIME_WEIGHTS', '0.55,0.45')",
    )
    notebook["cells"][3]["source"] = _lines(runtime_source)
    notebook["cells"][5]["source"] = _lines(SUMMARY_SOURCE)
    notebook["metadata"].setdefault("kaggle", {})["accelerator"] = "nvidiaL4"
    return notebook


def main() -> None:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"Wrote {OUTPUT_NOTEBOOK}")


if __name__ == "__main__":
    main()
