from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
)


def _env_lookup(name: str) -> Any:
    env_map = getattr(env_mod, "_ENV", {}) if hasattr(env_mod, "_ENV") else {}
    return os.environ.get(name, env_map.get(name))


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_lookup(name)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _env_int(name: str, default: int) -> int:
    raw = _env_lookup(name)
    try:
        return int(raw) if raw is not None else default
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_lookup(name)
    try:
        return float(raw) if raw is not None else default
    except Exception:
        return default


def _env_str(name: str, default: str) -> str:
    raw = _env_lookup(name)
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


def _pretraining_examples(default: int) -> int | None:
    override = env_mod.PRETRAINING_EXAMPLES_OVERRIDE
    if override is not None:
        return override
    return _env_int("T5GEMMA2_270M_NVARC_PRETRAIN_EXAMPLES", default)


def _pretraining_steps(default: int) -> int | None:
    override = env_mod.PRETRAINING_STEPS_OVERRIDE
    if override is not None:
        return override
    return _env_int("T5GEMMA2_270M_NVARC_PRETRAIN_STEPS", default)


MODEL_PATH = _env_str("T5GEMMA2_270M_MODEL_PATH", "google/t5gemma-2-270m-270m")
DEFAULT_ACTIVE = False

_MAX_INPUT_LENGTH = _env_int("T5GEMMA2_270M_MAX_INPUT_LENGTH", 8192)
_MAX_TARGET_LENGTH = _env_int("T5GEMMA2_270M_MAX_TARGET_LENGTH", 1024)
_MAX_GENERATION_LENGTH = _env_int("T5GEMMA2_270M_MAX_GENERATION_LENGTH", 1024)


MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": _env_bool("T5GEMMA2_270M_AIRV_ENABLED", True),
        "ttt_enabled": _env_bool("T5GEMMA2_270M_TTT_ENABLED", True),
        "prompt_format": "legacy",
        "fast_backend": _env_str("T5GEMMA2_270M_FAST_BACKEND", "transformers").lower(),
        "max_input_length": _MAX_INPUT_LENGTH,
        "max_target_length": _MAX_TARGET_LENGTH,
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "enable_token_filtering": True,
        "attn_implementation": _env_str("T5GEMMA2_270M_ATTN_IMPLEMENTATION", "sdpa"),
        "bitsandbytes": {
            "enabled": _env_bool("T5GEMMA2_270M_LOAD_IN_4BIT", True),
            "allow_training": True,
            "load_in_4bit": _env_bool("T5GEMMA2_270M_LOAD_IN_4BIT", True),
            "compute_dtype": _env_str("T5GEMMA2_270M_BNB_COMPUTE_DTYPE", "bfloat16"),
            "quant_type": "nf4",
            "use_double_quant": True,
            "low_cpu_mem_usage": True,
        },
        "unsloth": {
            "use_rslora": _env_bool("T5GEMMA2_270M_UNSLOTH_USE_RSLORA", True),
            "temporary_location": _env_str("T5GEMMA2_270M_UNSLOTH_TEMP", "/tmp/unsloth_offload"),
            "local_files_only": _env_bool("T5GEMMA2_270M_LOCAL_FILES_ONLY", False),
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int("T5GEMMA2_270M_TASK_GROUP_SIZE", 1),
        "model_averaging": False,
        "learning_rate": _env_float("T5GEMMA2_270M_LEARNING_RATE", 5e-5),
        "weight_decay": _env_float("T5GEMMA2_270M_WEIGHT_DECAY", 0.0),
        "optimizer": _env_str("T5GEMMA2_270M_OPTIMIZER", "adamw"),
        "lr_scheduler_type": _env_str("T5GEMMA2_270M_LR_SCHEDULER_TYPE", "linear"),
        "num_train_epochs": 1,
        "train_batch_size": _env_int("T5GEMMA2_270M_TRAIN_BATCH_SIZE", 1),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": _env_int("T5GEMMA2_270M_GRADIENT_ACCUMULATION_STEPS", 2),
        "num_processes": _env_int("T5GEMMA2_270M_TRAIN_NUM_PROCESSES", 1),
        "seed": _env_int("T5GEMMA2_270M_SEED", 42),
        "gradient_checkpointing": _env_bool("T5GEMMA2_270M_USE_GRADIENT_CHECKPOINTING", True),
        "use_bf16": _env_bool("T5GEMMA2_270M_USE_BF16", True),
        "use_fp16": _env_bool("T5GEMMA2_270M_USE_FP16", False),
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": _env_int("T5GEMMA2_270M_LOGGING_STEPS", 10),
        "warmup_ratio": _env_float("T5GEMMA2_270M_WARMUP_RATIO", 0.0),
        "dataloader_num_workers": 0,
        "save_steps": _env_int("T5GEMMA2_270M_SAVE_STEPS", 250),
        "save_strategy": "no",
        "save_adapter_only": _env_bool("T5GEMMA2_270M_SAVE_ADAPTER_ONLY", True),
        "save_optimizer": _env_bool("T5GEMMA2_270M_SAVE_OPTIMIZER", False),
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "pretrain_dir": None,
        "pretrain_file": _env_str(
            "T5GEMMA2_270M_NVARC_PRETRAIN_FILE",
            "data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz",
        ),
        "pretraining_sample_mode": _env_str("T5GEMMA2_270M_NVARC_PRETRAIN_SAMPLE_MODE", "reservoir"),
        "pretraining_subdir": _env_str(
            "T5GEMMA2_270M_NVARC_PRETRAIN_SUBDIR",
            "t5gemma2_270m_nvarc_legacy",
        ),
        "pretraining_examples": _pretraining_examples(4096),
        "pretraining_steps": _pretraining_steps(512),
        "pretraining_seed": _env_int("T5GEMMA2_270M_NVARC_PRETRAIN_SEED", 42),
        "require_pretraining_success": _env_bool("T5GEMMA2_270M_REQUIRE_PRETRAINING_SUCCESS", True),
        "lora": {
            "enabled": True,
            "r": _env_int("T5GEMMA2_270M_LORA_R", 16),
            "alpha": _env_float("T5GEMMA2_270M_LORA_ALPHA", 32.0),
            "dropout": _env_float("T5GEMMA2_270M_LORA_DROPOUT", 0.05),
            "bias": "none",
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
        "early_stopping": {
            "enabled": True,
            "accuracy_pct_target": 100.0,
        },        
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": _env_int("T5GEMMA2_270M_EVAL_BATCH_SIZE", 16),
        "num_beams": _env_int("T5GEMMA2_270M_NUM_BEAMS", 1),
        "num_return_sequences": _env_int("T5GEMMA2_270M_NUM_RETURN_SEQUENCES", 1),
        "top_k": 50,
        "top_p": 0.95,
        "temperature": _env_float("T5GEMMA2_270M_TEMPERATURE", 0.0),
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "generation_mode": _env_str("T5GEMMA2_270M_GENERATION_MODE", "standard"),
        "nvarc_notebook_dfs_fallback_mode": _env_str(
            "T5GEMMA2_270M_NVARC_NOTEBOOK_DFS_FALLBACK_MODE",
            "standard",
        ),
        "dfs_min_prob": _env_float("T5GEMMA2_270M_DFS_MIN_PROB", 0.2),
        "generation_use_cache": _env_bool("T5GEMMA2_270M_GENERATION_USE_CACHE", False),
        "force_single_char_decoding": _env_bool("T5GEMMA2_270M_FORCE_SINGLE_CHAR_DECODING", False),
        "single_char_allowed_chars": _env_str(
            "T5GEMMA2_270M_SINGLE_CHAR_ALLOWED_CHARS",
            "0123456789 .\\n",
        ),
        "single_char_min_new_tokens": _env_int("T5GEMMA2_270M_SINGLE_CHAR_MIN_NEW_TOKENS", 4),
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": _env_bool("T5GEMMA2_270M_MIXED_PRECISION_INFERENCE", True),
        "preview_interval_batches": _env_int("T5GEMMA2_270M_PREVIEW_INTERVAL_BATCHES", 5),
        "preview_max_samples": 1,
        "preview_show_terminal_grid": True,
        "preview_snippet_chars": 160,
        "oom_reduction_factor": 0.5,
        "min_batch_size": 1,
        "max_oom_retries": 5,
    },
    "ensembling": {
        "enable_self_ensemble": True,
        "enable_model_ensemble": True,
        "enable_run_tracking": True,
        "iterative_ensemble_mode": False,
        "airv_last_cycle_only": False,
    },
}
