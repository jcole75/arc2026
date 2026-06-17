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


def _env_csv(name: str, default: str | list[str]) -> list[str]:
    raw = _env_lookup(name)
    if raw is None:
        raw = default
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    text = str(raw or "").strip()
    if not text or text.lower() in {"0", "false", "none", "off", "disabled"}:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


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
    return _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_EXAMPLES", default)


def _pretraining_steps(default: int) -> int | None:
    override = env_mod.PRETRAINING_STEPS_OVERRIDE
    if override is not None:
        return override
    return _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_STEPS", default)


MODEL_PATH = _env_str(
    "QWEN35_9B_NUMERICCHARS_MODEL_PATH",
    "/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b-numericchars-textonly",
)
DEFAULT_ACTIVE = False

_MAX_INPUT_LENGTH = _env_int("QWEN35_9B_NUMERICCHARS_MAX_INPUT_LENGTH", 2048)
_MAX_TARGET_LENGTH = _env_int("QWEN35_9B_NUMERICCHARS_MAX_TARGET_LENGTH", 1024)
_MAX_GENERATION_LENGTH = _env_int("QWEN35_9B_NUMERICCHARS_MAX_GENERATION_LENGTH", 1024)
_MAX_LENGTH = _env_int("QWEN35_9B_NUMERICCHARS_MAX_LENGTH", _MAX_INPUT_LENGTH)
_TTT_ITEMS = _env_int("QWEN35_9B_NUMERICCHARS_TTT_ITEMS", 128)
_INFERENCE_ITEMS = _env_int("QWEN35_9B_NUMERICCHARS_INFERENCE_ITEMS", 50)
_LOAD_IN_4BIT = _env_bool("QWEN35_9B_NUMERICCHARS_LOAD_IN_4BIT", True)
_TRAIN_EMBEDDINGS_AND_HEAD = _env_bool("QWEN35_9B_NUMERICCHARS_TRAIN_EMBEDDINGS_AND_LM_HEAD", True)

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "causal_lm",
        "model_variant": "qwen35_9b_numericchars_textonly",
        "airv_enabled": _env_bool("QWEN35_9B_NUMERICCHARS_AIRV_ENABLED", True),
        "ttt_enabled": _env_bool("QWEN35_9B_NUMERICCHARS_TTT_ENABLED", True),
        "prompt_format": "digits_holdout",
        "use_notebook_runner": False,
        "fast_backend": _env_str("QWEN35_9B_NUMERICCHARS_FAST_BACKEND", "transformers").lower(),
        "max_input_length": _MAX_INPUT_LENGTH,
        "max_target_length": _MAX_TARGET_LENGTH,
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "max_length": _MAX_LENGTH,
        "enable_token_filtering": True,
        "left_truncation": _env_bool("QWEN35_9B_NUMERICCHARS_LEFT_TRUNCATION", True),
        "attn_implementation": _env_str("QWEN35_9B_NUMERICCHARS_ATTN_IMPLEMENTATION", "sdpa"),
        "torch_dtype": _env_str("QWEN35_9B_NUMERICCHARS_TORCH_DTYPE", "bfloat16"),
        "bitsandbytes": {
            "enabled": _LOAD_IN_4BIT,
            "allow_training": True,
            "load_in_4bit": _LOAD_IN_4BIT,
            "compute_dtype": _env_str("QWEN35_9B_NUMERICCHARS_BNB_COMPUTE_DTYPE", "bfloat16"),
            "quant_type": "nf4",
            "use_double_quant": True,
            "low_cpu_mem_usage": True,
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int("QWEN35_9B_NUMERICCHARS_TASK_GROUP_SIZE", 1),
        "group_itemized_test_items": _env_bool("QWEN35_9B_NUMERICCHARS_GROUP_ITEMIZED_TEST_ITEMS", True),
        "model_averaging": False,
        "learning_rate": _env_float("QWEN35_9B_NUMERICCHARS_LEARNING_RATE", 5e-5),
        "weight_decay": _env_float("QWEN35_9B_NUMERICCHARS_WEIGHT_DECAY", 0.01),
        "optimizer": _env_str("QWEN35_9B_NUMERICCHARS_OPTIMIZER", "adamw"),
        "lr_scheduler_type": _env_str("QWEN35_9B_NUMERICCHARS_LR_SCHEDULER_TYPE", "linear"),
        "num_train_epochs": 1,
        "train_batch_size": _env_int("QWEN35_9B_NUMERICCHARS_TRAIN_BATCH_SIZE", 1),
        "per_device_train_batch_size": _env_int("QWEN35_9B_NUMERICCHARS_TRAIN_BATCH_SIZE", 1),
        "gradient_accumulation_steps": _env_int("QWEN35_9B_NUMERICCHARS_GRADIENT_ACCUMULATION_STEPS", 8),
        "num_processes": _env_int("QWEN35_9B_NUMERICCHARS_TRAIN_NUM_PROCESSES", 1),
        "seed": _env_int("QWEN35_9B_NUMERICCHARS_SEED", 42),
        "gradient_checkpointing": _env_bool("QWEN35_9B_NUMERICCHARS_USE_GRADIENT_CHECKPOINTING", True),
        "use_bf16": _env_bool("QWEN35_9B_NUMERICCHARS_USE_BF16", True),
        "use_fp16": _env_bool("QWEN35_9B_NUMERICCHARS_USE_FP16", False),
        "target_total_ttt_items": _TTT_ITEMS,
        "max_support_pairs": _env_int("QWEN35_9B_NUMERICCHARS_TTT_MAX_SUPPORT_PAIRS", -1),
        "support_pair_mode": _env_str("QWEN35_9B_NUMERICCHARS_TTT_SUPPORT_PAIR_MODE", "original"),
        "ttt_grouped_batching": _env_bool("QWEN35_9B_NUMERICCHARS_GROUP_TTT_BATCHES", False),
        "ttt_group_chunks_adjacent": _env_bool("QWEN35_9B_NUMERICCHARS_GROUP_CHUNKS_ADJACENT", False),
        "logging_steps": _env_int("QWEN35_9B_NUMERICCHARS_LOGGING_STEPS", 10),
        "warmup_ratio": _env_float("QWEN35_9B_NUMERICCHARS_WARMUP_RATIO", 0.03),
        "dataloader_num_workers": 0,
        "save_steps": _env_int("QWEN35_9B_NUMERICCHARS_SAVE_STEPS", 500),
        "save_strategy": "no",
        "save_adapter_only": _env_bool("QWEN35_9B_NUMERICCHARS_SAVE_ADAPTER_ONLY", True),
        "save_optimizer": _env_bool("QWEN35_9B_NUMERICCHARS_SAVE_OPTIMIZER", False),
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "force_single_char_targets": True,
        "skip_preprocess_token_filtering": _env_bool(
            "QWEN35_9B_NUMERICCHARS_SKIP_PREPROCESS_TOKEN_FILTERING",
            True,
        ),
        "preprocessing_num_workers": _env_int("QWEN35_9B_NUMERICCHARS_PREPROCESS_WORKERS", 0),
        "pretrain_dir": None,
        "pretrain_file": None,
        "pretraining_subdir": _env_str(
            "QWEN35_9B_NUMERICCHARS_PRETRAIN_SUBDIR",
            "qwen35_9b_numericchars_nvarc_pretrain1k",
        ),
        "pretraining_examples": _pretraining_examples(10_000),
        "pretraining_steps": _pretraining_steps(1_000),
        "pretraining_seed": _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_SEED", 42),
        "require_pretraining_success": _env_bool("QWEN35_9B_NUMERICCHARS_REQUIRE_PRETRAINING_SUCCESS", True),
        "hf_pretraining": {
            "enabled": True,
            "dataset_name": _env_str(
                "QWEN35_9B_NUMERICCHARS_HF_DATASET",
                "mindware/nvarc-augmented-rebuilt-v2-balanced",
            ),
            "split": "train",
            "arc_source": "nvarc_messages",
            "non_arc_fraction": 0.0,
            "support_pair_mode": _env_str("QWEN35_9B_NUMERICCHARS_PRETRAIN_SUPPORT_PAIR_MODE", "original"),
            "max_support_pairs": _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_MAX_SUPPORT_PAIRS", -1),
            "holdouts_per_row": _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_HOLDOUTS_PER_ROW", 1),
            "holdout_strategy": _env_str("QWEN35_9B_NUMERICCHARS_PRETRAIN_HOLDOUT_STRATEGY", "last"),
            "support_reorders_per_holdout": _env_int(
                "QWEN35_9B_NUMERICCHARS_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT",
                1,
            ),
            "preserve_record_order": _env_bool(
                "QWEN35_9B_NUMERICCHARS_PRETRAIN_PRESERVE_RECORD_ORDER",
                False,
            ),
            "streaming": True,
            "shuffle_buffer_size": _env_int("QWEN35_9B_NUMERICCHARS_HF_SHUFFLE_BUFFER", 4096),
            "seed": _env_int("QWEN35_9B_NUMERICCHARS_PRETRAIN_SEED", 42),
        },
        "lora": {
            "enabled": _env_bool("QWEN35_9B_NUMERICCHARS_LORA_ENABLED", True),
            "r": _env_int("QWEN35_9B_NUMERICCHARS_LORA_R", 16),
            "alpha": _env_float("QWEN35_9B_NUMERICCHARS_LORA_ALPHA", 32.0),
            "dropout": _env_float("QWEN35_9B_NUMERICCHARS_LORA_DROPOUT", 0.05),
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": _env_csv(
                "QWEN35_9B_NUMERICCHARS_LORA_TARGET_MODULES",
                "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
            ),
            "modules_to_save": _env_csv(
                "QWEN35_9B_NUMERICCHARS_LORA_MODULES_TO_SAVE",
                "embed_tokens,lm_head" if _TRAIN_EMBEDDINGS_AND_HEAD else "",
            ),
        },
        "early_stopping": {
            "enabled": False,
            "accuracy_pct_target": 100.0,
        },
    },
    "inference": {
        "target_total_inference_items": _INFERENCE_ITEMS,
        "max_support_pairs": _env_int("QWEN35_9B_NUMERICCHARS_INFERENCE_MAX_SUPPORT_PAIRS", -1),
        "support_pair_mode": _env_str("QWEN35_9B_NUMERICCHARS_INFERENCE_SUPPORT_PAIR_MODE", "original"),
        "match_ttt_augmentations": _env_bool("QWEN35_9B_NUMERICCHARS_MATCH_TTT_AUGMENTATIONS", False),
        "match_ttt_augmentations_fallback": _env_str(
            "QWEN35_9B_NUMERICCHARS_MATCH_TTT_AUGMENTATIONS_FALLBACK",
            "none",
        ),
        "eval_batch_size": _env_int("QWEN35_9B_NUMERICCHARS_EVAL_BATCH_SIZE", 4),
        "use_dynamic_batching": _env_bool("QWEN35_9B_NUMERICCHARS_USE_DYNAMIC_BATCHING", False),
        "max_tokens_per_batch": _env_int("QWEN35_9B_NUMERICCHARS_MAX_TOKENS_PER_BATCH", 40_000),
        "dynamic_max_batch_size": _env_int("QWEN35_9B_NUMERICCHARS_DYNAMIC_MAX_BATCH_SIZE", 16),
        "num_beams": _env_int("QWEN35_9B_NUMERICCHARS_NUM_BEAMS", 1),
        "num_return_sequences": _env_int("QWEN35_9B_NUMERICCHARS_NUM_RETURN_SEQUENCES", 1),
        "top_k": 50,
        "top_p": 0.95,
        "temperature": _env_float("QWEN35_9B_NUMERICCHARS_TEMPERATURE", 0.0),
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "generation_use_cache": _env_bool("QWEN35_9B_NUMERICCHARS_GENERATION_USE_CACHE", True),
        "force_single_char_decoding": True,
        "single_char_allowed_chars": _env_str(
            "QWEN35_9B_NUMERICCHARS_SINGLE_CHAR_ALLOWED_CHARS",
            "0123456789=\n;",
        ),
        "single_char_min_new_tokens": _env_int("QWEN35_9B_NUMERICCHARS_SINGLE_CHAR_MIN_NEW_TOKENS", 4),
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": _env_bool("QWEN35_9B_NUMERICCHARS_MIXED_PRECISION_INFERENCE", True),
        "preview_interval_batches": _env_int("QWEN35_9B_NUMERICCHARS_PREVIEW_INTERVAL_BATCHES", 5),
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
        "reuse_finetuned_base_between_groups": _env_bool(
            "QWEN35_9B_NUMERICCHARS_REUSE_FINETUNED_BASE_BETWEEN_GROUPS",
            True,
        ),
        "airv_last_cycle_only": False,
    },
}
