from __future__ import annotations

from copy import deepcopy
import os
from typing import Any

from .. import env as env_mod
from .qwen35_9b_numericchars_nvarc import MODEL_CONFIG as _BASE_CONFIG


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


def _pretraining_examples(prefix: str, default: int) -> int | None:
    override = env_mod.PRETRAINING_EXAMPLES_OVERRIDE
    if override is not None:
        return override
    return _env_int(f"{prefix}_PRETRAIN_EXAMPLES", default)


def _pretraining_steps(prefix: str, default: int) -> int | None:
    override = env_mod.PRETRAINING_STEPS_OVERRIDE
    if override is not None:
        return override
    return _env_int(f"{prefix}_PRETRAIN_STEPS", default)


def build_numericchars_causal_config(
    *,
    prefix: str,
    model_variant: str,
    pretraining_subdir_default: str,
    lora_target_modules_default: str,
) -> dict[str, Any]:
    cfg = deepcopy(_BASE_CONFIG)

    max_input = _env_int(f"{prefix}_MAX_INPUT_LENGTH", 2048)
    max_target = _env_int(f"{prefix}_MAX_TARGET_LENGTH", 1024)
    max_generation = _env_int(f"{prefix}_MAX_GENERATION_LENGTH", 1024)
    max_length = _env_int(f"{prefix}_MAX_LENGTH", max_input)
    ttt_items = _env_int(f"{prefix}_TTT_ITEMS", 128)
    inference_items = _env_int(f"{prefix}_INFERENCE_ITEMS", 50)
    load_in_4bit = _env_bool(f"{prefix}_LOAD_IN_4BIT", True)
    train_embeddings_head = _env_bool(f"{prefix}_TRAIN_EMBEDDINGS_AND_LM_HEAD", True)

    general = cfg["general"]
    general.update(
        {
            "model_type": "causal_lm",
            "model_variant": model_variant,
            "airv_enabled": _env_bool(f"{prefix}_AIRV_ENABLED", True),
            "ttt_enabled": _env_bool(f"{prefix}_TTT_ENABLED", True),
            "prompt_format": "digits_holdout",
            "use_notebook_runner": False,
            "fast_backend": _env_str(f"{prefix}_FAST_BACKEND", "transformers").lower(),
            "max_input_length": max_input,
            "max_target_length": max_target,
            "max_generation_length": max_generation,
            "max_length": max_length,
            "enable_token_filtering": True,
            "left_truncation": _env_bool(f"{prefix}_LEFT_TRUNCATION", True),
            "attn_implementation": _env_str(f"{prefix}_ATTN_IMPLEMENTATION", "sdpa"),
            "torch_dtype": _env_str(f"{prefix}_TORCH_DTYPE", "bfloat16"),
            "bitsandbytes": {
                "enabled": load_in_4bit,
                "allow_training": True,
                "load_in_4bit": load_in_4bit,
                "compute_dtype": _env_str(f"{prefix}_BNB_COMPUTE_DTYPE", "bfloat16"),
                "quant_type": "nf4",
                "use_double_quant": True,
                "low_cpu_mem_usage": True,
            },
        }
    )

    training = cfg["training"]
    training.update(
        {
            "task_group_size": _env_int(f"{prefix}_TASK_GROUP_SIZE", 1),
            "group_itemized_test_items": _env_bool(f"{prefix}_GROUP_ITEMIZED_TEST_ITEMS", True),
            "learning_rate": _env_float(f"{prefix}_LEARNING_RATE", 5e-5),
            "weight_decay": _env_float(f"{prefix}_WEIGHT_DECAY", 0.01),
            "optimizer": _env_str(f"{prefix}_OPTIMIZER", "adamw"),
            "lr_scheduler_type": _env_str(f"{prefix}_LR_SCHEDULER_TYPE", "linear"),
            "train_batch_size": _env_int(f"{prefix}_TRAIN_BATCH_SIZE", 1),
            "per_device_train_batch_size": _env_int(f"{prefix}_TRAIN_BATCH_SIZE", 1),
            "gradient_accumulation_steps": _env_int(f"{prefix}_GRADIENT_ACCUMULATION_STEPS", 8),
            "num_processes": _env_int(f"{prefix}_TRAIN_NUM_PROCESSES", 1),
            "seed": _env_int(f"{prefix}_SEED", 42),
            "gradient_checkpointing": _env_bool(f"{prefix}_USE_GRADIENT_CHECKPOINTING", True),
            "use_bf16": _env_bool(f"{prefix}_USE_BF16", True),
            "use_fp16": _env_bool(f"{prefix}_USE_FP16", False),
            "target_total_ttt_items": ttt_items,
            "max_support_pairs": _env_int(f"{prefix}_TTT_MAX_SUPPORT_PAIRS", -1),
            "support_pair_mode": _env_str(f"{prefix}_TTT_SUPPORT_PAIR_MODE", "original"),
            "ttt_grouped_batching": _env_bool(f"{prefix}_GROUP_TTT_BATCHES", False),
            "ttt_group_chunks_adjacent": _env_bool(f"{prefix}_GROUP_CHUNKS_ADJACENT", False),
            "logging_steps": _env_int(f"{prefix}_LOGGING_STEPS", 10),
            "warmup_ratio": _env_float(f"{prefix}_WARMUP_RATIO", 0.03),
            "save_steps": _env_int(f"{prefix}_SAVE_STEPS", 500),
            "save_adapter_only": _env_bool(f"{prefix}_SAVE_ADAPTER_ONLY", True),
            "save_optimizer": _env_bool(f"{prefix}_SAVE_OPTIMIZER", False),
            "skip_preprocess_token_filtering": _env_bool(f"{prefix}_SKIP_PREPROCESS_TOKEN_FILTERING", True),
            "preprocessing_num_workers": _env_int(f"{prefix}_PREPROCESS_WORKERS", 0),
            "pretraining_subdir": _env_str(f"{prefix}_PRETRAIN_SUBDIR", pretraining_subdir_default),
            "pretraining_examples": _pretraining_examples(prefix, 10_000),
            "pretraining_steps": _pretraining_steps(prefix, 1_000),
            "pretraining_seed": _env_int(f"{prefix}_PRETRAIN_SEED", 42),
            "require_pretraining_success": _env_bool(f"{prefix}_REQUIRE_PRETRAINING_SUCCESS", True),
        }
    )

    hf_cfg = training["hf_pretraining"]
    hf_cfg.update(
        {
            "dataset_name": _env_str(
                f"{prefix}_HF_DATASET",
                "/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced",
            ),
            "support_pair_mode": _env_str(f"{prefix}_PRETRAIN_SUPPORT_PAIR_MODE", "original"),
            "max_support_pairs": _env_int(f"{prefix}_PRETRAIN_MAX_SUPPORT_PAIRS", -1),
            "holdouts_per_row": _env_int(f"{prefix}_PRETRAIN_HOLDOUTS_PER_ROW", 1),
            "holdout_strategy": _env_str(f"{prefix}_PRETRAIN_HOLDOUT_STRATEGY", "last"),
            "support_reorders_per_holdout": _env_int(f"{prefix}_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT", 1),
            "preserve_record_order": _env_bool(f"{prefix}_PRETRAIN_PRESERVE_RECORD_ORDER", False),
            "shuffle_buffer_size": _env_int(f"{prefix}_HF_SHUFFLE_BUFFER", 4096),
            "seed": _env_int(f"{prefix}_PRETRAIN_SEED", 42),
        }
    )

    lora = training["lora"]
    lora.update(
        {
            "enabled": _env_bool(f"{prefix}_LORA_ENABLED", True),
            "r": _env_int(f"{prefix}_LORA_R", 16),
            "alpha": _env_float(f"{prefix}_LORA_ALPHA", 32.0),
            "dropout": _env_float(f"{prefix}_LORA_DROPOUT", 0.05),
            "task_type": "CAUSAL_LM",
            "skip_kbit_prepare": _env_bool(f"{prefix}_LORA_SKIP_KBIT_PREPARE", False),
            "target_modules": _env_csv(f"{prefix}_LORA_TARGET_MODULES", lora_target_modules_default),
            "modules_to_save": _env_csv(
                f"{prefix}_LORA_MODULES_TO_SAVE",
                "embed_tokens,lm_head" if train_embeddings_head else "",
            ),
        }
    )

    inference = cfg["inference"]
    inference.update(
        {
            "target_total_inference_items": inference_items,
            "max_support_pairs": _env_int(f"{prefix}_INFERENCE_MAX_SUPPORT_PAIRS", -1),
            "support_pair_mode": _env_str(f"{prefix}_INFERENCE_SUPPORT_PAIR_MODE", "original"),
            "match_ttt_augmentations": _env_bool(f"{prefix}_MATCH_TTT_AUGMENTATIONS", False),
            "match_ttt_augmentations_fallback": _env_str(f"{prefix}_MATCH_TTT_AUGMENTATIONS_FALLBACK", "none"),
            "eval_batch_size": _env_int(f"{prefix}_EVAL_BATCH_SIZE", 4),
            "use_dynamic_batching": _env_bool(f"{prefix}_USE_DYNAMIC_BATCHING", False),
            "max_tokens_per_batch": _env_int(f"{prefix}_MAX_TOKENS_PER_BATCH", 40_000),
            "dynamic_max_batch_size": _env_int(f"{prefix}_DYNAMIC_MAX_BATCH_SIZE", 16),
            "num_beams": _env_int(f"{prefix}_NUM_BEAMS", 1),
            "num_return_sequences": _env_int(f"{prefix}_NUM_RETURN_SEQUENCES", 1),
            "temperature": _env_float(f"{prefix}_TEMPERATURE", 0.0),
            "max_generation_length": max_generation,
            "generation_use_cache": _env_bool(f"{prefix}_GENERATION_USE_CACHE", True),
            "single_char_allowed_chars": _env_str(f"{prefix}_SINGLE_CHAR_ALLOWED_CHARS", "0123456789=\n;"),
            "single_char_min_new_tokens": _env_int(f"{prefix}_SINGLE_CHAR_MIN_NEW_TOKENS", 4),
            "use_mixed_precision_inference": _env_bool(f"{prefix}_MIXED_PRECISION_INFERENCE", True),
            "preview_interval_batches": _env_int(f"{prefix}_PREVIEW_INTERVAL_BATCHES", 5),
        }
    )

    cfg["ensembling"]["reuse_finetuned_base_between_groups"] = _env_bool(
        f"{prefix}_REUSE_FINETUNED_BASE_BETWEEN_GROUPS",
        True,
    )
    return cfg
