from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .. import env as env_mod


PREFIX = "ILLADA_8B_NUMERICCHARS"
DEFAULT_LOCAL_MODEL_PATH = "/media/jcole75/8T/arc2026-models/llada/iLLaDA-8B-Instruct-numericchars"
HF_FALLBACK_MODEL = "GSAI-ML/iLLaDA-8B-Instruct"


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


def _env_json(name: str) -> Any | None:
    raw = _env_lookup(name)
    if raw in (None, ""):
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        return None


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
    return _env_int(f"{PREFIX}_PRETRAIN_EXAMPLES", default)


def _pretraining_steps(default: int) -> int | None:
    override = env_mod.PRETRAINING_STEPS_OVERRIDE
    if override is not None:
        return override
    return _env_int(f"{PREFIX}_PRETRAIN_STEPS", default)


def _resolve_model_path() -> str:
    explicit = _env_lookup(f"{PREFIX}_MODEL_PATH")
    if explicit:
        return str(explicit)
    local_path = Path(DEFAULT_LOCAL_MODEL_PATH)
    if (local_path / "config.json").is_file():
        return str(local_path)
    if _env_bool(f"{PREFIX}_ALLOW_HF_FALLBACK", False):
        return HF_FALLBACK_MODEL
    return str(local_path)


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False

_MAX_LENGTH = _env_int(f"{PREFIX}_MAX_LENGTH", 8192)
_MAX_TARGET_LENGTH = _env_int(f"{PREFIX}_MAX_TARGET_LENGTH", 1024)
_MAX_INPUT_LENGTH = _env_int(f"{PREFIX}_MAX_INPUT_LENGTH", max(1, _MAX_LENGTH - _MAX_TARGET_LENGTH))
_MAX_GENERATION_LENGTH = _env_int(f"{PREFIX}_MAX_GENERATION_LENGTH", _MAX_TARGET_LENGTH)
_TTT_ITEMS = _env_int(f"{PREFIX}_TTT_ITEMS", 128)
_INFERENCE_ITEMS = _env_int(f"{PREFIX}_INFERENCE_ITEMS", 50)
_LOAD_IN_4BIT = _env_bool(f"{PREFIX}_LOAD_IN_4BIT", True)
_MASK_TOKEN_ID = _env_int(f"{PREFIX}_MASK_TOKEN_ID", 3)
_TRAIN_EMBEDDINGS_AND_HEAD = _env_bool(f"{PREFIX}_TRAIN_EMBEDDINGS_AND_LM_HEAD", True)
_PRESERVE_TEST_MODE_ITEM_TARGETS = _env_bool("ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS", False)
_TARGET_TTT_ITEMS = _TTT_ITEMS if (_PRESERVE_TEST_MODE_ITEM_TARGETS or not env_mod.TEST_MODE) else env_mod.TEST_MODE_TTT_ITEMS
_TARGET_INFERENCE_ITEMS = (
    _INFERENCE_ITEMS
    if (_PRESERVE_TEST_MODE_ITEM_TARGETS or not env_mod.TEST_MODE)
    else env_mod.TEST_MODE_INFERENCE_ITEMS
)

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "causal_lm",
        "model_variant": "illada_8b_numericchars_diffusion",
        "airv_enabled": _env_bool(f"{PREFIX}_AIRV_ENABLED", True),
        "ttt_enabled": _env_bool(f"{PREFIX}_TTT_ENABLED", True),
        "prompt_format": "digits_holdout",
        # The reduced tokenizer cannot represent the default "Output:" label.
        "output_label": "",
        "use_notebook_runner": False,
        "dream_enabled": True,
        "mask_token": _env_str(f"{PREFIX}_MASK_TOKEN", "<[MASK]>"),
        "mask_token_id": _MASK_TOKEN_ID,
        "max_input_length": _MAX_INPUT_LENGTH,
        "max_target_length": _MAX_TARGET_LENGTH,
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "max_length": _MAX_LENGTH,
        "enable_token_filtering": True,
        "left_truncation": _env_bool(f"{PREFIX}_LEFT_TRUNCATION", True),
        "attn_implementation": _env_str(f"{PREFIX}_ATTN_IMPLEMENTATION", "sdpa"),
        "torch_dtype": _env_str(f"{PREFIX}_TORCH_DTYPE", "bfloat16"),
        "bitsandbytes": {
            "enabled": _LOAD_IN_4BIT,
            "allow_training": True,
            "load_in_4bit": _LOAD_IN_4BIT,
            "compute_dtype": _env_str(f"{PREFIX}_BNB_COMPUTE_DTYPE", "bfloat16"),
            "quant_type": "nf4",
            "use_double_quant": True,
            "low_cpu_mem_usage": True,
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int(f"{PREFIX}_TASK_GROUP_SIZE", 1),
        "group_itemized_test_items": _env_bool(f"{PREFIX}_GROUP_ITEMIZED_TEST_ITEMS", True),
        "model_averaging": False,
        "learning_rate": _env_float(f"{PREFIX}_LEARNING_RATE", 5e-6),
        "weight_decay": _env_float(f"{PREFIX}_WEIGHT_DECAY", 0.1),
        "optimizer": _env_str(f"{PREFIX}_OPTIMIZER", "adamw"),
        "lr_scheduler_type": _env_str(f"{PREFIX}_LR_SCHEDULER_TYPE", "constant_with_warmup"),
        "num_train_epochs": 1,
        "max_steps": _env_int(f"{PREFIX}_MAX_STEPS", -1),
        "train_batch_size": _env_int(f"{PREFIX}_TRAIN_BATCH_SIZE", 1),
        "per_device_train_batch_size": _env_int(f"{PREFIX}_TRAIN_BATCH_SIZE", 1),
        "gradient_accumulation_steps": _env_int(f"{PREFIX}_GRADIENT_ACCUMULATION_STEPS", 8),
        "num_processes": _env_int(f"{PREFIX}_TRAIN_NUM_PROCESSES", 1),
        "seed": _env_int(f"{PREFIX}_SEED", 42),
        "gradient_checkpointing": _env_bool(f"{PREFIX}_USE_GRADIENT_CHECKPOINTING", True),
        "use_bf16": _env_bool(f"{PREFIX}_USE_BF16", True),
        "use_fp16": _env_bool(f"{PREFIX}_USE_FP16", False),
        "target_total_ttt_items": _TARGET_TTT_ITEMS,
        "max_support_pairs": _env_int(f"{PREFIX}_TTT_MAX_SUPPORT_PAIRS", -1),
        "support_pair_mode": _env_str(f"{PREFIX}_TTT_SUPPORT_PAIR_MODE", "original"),
        "support_pack_policy": _env_str(f"{PREFIX}_TTT_SUPPORT_PACK_POLICY", "none"),
        "ttt_grouped_batching": _env_bool(f"{PREFIX}_GROUP_TTT_BATCHES", False),
        "ttt_group_chunks_adjacent": _env_bool(f"{PREFIX}_GROUP_CHUNKS_ADJACENT", False),
        "logging_steps": _env_int(f"{PREFIX}_LOGGING_STEPS", 10),
        "warmup_ratio": _env_float(f"{PREFIX}_WARMUP_RATIO", 0.03),
        "dataloader_num_workers": 0,
        "save_steps": _env_int(f"{PREFIX}_SAVE_STEPS", 500),
        "save_strategy": "no",
        "save_adapter_only": _env_bool(f"{PREFIX}_SAVE_ADAPTER_ONLY", True),
        "save_optimizer": _env_bool(f"{PREFIX}_SAVE_OPTIMIZER", False),
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "skip_preprocess_token_filtering": _env_bool(f"{PREFIX}_SKIP_PREPROCESS_TOKEN_FILTERING", True),
        "preprocessing_num_workers": _env_int(f"{PREFIX}_PREPROCESS_WORKERS", 0),
        "pretraining_root": _env_str(
            f"{PREFIX}_PRETRAINING_ROOT",
            "/media/jcole75/8T/arc2026-models/pretrained",
        ),
        "pretraining_subdir": _env_str(f"{PREFIX}_PRETRAIN_SUBDIR", "illada_8b_numericchars_nvarc_pretrain1k"),
        "pretraining_examples": _pretraining_examples(10_000),
        "pretraining_steps": _pretraining_steps(1_000),
        "pretraining_seed": _env_int(f"{PREFIX}_PRETRAIN_SEED", 42),
        "require_pretraining_success": _env_bool(f"{PREFIX}_REQUIRE_PRETRAINING_SUCCESS", True),
        "dream": {
            "family": "illada",
            "mask_token_id": _MASK_TOKEN_ID,
            "eps": _env_float(f"{PREFIX}_DIFFUSION_EPS", 1e-3),
            "normalization": _env_str(f"{PREFIX}_LOSS_NORMALIZATION", "sft"),
            "append_eos": _env_bool(f"{PREFIX}_APPEND_EOS", True),
            "mask_full_sequence": _env_bool(f"{PREFIX}_MASK_FULL_SEQUENCE", True),
            "ensure_masked_token": True,
        },
        "hf_pretraining": {
            "enabled": True,
            "dataset_name": _env_str(
                f"{PREFIX}_HF_DATASET",
                "/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced",
            ),
            "split": "train",
            "arc_source": _env_str(f"{PREFIX}_HF_ARC_SOURCE", "nvarc_messages"),
            "non_arc_fraction": 0.0,
            "support_pair_mode": _env_str(f"{PREFIX}_PRETRAIN_SUPPORT_PAIR_MODE", "original"),
            "support_pack_policy": _env_str(f"{PREFIX}_PRETRAIN_SUPPORT_PACK_POLICY", "none"),
            "max_support_pairs": _env_int(f"{PREFIX}_PRETRAIN_MAX_SUPPORT_PAIRS", -1),
            "holdouts_per_row": _env_int(f"{PREFIX}_PRETRAIN_HOLDOUTS_PER_ROW", 1),
            "holdout_strategy": _env_str(f"{PREFIX}_PRETRAIN_HOLDOUT_STRATEGY", "last"),
            "support_reorders_per_holdout": _env_int(f"{PREFIX}_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT", 1),
            "preserve_record_order": _env_bool(f"{PREFIX}_PRETRAIN_PRESERVE_RECORD_ORDER", False),
            "streaming": True,
            "shuffle_buffer_size": _env_int(f"{PREFIX}_HF_SHUFFLE_BUFFER", 4096),
            "seed": _env_int(f"{PREFIX}_PRETRAIN_SEED", 42),
        },
        "lora": {
            "enabled": _env_bool(f"{PREFIX}_LORA_ENABLED", True),
            "r": _env_int(f"{PREFIX}_LORA_R", 16),
            "alpha": _env_float(f"{PREFIX}_LORA_ALPHA", 32.0),
            "dropout": _env_float(f"{PREFIX}_LORA_DROPOUT", 0.05),
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "ensure_weight_tying": _env_bool(f"{PREFIX}_LORA_ENSURE_WEIGHT_TYING", True),
            "skip_kbit_prepare": _env_bool(f"{PREFIX}_LORA_SKIP_KBIT_PREPARE", False),
            "target_modules": _env_csv(
                f"{PREFIX}_LORA_TARGET_MODULES",
                "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
            ),
            "modules_to_save": _env_csv(
                f"{PREFIX}_LORA_MODULES_TO_SAVE",
                "embed_tokens,lm_head" if _TRAIN_EMBEDDINGS_AND_HEAD else "",
            ),
        },
    },
    "inference": {
        "target_total_inference_items": _TARGET_INFERENCE_ITEMS,
        "max_support_pairs": _env_int(f"{PREFIX}_INFERENCE_MAX_SUPPORT_PAIRS", -1),
        "support_pair_mode": _env_str(f"{PREFIX}_INFERENCE_SUPPORT_PAIR_MODE", "original"),
        "support_pack_policy": _env_str(f"{PREFIX}_INFERENCE_SUPPORT_PACK_POLICY", "none"),
        "match_ttt_augmentations": _env_bool(f"{PREFIX}_MATCH_TTT_AUGMENTATIONS", False),
        "match_ttt_augmentations_fallback": _env_str(f"{PREFIX}_MATCH_TTT_AUGMENTATIONS_FALLBACK", "none"),
        "eval_batch_size": _env_int(f"{PREFIX}_EVAL_BATCH_SIZE", 1),
        "use_dynamic_batching": _env_bool(f"{PREFIX}_USE_DYNAMIC_BATCHING", False),
        "max_tokens_per_batch": _env_int(f"{PREFIX}_MAX_TOKENS_PER_BATCH", 16_000),
        "dynamic_max_batch_size": _env_int(f"{PREFIX}_DYNAMIC_MAX_BATCH_SIZE", 4),
        "num_beams": 1,
        "num_return_sequences": _env_int(f"{PREFIX}_NUM_RETURN_SEQUENCES", 1),
        "top_k": None,
        "top_p": None,
        "temperature": _env_float(f"{PREFIX}_TEMPERATURE", 0.0),
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "generation_use_cache": False,
        "generation_mode": "llada_diffusion",
        "diffusion_steps": _env_int(f"{PREFIX}_DIFFUSION_STEPS", 128),
        "llada_block_length": _env_int(f"{PREFIX}_BLOCK_LENGTH", 32),
        "llada_remasking": _env_str(f"{PREFIX}_REMASKING", "low_confidence"),
        "llada_cfg_scale": _env_float(f"{PREFIX}_CFG_SCALE", 0.0),
        "llada_mask_token_id": _MASK_TOKEN_ID,
        "force_single_char_decoding": True,
        "single_char_allowed_chars": _env_str(f"{PREFIX}_SINGLE_CHAR_ALLOWED_CHARS", "0123456789\n"),
        "single_char_min_new_tokens": _env_int(f"{PREFIX}_SINGLE_CHAR_MIN_NEW_TOKENS", 1),
        "use_mixed_precision_inference": _env_bool(f"{PREFIX}_MIXED_PRECISION_INFERENCE", True),
        "preview_interval_batches": _env_int(f"{PREFIX}_PREVIEW_INTERVAL_BATCHES", 5),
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
            f"{PREFIX}_REUSE_FINETUNED_BASE_BETWEEN_GROUPS",
            True,
        ),
        "airv_last_cycle_only": False,
    },
}

_hf_sources_json = _env_json(f"{PREFIX}_HF_SOURCES_JSON") or _env_json(f"{PREFIX}_HF_MIXTURE_JSON")
if _hf_sources_json:
    MODEL_CONFIG["training"]["hf_pretraining"]["sources"] = _hf_sources_json
