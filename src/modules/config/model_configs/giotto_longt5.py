from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import apply_unsloth_config_defaults


_LOCAL_DEFAULT = "/media/jcole75/Acer/arc2026-models/giotto/arc-model"
_LOCAL_LEGACY = "/media/jcole75/Acer/arc2026-models/giotti/arc-model"
_KAGGLE_DEFAULT = "/kaggle/input/giotto-longt5-arc-model"
_KAGGLE_LEGACY = "/kaggle/input/giotti-longt5-arc-model"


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


def _env_str_list(name: str, default: list[str]) -> list[str]:
    raw = _env_lookup(name)
    if raw is None:
        return list(default)
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
        return parts or list(default)
    if isinstance(raw, (list, tuple, set)):
        parts = [str(part).strip() for part in raw if str(part).strip()]
        return parts or list(default)
    text = str(raw).strip()
    return [text] if text else list(default)


def _resolve_model_path() -> str:
    explicit = (
        os.getenv("GIOTTO_LONGT5_MODEL_PATH")
        or os.getenv("GIOTTO_MODEL_PATH")
        or os.getenv("LONGT5_GIOTTO_MODEL_PATH")
        or os.getenv("GIOTTI_LONGT5_MODEL_PATH")
        or os.getenv("GIOTTI_MODEL_PATH")
        or os.getenv("LONGT5_GIOTTI_MODEL_PATH")
    )
    if explicit:
        return explicit
    if os.path.exists(_LOCAL_DEFAULT):
        return _LOCAL_DEFAULT
    if os.path.exists(_LOCAL_LEGACY):
        return _LOCAL_LEGACY
    if os.path.exists(_KAGGLE_DEFAULT):
        return _KAGGLE_DEFAULT
    return _KAGGLE_LEGACY


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False

_IS_KAGGLE = bool(getattr(env_mod, "IS_KAGGLE", False))
_TEST_MODE = bool(env_mod.TEST_MODE)
_DEFAULT_MAX_INPUT = 10000
_DEFAULT_MAX_TARGET = 1000
_DEFAULT_MAX_GENERATION = _DEFAULT_MAX_TARGET
_MAX_INPUT_LENGTH = _env_int("GIOTTO_MAX_INPUT_LENGTH", _DEFAULT_MAX_INPUT)
_MAX_TARGET_LENGTH = _env_int("GIOTTO_MAX_TARGET_LENGTH", _DEFAULT_MAX_TARGET)
_MAX_GENERATION_LENGTH = _env_int("GIOTTO_MAX_GENERATION_LENGTH", _DEFAULT_MAX_GENERATION)
_USE_GRADIENT_CHECKPOINTING = _env_bool("GIOTTO_USE_GRADIENT_CHECKPOINTING", _IS_KAGGLE)
_USE_BF16 = _env_bool("GIOTTO_USE_BF16", False if _IS_KAGGLE else True)
_USE_FP16 = _env_bool("GIOTTO_USE_FP16", False)
_TRAIN_BATCH_SIZE = _env_int("GIOTTO_TRAIN_BATCH_SIZE", 1 if _IS_KAGGLE else 2)
_GRADIENT_ACCUMULATION_STEPS = _env_int("GIOTTO_GRADIENT_ACCUMULATION_STEPS", 1)
_EVAL_BATCH_SIZE = _env_int("GIOTTO_EVAL_BATCH_SIZE", 1 if _IS_KAGGLE else 2)
_SELF_ENSEMBLE_COUNT = _env_int("GIOTTO_SELF_ENSEMBLE_COUNT", 1)
_TRAIN_EPOCHS = _env_int("GIOTTO_TRAIN_EPOCHS", 2)
_LOSS_VARIANT = _env_str("GIOTTO_LOSS_VARIANT", "standard")
_LABEL_SMOOTHING = _env_float("GIOTTO_LABEL_SMOOTHING", 0.0)
_FOCAL_GAMMA = _env_float("GIOTTO_FOCAL_GAMMA", 1.5)
_FOCAL_ALPHA = _env_float("GIOTTO_FOCAL_ALPHA", 0.5)
_FOCAL_GAMMA_SCALING_ENABLED = _env_bool("GIOTTO_FOCAL_GAMMA_SCALING_ENABLED", _LOSS_VARIANT == "focal")
_FOCAL_GAMMA_START = _env_float("GIOTTO_FOCAL_GAMMA_START", 1.0 if _LOSS_VARIANT == "focal" else 2.0)
_FOCAL_GAMMA_END = _env_float("GIOTTO_FOCAL_GAMMA_END", 10.0 if _LOSS_VARIANT == "focal" else 2.0)
_EOS_WEIGHT = _env_float("GIOTTO_EOS_WEIGHT", 1.0)
_POSITION_WEIGHT_SCHEME = _env_str("GIOTTO_POSITION_WEIGHT_SCHEME", "none")
_POSITION_WEIGHT_MAX = _env_float("GIOTTO_POSITION_WEIGHT_MAX", 1.0)
_RETURN_TOP_K = _env_int("GIOTTO_RETURN_TOP_K", 2)
_OOM_RETRIES = _env_int("GIOTTO_OOM_RETRIES", 2)
_FORCE_SINGLE_WORKER = _env_bool("GIOTTO_FORCE_SINGLE_WORKER", True)
_DISABLE_TASK_SHARDING = _env_bool("GIOTTO_DISABLE_TASK_SHARDING", True)
_WORKER_PROCESSES = _env_int("GIOTTO_NUM_PROCS", _env_int("GIOTTO_WORKER_PROCESSES", 0))
_GROUP_ALL_TASKS = _env_bool("GIOTTO_GROUP_ALL_TASKS", False)
_GENERATION_NUM_VIEWS = _env_int("GIOTTO_GENERATION_NUM_VIEWS", 4)
_GENERATION_BEAM_SIZE = _env_int("GIOTTO_GENERATION_BEAM_SIZE", 3)
_GENERATION_TRAVERSAL = _env_str("GIOTTO_GENERATION_TRAVERSAL", "row_by_row")
_TTT_USE_ALL_D4 = _env_bool("GIOTTO_TTT_USE_ALL_D4", True)
_TTT_COLOR_PERMUTATIONS = _env_int("GIOTTO_TTT_COLOR_PERMUTATIONS", 2)
_TTT_DEMO_REORDERS = _env_int("GIOTTO_TTT_DEMO_REORDERS", 2)
_TTT_TRAVERSALS = _env_str_list("GIOTTO_TTT_TRAVERSALS", ["row_by_row"])
_TTT_MAX_ITEMS = _env_int("GIOTTO_TTT_MAX_ITEMS", 0)
_TTT_MAX_SUPPORT_PAIRS = _env_int("GIOTTO_TTT_MAX_SUPPORT_PAIRS", _env_int("GIOTTO_MAX_SUPPORT_PAIRS", 0))
_INFERENCE_MAX_SUPPORT_PAIRS = _env_int(
    "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS",
    _env_int("GIOTTO_MAX_SUPPORT_PAIRS", 0),
)
_FILTERING_FALLBACK_ENABLED = _env_bool("GIOTTO_FILTERING_FALLBACK_ENABLED", True)
_SCORING_USE_D4 = _env_bool("GIOTTO_SCORING_USE_D4", True)
_SCORING_TRAVERSALS = _env_str_list("GIOTTO_SCORING_TRAVERSALS", ["row_by_row"])
_SCORING_CANDIDATE_LIMIT = _env_int("GIOTTO_SCORING_CANDIDATE_LIMIT", 4)
_CANDIDATE_POOL_TOP_K = _env_int("GIOTTO_CANDIDATE_POOL_TOP_K", 0)
_RERANK_POLICY = _env_str("GIOTTO_RERANK_POLICY", "occurrence_first")
_ADAPTIVE_ENABLED = _env_bool("GIOTTO_ADAPTIVE_ENABLED", False)
_ADAPTIVE_LONG_RUN_HOURS = _env_float("GIOTTO_ADAPTIVE_LONG_RUN_HOURS_THRESHOLD", 11.0)
_ADAPTIVE_FAST_SECONDS = _env_float("GIOTTO_ADAPTIVE_FAST_SECONDS_PER_TASK", 240.0)
_ADAPTIVE_BALANCED_SECONDS = _env_float("GIOTTO_ADAPTIVE_BALANCED_SECONDS_PER_TASK", 360.0)
_ADAPTIVE_MAX_SECONDS = _env_float("GIOTTO_ADAPTIVE_MAX_SECONDS_PER_TASK", 900.0)
_ADAPTIVE_HIGH_MEMORY_GB = _env_float("GIOTTO_ADAPTIVE_HIGH_MEMORY_GB", 14.0)
_ADAPTIVE_FAST_TRAIN_EPOCHS = _env_int("GIOTTO_ADAPTIVE_FAST_TRAIN_EPOCHS", 1)
_ADAPTIVE_FAST_VIEWS = _env_int("GIOTTO_ADAPTIVE_FAST_GENERATION_NUM_VIEWS", 2)
_ADAPTIVE_FAST_BEAM = _env_int("GIOTTO_ADAPTIVE_FAST_GENERATION_BEAM_SIZE", 2)
_ADAPTIVE_FAST_TTT_USE_ALL_D4 = _env_bool("GIOTTO_ADAPTIVE_FAST_TTT_USE_ALL_D4", False)
_ADAPTIVE_FAST_TTT_COLOR_PERMUTATIONS = _env_int("GIOTTO_ADAPTIVE_FAST_TTT_COLOR_PERMUTATIONS", 1)
_ADAPTIVE_FAST_TTT_DEMO_REORDERS = _env_int("GIOTTO_ADAPTIVE_FAST_TTT_DEMO_REORDERS", 1)
_ADAPTIVE_FAST_TTT_TRAVERSALS = _env_str_list("GIOTTO_ADAPTIVE_FAST_TTT_TRAVERSALS", ["row_by_row"])
_ADAPTIVE_FAST_TTT_MAX_ITEMS = _env_int("GIOTTO_ADAPTIVE_FAST_TTT_MAX_ITEMS", 24)
_ADAPTIVE_FAST_SCORING_USE_D4 = _env_bool("GIOTTO_ADAPTIVE_FAST_SCORING_USE_D4", False)
_ADAPTIVE_FAST_SCORING_TRAVERSALS = _env_str_list("GIOTTO_ADAPTIVE_FAST_SCORING_TRAVERSALS", ["row_by_row"])
_ADAPTIVE_FAST_SCORING_CANDIDATE_LIMIT = _env_int("GIOTTO_ADAPTIVE_FAST_SCORING_CANDIDATE_LIMIT", 2)
_ADAPTIVE_FAST_OOM_RETRIES = _env_int("GIOTTO_ADAPTIVE_FAST_OOM_RETRIES", 1)
_ADAPTIVE_BALANCED_VIEWS = _env_int("GIOTTO_ADAPTIVE_BALANCED_GENERATION_NUM_VIEWS", 8)
_ADAPTIVE_BALANCED_BEAM = _env_int("GIOTTO_ADAPTIVE_BALANCED_GENERATION_BEAM_SIZE", 4)
_ADAPTIVE_BALANCED_TTT_MAX_ITEMS = _env_int("GIOTTO_ADAPTIVE_BALANCED_TTT_MAX_ITEMS", 64)
_ADAPTIVE_BALANCED_SCORING_TRAVERSALS = _env_str_list(
    "GIOTTO_ADAPTIVE_BALANCED_SCORING_TRAVERSALS",
    ["row_by_row", "snake"],
)
_ADAPTIVE_BALANCED_SCORING_CANDIDATE_LIMIT = _env_int("GIOTTO_ADAPTIVE_BALANCED_SCORING_CANDIDATE_LIMIT", 6)
_ADAPTIVE_MAX_VIEWS = _env_int("GIOTTO_ADAPTIVE_MAX_GENERATION_NUM_VIEWS", 12)
_ADAPTIVE_MAX_BEAM = _env_int("GIOTTO_ADAPTIVE_MAX_GENERATION_BEAM_SIZE", 5)
_ADAPTIVE_MAX_TTT_COLOR_PERMUTATIONS = _env_int("GIOTTO_ADAPTIVE_MAX_TTT_COLOR_PERMUTATIONS", 3)
_ADAPTIVE_MAX_TTT_DEMO_REORDERS = _env_int("GIOTTO_ADAPTIVE_MAX_TTT_DEMO_REORDERS", 3)
_ADAPTIVE_MAX_TTT_TRAVERSALS = _env_str_list(
    "GIOTTO_ADAPTIVE_MAX_TTT_TRAVERSALS",
    ["row_by_row", "snake"],
)
_ADAPTIVE_MAX_TTT_MAX_ITEMS = _env_int("GIOTTO_ADAPTIVE_MAX_TTT_MAX_ITEMS", 0)
_ADAPTIVE_MAX_SCORING_TRAVERSALS = _env_str_list(
    "GIOTTO_ADAPTIVE_MAX_SCORING_TRAVERSALS",
    ["row_by_row", "snake"],
)
_ADAPTIVE_MAX_SCORING_CANDIDATE_LIMIT = _env_int("GIOTTO_ADAPTIVE_MAX_SCORING_CANDIDATE_LIMIT", 10)
_ADAPTIVE_MAX_OOM_RETRIES = _env_int("GIOTTO_ADAPTIVE_MAX_OOM_RETRIES", 3)


MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": False,
        "ttt_enabled": False,
        "max_input_length": _MAX_INPUT_LENGTH,
        "max_target_length": _MAX_TARGET_LENGTH,
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "torch_dtype": "bfloat16" if _USE_BF16 else ("float16" if _USE_FP16 else None),
        "enable_token_filtering": False,
        "prompt_format": "legacy",
        "notes": [
            "Giotto path uses task-local LoRA TTT with ARC-token serialization and symmetry-aware rescoring.",
            "Kaggle defaults trade context length for P100-safe task-local LoRA adaptation; override with GIOTTO_* env vars if needed.",
            "Giotto adapts both down and up: short-budget tests throttle TTT/rescoring, while long reruns spend more compute per remaining task.",
        ],
    },
    "training": {
        "self_ensemble_count": _SELF_ENSEMBLE_COUNT,
        "model_averaging": False,
        "learning_rate": 8e-4,
        "weight_decay": 0.0,
        "num_train_epochs": _TRAIN_EPOCHS,
        "gradient_accumulation_steps": _GRADIENT_ACCUMULATION_STEPS,
        "gradient_checkpointing": _USE_GRADIENT_CHECKPOINTING,
        "use_bf16": _USE_BF16,
        "use_fp16": _USE_FP16,
        "train_batch_size": _TRAIN_BATCH_SIZE,
        "logging_steps": 5 if _TEST_MODE else 10,
        "warmup_ratio": 0.0,
        "loss_variant": _LOSS_VARIANT,
        "label_smoothing": _LABEL_SMOOTHING,
        "focal_gamma": _FOCAL_GAMMA,
        "focal_alpha": _FOCAL_ALPHA,
        "focal_gamma_scaling_enabled": _FOCAL_GAMMA_SCALING_ENABLED,
        "focal_gamma_start": _FOCAL_GAMMA_START,
        "focal_gamma_end": _FOCAL_GAMMA_END,
        "eos_weight": _EOS_WEIGHT,
        "position_weight_scheme": _POSITION_WEIGHT_SCHEME,
        "position_weight_max": _POSITION_WEIGHT_MAX,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        "lora": {
            "enabled": True,
            "r": 8,
            "alpha": 16,
            "dropout": 0.0,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        },
    },
    "inference": {
        "eval_batch_size": _EVAL_BATCH_SIZE,
        "num_beams": 3,
        "num_return_sequences": 3,
        "temperature": 1.0,
        "max_generation_length": _MAX_GENERATION_LENGTH,
        "use_mixed_precision_inference": bool(_USE_BF16 or _USE_FP16),
        "giotto": {
            "enabled": True,
            "force_single_worker": _FORCE_SINGLE_WORKER,
            "disable_task_sharding": _DISABLE_TASK_SHARDING,
            "worker_processes": _WORKER_PROCESSES,
            "group_all_tasks": _GROUP_ALL_TASKS,
            "return_top_k": _RETURN_TOP_K,
            "candidate_pool_top_k": _CANDIDATE_POOL_TOP_K,
            "rerank_policy": _RERANK_POLICY,
            "oom_retries": _OOM_RETRIES,
            "filtering_fallback_enabled": _FILTERING_FALLBACK_ENABLED,
            "ttt_train_epochs": _TRAIN_EPOCHS,
            "adaptive": {
                "enabled": _ADAPTIVE_ENABLED,
                "long_run_hours_threshold": _ADAPTIVE_LONG_RUN_HOURS,
                "fast_seconds_per_task": _ADAPTIVE_FAST_SECONDS,
                "balanced_seconds_per_task": _ADAPTIVE_BALANCED_SECONDS,
                "max_seconds_per_task": _ADAPTIVE_MAX_SECONDS,
                "high_memory_gb": _ADAPTIVE_HIGH_MEMORY_GB,
                "fast": {
                    "ttt_train_epochs": _ADAPTIVE_FAST_TRAIN_EPOCHS,
                    "generation_num_views": _ADAPTIVE_FAST_VIEWS,
                    "generation_beam_size": _ADAPTIVE_FAST_BEAM,
                    "ttt_use_all_d4": _ADAPTIVE_FAST_TTT_USE_ALL_D4,
                    "ttt_color_permutations": _ADAPTIVE_FAST_TTT_COLOR_PERMUTATIONS,
                    "ttt_demo_reorders": _ADAPTIVE_FAST_TTT_DEMO_REORDERS,
                    "ttt_max_items": _ADAPTIVE_FAST_TTT_MAX_ITEMS,
                    "ttt_traversals": tuple(_ADAPTIVE_FAST_TTT_TRAVERSALS),
                    "scoring_use_d4": _ADAPTIVE_FAST_SCORING_USE_D4,
                    "scoring_traversals": tuple(_ADAPTIVE_FAST_SCORING_TRAVERSALS),
                    "scoring_candidate_limit": _ADAPTIVE_FAST_SCORING_CANDIDATE_LIMIT,
                    "oom_retries": _ADAPTIVE_FAST_OOM_RETRIES,
                },
                "balanced": {
                    "generation_num_views": _ADAPTIVE_BALANCED_VIEWS,
                    "generation_beam_size": _ADAPTIVE_BALANCED_BEAM,
                    "ttt_max_items": _ADAPTIVE_BALANCED_TTT_MAX_ITEMS,
                    "scoring_traversals": tuple(_ADAPTIVE_BALANCED_SCORING_TRAVERSALS),
                    "scoring_candidate_limit": _ADAPTIVE_BALANCED_SCORING_CANDIDATE_LIMIT,
                },
                "max": {
                    "generation_num_views": _ADAPTIVE_MAX_VIEWS,
                    "generation_beam_size": _ADAPTIVE_MAX_BEAM,
                    "ttt_color_permutations": _ADAPTIVE_MAX_TTT_COLOR_PERMUTATIONS,
                    "ttt_demo_reorders": _ADAPTIVE_MAX_TTT_DEMO_REORDERS,
                    "ttt_max_items": _ADAPTIVE_MAX_TTT_MAX_ITEMS,
                    "ttt_traversals": tuple(_ADAPTIVE_MAX_TTT_TRAVERSALS),
                    "scoring_traversals": tuple(_ADAPTIVE_MAX_SCORING_TRAVERSALS),
                    "scoring_candidate_limit": _ADAPTIVE_MAX_SCORING_CANDIDATE_LIMIT,
                    "oom_retries": _ADAPTIVE_MAX_OOM_RETRIES,
                },
            },
            "generation": {
                "num_views": _GENERATION_NUM_VIEWS,
                "beam_size": _GENERATION_BEAM_SIZE,
                "traversal": _GENERATION_TRAVERSAL,
                "max_support_pairs": _INFERENCE_MAX_SUPPORT_PAIRS,
            },
            "ttt": {
                "use_all_d4": _TTT_USE_ALL_D4,
                "color_permutations": _TTT_COLOR_PERMUTATIONS,
                "demo_reorders": _TTT_DEMO_REORDERS,
                "traversals": _TTT_TRAVERSALS,
                "max_items": _TTT_MAX_ITEMS,
                "max_support_pairs": _TTT_MAX_SUPPORT_PAIRS,
            },
            "scoring": {
                "use_d4": _SCORING_USE_D4,
                "traversals": _SCORING_TRAVERSALS,
                "candidate_limit": _SCORING_CANDIDATE_LIMIT,
            },
        },
    },
}

apply_unsloth_config_defaults(MODEL_CONFIG, env_mod)
