from __future__ import annotations

import copy
import importlib
import os
from typing import Any

from . import t5gemma2_1b_numericchars_nvarc as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False
MODEL_CONFIG: dict[str, Any] = copy.deepcopy(_base_module.MODEL_CONFIG)


def _env_lookup(name: str) -> Any:
    env_mod = _base_module.env_mod
    return os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))


def _first_env(names: tuple[str, ...]) -> Any:
    for name in names:
        raw = _env_lookup(name)
        if raw is not None and str(raw).strip() != "":
            return raw
    return None


def _env_bool(names: str | tuple[str, ...], default: bool) -> bool:
    raw = _first_env((names,) if isinstance(names, str) else names)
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


def _env_int(names: str | tuple[str, ...], default: int) -> int:
    raw = _first_env((names,) if isinstance(names, str) else names)
    try:
        return int(raw) if raw is not None else int(default)
    except Exception:
        return int(default)


def _env_float(names: str | tuple[str, ...], default: float) -> float:
    raw = _first_env((names,) if isinstance(names, str) else names)
    try:
        return float(raw) if raw is not None else float(default)
    except Exception:
        return float(default)


def _env_str(names: str | tuple[str, ...], default: str) -> str:
    raw = _first_env((names,) if isinstance(names, str) else names)
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


def _env_str_list(names: str | tuple[str, ...], default: list[str]) -> list[str]:
    raw = _first_env((names,) if isinstance(names, str) else names)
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


general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["model_type"] = "seq2seq"
general_cfg["prompt_format"] = "digits_holdout"
general_cfg["use_notebook_runner"] = False
general_cfg["airv_enabled"] = False
general_cfg["ttt_enabled"] = False
general_cfg["max_input_length"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH", "GIOTTO_MAX_INPUT_LENGTH"),
    2048,
)
general_cfg["max_target_length"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH", "GIOTTO_MAX_TARGET_LENGTH"),
    1024,
)
general_cfg["max_generation_length"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH", "GIOTTO_MAX_GENERATION_LENGTH"),
    1024,
)
general_cfg["left_truncation"] = _env_bool("T5GEMMA2_1B_GIOTTO_LEFT_TRUNCATION", True)
general_cfg["attn_implementation"] = _env_str(
    ("T5GEMMA2_1B_GIOTTO_ATTN_IMPLEMENTATION", "T5GEMMA2_1B_ATTN_IMPLEMENTATION"),
    str(general_cfg.get("attn_implementation", "sdpa") or "sdpa"),
)
safe_uniform_crop_enabled = _env_bool(
    ("T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP", "T5GEMMA2_1B_SAFE_UNIFORM_CROP", "ARC_SAFE_UNIFORM_CROP"),
    False,
)
safe_uniform_crop_border_only = _env_bool(
    (
        "T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP_BORDER_ONLY",
        "T5GEMMA2_1B_SAFE_UNIFORM_CROP_BORDER_ONLY",
        "ARC_SAFE_UNIFORM_CROP_BORDER_ONLY",
    ),
    False,
)
general_cfg["safe_uniform_crop"] = {
    "enabled": safe_uniform_crop_enabled,
    "border_only": safe_uniform_crop_border_only,
}

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["self_ensemble_count"] = _env_int(
    (
        "T5GEMMA2_1B_GIOTTO_SELF_ENSEMBLE_RUNS",
        "T5GEMMA2_1B_SELF_ENSEMBLE_RUNS",
        "GIOTTO_SELF_ENSEMBLE_RUNS",
    ),
    1,
)
training_cfg["task_group_size"] = _env_int("T5GEMMA2_1B_TASK_GROUP_SIZE", 1)
training_cfg["group_itemized_test_items"] = _env_bool("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS", True)
training_cfg["model_averaging"] = False
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["num_train_epochs"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_TRAIN_EPOCHS", "GIOTTO_TRAIN_EPOCHS"),
    1,
)
training_cfg["learning_rate"] = _env_float(
    ("T5GEMMA2_1B_GIOTTO_LEARNING_RATE", "GIOTTO_LEARNING_RATE", "T5GEMMA2_1B_LEARNING_RATE"),
    float(training_cfg.get("learning_rate", 5e-5) or 5e-5),
)
training_cfg["train_batch_size"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE", "GIOTTO_TRAIN_BATCH_SIZE"),
    8,
)
training_cfg["per_device_train_batch_size"] = training_cfg["train_batch_size"]
training_cfg["gradient_accumulation_steps"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS", "GIOTTO_GRADIENT_ACCUMULATION_STEPS"),
    1,
)
training_cfg["num_processes"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_TRAIN_NUM_PROCESSES", "GIOTTO_TRAIN_NUM_PROCESSES"),
    1,
)
training_cfg["gradient_checkpointing"] = _env_bool(
    ("T5GEMMA2_1B_GIOTTO_USE_GRADIENT_CHECKPOINTING", "GIOTTO_USE_GRADIENT_CHECKPOINTING"),
    True,
)
training_cfg["use_bf16"] = _env_bool(("T5GEMMA2_1B_GIOTTO_USE_BF16", "GIOTTO_USE_BF16"), True)
training_cfg["use_fp16"] = _env_bool(("T5GEMMA2_1B_GIOTTO_USE_FP16", "GIOTTO_USE_FP16"), False)
training_cfg.setdefault("self_ttt", {})["enabled"] = False

_base_early_stop_cfg = training_cfg.get("early_stopping") if isinstance(training_cfg.get("early_stopping"), dict) else {}
_early_stop_metric = _first_env(("T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC", "GIOTTO_EARLY_STOP_METRIC"))
_early_stop_cfg: dict[str, Any] = {
    "enabled": _env_bool(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED", "GIOTTO_EARLY_STOP_ENABLED"),
        bool(_base_early_stop_cfg.get("enabled", False)),
    ),
    "patience": _env_int(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_PATIENCE", "GIOTTO_EARLY_STOP_PATIENCE"),
        int(_base_early_stop_cfg.get("patience", 1) or 1),
    ),
    "warmup_steps": _env_int(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_WARMUP_STEPS", "GIOTTO_EARLY_STOP_WARMUP_STEPS"),
        int(_base_early_stop_cfg.get("warmup_steps", 0) or 0),
    ),
    "train_until_stop": _env_bool(
        (
            "T5GEMMA2_1B_GIOTTO_EARLY_STOP_TRAIN_UNTIL_STOP",
            "T5GEMMA2_1B_GIOTTO_TRAIN_UNTIL_EARLY_STOP",
            "GIOTTO_EARLY_STOP_TRAIN_UNTIL_STOP",
            "GIOTTO_TRAIN_UNTIL_EARLY_STOP",
        ),
        bool(_base_early_stop_cfg.get("train_until_stop", False)),
    ),
    "max_steps": _env_int(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_MAX_STEPS", "GIOTTO_EARLY_STOP_MAX_STEPS"),
        int(_base_early_stop_cfg.get("max_steps", 0) or 0),
    ),
    "max_epochs": _env_int(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_MAX_EPOCHS", "GIOTTO_EARLY_STOP_MAX_EPOCHS"),
        int(_base_early_stop_cfg.get("max_epochs", 20) or 20),
    ),
}
if _early_stop_metric is not None and str(_early_stop_metric).strip():
    _early_stop_cfg["metric"] = str(_early_stop_metric).strip()
    _early_stop_cfg["mode"] = _env_str(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_MODE", "GIOTTO_EARLY_STOP_MODE"),
        str(_base_early_stop_cfg.get("mode", "min") or "min"),
    )
    _early_stop_cfg["min_delta"] = _env_float(
        ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_MIN_DELTA", "GIOTTO_EARLY_STOP_MIN_DELTA"),
        float(_base_early_stop_cfg.get("min_delta", 0.0) or 0.0),
    )
    _metric_target = _first_env(("T5GEMMA2_1B_GIOTTO_EARLY_STOP_TARGET", "GIOTTO_EARLY_STOP_TARGET"))
    if _metric_target is not None and str(_metric_target).strip():
        _early_stop_cfg["target"] = _env_float(
            ("T5GEMMA2_1B_GIOTTO_EARLY_STOP_TARGET", "GIOTTO_EARLY_STOP_TARGET"),
            float(_base_early_stop_cfg.get("target", 0.0) or 0.0),
        )
else:
    _early_stop_cfg["accuracy_pct_target"] = _env_float(
        (
            "T5GEMMA2_1B_GIOTTO_EARLY_STOP_ACCURACY",
            "T5GEMMA2_1B_GIOTTO_EARLY_STOP_THRESHOLD",
            "GIOTTO_EARLY_STOP_ACCURACY",
            "GIOTTO_EARLY_STOP_THRESHOLD",
        ),
        float(_base_early_stop_cfg.get("accuracy_pct_target", 100.0) or 100.0),
    )
training_cfg["early_stopping"] = _early_stop_cfg

# This wrapper evaluates saved checkpoints. Do not run the pretraining hook.
training_cfg["pretrain_dir"] = None
training_cfg["pretrain_file"] = None
training_cfg["pretraining_examples"] = 0
training_cfg["pretraining_steps"] = 0
training_cfg["require_pretraining_success"] = False
training_cfg["hf_pretraining"] = {"enabled": False}

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = 0
inference_cfg["eval_batch_size"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE", "GIOTTO_EVAL_BATCH_SIZE"),
    4,
)
inference_cfg["use_dynamic_batching"] = _env_bool(
    ("T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING", "GIOTTO_USE_DYNAMIC_BATCHING"),
    False,
)
inference_cfg["max_tokens_per_batch"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_MAX_TOKENS_PER_BATCH", "GIOTTO_MAX_TOKENS_PER_BATCH"),
    120_000,
)
inference_cfg["dynamic_max_batch_size"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_MAX_BATCH_SIZE", "GIOTTO_MAX_BATCH_SIZE"),
    64,
)
inference_cfg["force_single_char_decoding"] = False
inference_cfg["use_mixed_precision_inference"] = _env_bool(
    ("T5GEMMA2_1B_GIOTTO_USE_MIXED_PRECISION_INFERENCE", "GIOTTO_USE_MIXED_PRECISION_INFERENCE"),
    True,
)
inference_cfg["generation_use_cache"] = True
inference_cfg["max_generation_length"] = general_cfg["max_generation_length"]
inference_cfg["num_beams"] = _env_int(
    ("T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE", "GIOTTO_GENERATION_BEAM_SIZE"),
    2,
)
inference_cfg["num_return_sequences"] = inference_cfg["num_beams"]

beam_size = int(inference_cfg["num_beams"])
num_views = _env_int(("T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS", "GIOTTO_GENERATION_NUM_VIEWS"), 2)
candidate_pool_top_k = _env_int(
    ("T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K", "GIOTTO_CANDIDATE_POOL_TOP_K"),
    max(2, num_views * beam_size),
)

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg.update(
    {
        "enabled": True,
        "serialization_format": "digits_holdout",
        "scoring_enabled": _env_bool(
            ("T5GEMMA2_1B_GIOTTO_SCORING_ENABLED", "GIOTTO_SCORING_ENABLED"),
            True,
        ),
        "force_single_worker": _env_bool(
            ("T5GEMMA2_1B_GIOTTO_FORCE_SINGLE_WORKER", "GIOTTO_FORCE_SINGLE_WORKER"),
            True,
        ),
        "disable_task_sharding": _env_bool(
            ("T5GEMMA2_1B_GIOTTO_DISABLE_TASK_SHARDING", "GIOTTO_DISABLE_TASK_SHARDING"),
            True,
        ),
        "worker_processes": _env_int(("T5GEMMA2_1B_GIOTTO_NUM_PROCS", "GIOTTO_NUM_PROCS"), 0),
        "group_all_tasks": False,
        "return_top_k": _env_int(("T5GEMMA2_1B_GIOTTO_RETURN_TOP_K", "GIOTTO_RETURN_TOP_K"), 2),
        "candidate_pool_top_k": candidate_pool_top_k,
        "rerank_policy": _env_str(
            ("T5GEMMA2_1B_GIOTTO_RERANK_POLICY", "GIOTTO_RERANK_POLICY"),
            "occurrence_first",
        ),
        "filtering_fallback_enabled": _env_bool(
            ("T5GEMMA2_1B_GIOTTO_FILTERING_FALLBACK_ENABLED", "GIOTTO_FILTERING_FALLBACK_ENABLED"),
            True,
        ),
        "safe_uniform_crop": {
            "enabled": safe_uniform_crop_enabled,
            "border_only": safe_uniform_crop_border_only,
        },
        "ttt_train_epochs": training_cfg["num_train_epochs"],
        "oom_retries": _env_int(("T5GEMMA2_1B_GIOTTO_OOM_RETRIES", "GIOTTO_OOM_RETRIES"), 2),
    }
)

max_support_pairs = _env_int(("T5GEMMA2_1B_GIOTTO_MAX_SUPPORT_PAIRS", "GIOTTO_MAX_SUPPORT_PAIRS"), 0)
giotto_cfg["generation"] = {
    "num_views": num_views,
    "beam_size": beam_size,
    "traversal": "row_by_row",
    "use_dynamic_batching": inference_cfg["use_dynamic_batching"],
    "max_tokens_per_batch": inference_cfg["max_tokens_per_batch"],
    "max_batch_size": inference_cfg["dynamic_max_batch_size"],
    "oom_backoff_factor": _env_float(
        ("T5GEMMA2_1B_GIOTTO_OOM_BACKOFF_FACTOR", "GIOTTO_OOM_BACKOFF_FACTOR"),
        0.9,
    ),
    "max_support_pairs": _env_int(
        ("T5GEMMA2_1B_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS", "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS"),
        max_support_pairs,
    ),
}
giotto_cfg["ttt"] = {
    "skip_task_ttt": _env_bool(
        (
            "T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT",
            "T5GEMMA2_1B_GIOTTO_DECODE_ONLY",
            "GIOTTO_SKIP_TASK_TTT",
            "GIOTTO_DECODE_ONLY",
        ),
        True,
    ),
    "use_all_d4": _env_bool(("T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4", "GIOTTO_TTT_USE_ALL_D4"), True),
    "color_permutations": _env_int(
        ("T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS", "GIOTTO_TTT_COLOR_PERMUTATIONS"),
        1,
    ),
    "demo_reorders": _env_int(("T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS", "GIOTTO_TTT_DEMO_REORDERS"), 1),
    "match_generation_views": _env_bool(
        ("T5GEMMA2_1B_GIOTTO_TTT_MATCH_GENERATION_VIEWS", "GIOTTO_TTT_MATCH_GENERATION_VIEWS"),
        False,
    ),
    "views_per_support": _env_int(
        ("T5GEMMA2_1B_GIOTTO_TTT_VIEWS_PER_SUPPORT", "GIOTTO_TTT_VIEWS_PER_SUPPORT"),
        0,
    ),
    "traversals": _env_str_list(
        ("T5GEMMA2_1B_GIOTTO_TTT_TRAVERSALS", "GIOTTO_TTT_TRAVERSALS"),
        ["row_by_row"],
    ),
    "max_items": _env_int(("T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS", "GIOTTO_TTT_MAX_ITEMS"), 0),
    "max_support_pairs": _env_int(
        ("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS", "GIOTTO_TTT_MAX_SUPPORT_PAIRS"),
        max_support_pairs,
    ),
}
giotto_cfg["scoring"] = {
    "use_d4": _env_bool(("T5GEMMA2_1B_GIOTTO_SCORING_USE_D4", "GIOTTO_SCORING_USE_D4"), False),
    "traversals": _env_str_list(
        ("T5GEMMA2_1B_GIOTTO_SCORING_TRAVERSALS", "GIOTTO_SCORING_TRAVERSALS"),
        ["row_by_row"],
    ),
    "candidate_limit": _env_int(
        ("T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT", "GIOTTO_SCORING_CANDIDATE_LIMIT"),
        0,
    ),
    "batch_size": _env_int(("T5GEMMA2_1B_GIOTTO_SCORING_BATCH_SIZE", "GIOTTO_SCORING_BATCH_SIZE"), 4),
    "max_tokens_per_batch": _env_int(
        ("T5GEMMA2_1B_GIOTTO_SCORING_MAX_TOKENS_PER_BATCH", "GIOTTO_SCORING_MAX_TOKENS_PER_BATCH"),
        0,
    ),
    "oom_backoff_factor": _env_float(
        ("T5GEMMA2_1B_GIOTTO_SCORING_OOM_BACKOFF_FACTOR", "GIOTTO_SCORING_OOM_BACKOFF_FACTOR"),
        0.9,
    ),
}

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "T5Gemma2 1B Giotto profile: numeric digits_holdout prompts/targets with Giotto view generation, "
        "inverse augmentation, candidate filtering, and optional teacher-forced reranking."
    )
