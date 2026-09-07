from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
    apply_unsloth_config_defaults,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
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


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        return int(raw)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        return float(raw)
    except Exception:
        return default


def _env_optional_positive_int(name: str) -> int | None:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        parsed = int(raw)
    except Exception:
        return None
    return parsed if parsed > 0 else None


_CODET5_MAX_SUPPORT_PAIRS = _env_optional_positive_int("CODET5_MAX_SUPPORT_PAIRS")
_SIDECARRANK_AIRV_ENABLED = _env_bool("SIDECARRANK_AIRV_ENABLED", False)


def _default_ttt_items() -> int:
    return env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES


def _default_inference_items() -> int:
    return env_mod.TEST_MODE_INFERENCE_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_INF_SAMPLES


MODEL_PATH = _env_str("CODET5_LARGE_MODEL_PATH", "/kaggle/input/codet5-large")
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "prompt_format": _env_str("CODET5_PROMPT_FORMAT", "legacy"),
        "use_notebook_runner": _env_bool("CODET5_USE_NOTEBOOK_RUNNER", False),
        "left_truncation": _env_bool("CODET5_LEFT_TRUNCATION", False),
        "max_input_length": 2100,
        "max_target_length": 550,
        "max_generation_length": 550,
        "enable_token_filtering": True,
        "tokenizer_dropout": {
            "train": {"enabled": True, "rate": 0.2, "apply_to_labels": False},
            "inference": {"enabled": True, "rate": 0.1},
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "group_itemized_test_items": _env_bool(
            "CODET5_GROUP_ITEMIZED_TEST_ITEMS", False
        ),
        "deduplicate_ttt_keys": _env_bool("CODET5_DEDUPLICATE_TTT_KEYS", True),
        "model_averaging": False,
        "learning_rate": _env_float("CODET5_LEARNING_RATE", 2e-5),
        "weight_decay": 0.03,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
        "use_bf16": _env_bool("CODET5_USE_BF16_TRAINING", True),
        "use_fp16": _env_bool("CODET5_USE_FP16_TRAINING", False),
        "train_batch_size": 1 if not env_mod.USE_FLAX else 3,
        "mini_lr_grid": {
            "enabled": False,  # Disable in TEST_MODE if sweep is too slow.
            "num_trials": 4,
            "min": 2e-6,
            "max": 5e-4,
            "spacing": "log",
            "metric": ["accuracy_pct_max", "loss_train_min", "loss_train_final"],
            "metric_mode": "max",
            "ttt_items": 800,
            "max_steps": 15,
            "max_steps_test_mode": 15,
            "interpolation": "quadratic", # None
            "interpolation_verify": True,
            "interpolation_min_rel_distance": 0.05,
            "finalize_full_run": True,
        },
        "lora": {
            "enabled": False,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "v"],
            "modules_to_save": ["lm_head"],
        },
        "encoder_layer_numbers_for_training": "all",
        "decoder_layer_numbers_for_training": "all",
        "target_total_ttt_items": _env_int("CODET5_TTT_ITEMS", _default_ttt_items()),
        "max_support_pairs": _env_optional_positive_int("CODET5_TTT_MAX_SUPPORT_PAIRS")
        or _CODET5_MAX_SUPPORT_PAIRS,
        "logging_steps": 10,
        "warmup_ratio": 0.0,
        "dataloader_num_workers": 0,
        "use_torch_compile": False,
        # "label_smoothing": 0.1,
        "loss_variant": "focal",
        "label_smoothing": 0.0,
        "focal_gamma": 1.5,
        "focal_alpha": 0.2,
        "eos_weight": 1.2,
        "position_weight_scheme": "exp",  # 'none' | 'linear' | 'exp'
        "position_weight_max": 1.0,
        "focal_gamma_scaling_enabled": True,
        "focal_gamma_start": 1,
        "focal_gamma_end": 10.0, # 1,10 for start end are best
        # "loss_variant": "standard",
        # "focal_gamma": 2.0,
        # "focal_alpha": 0.25,
        # "eos_weight": 1.0,
        # "position_weight_scheme": "none",
        # "position_weight_max": 1.0,
        # Pretraining controls (added for parity)
        "pretrain_file": None,
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
        "pretraining_steps": env_mod.PRETRAINING_STEPS_OVERRIDE,
        "rearc_pretraining": {
            "enabled": False,
            "exclude": ["ARC-2 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "seed": None,
        },
        "power_sampling": {
            "enabled": False,
            "targets": ["ttt", "inference"],
            "power": 1.1,
            "burn_in": 64,
            "seed": None,
            "min_weight": 1e-3,
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.001,
        "use_swp": False,
        "swp_scale": 0.1,
        "swp_step_interval": 1,
        "swp_apply_at_start": False,
        "refine": {
            "enabled": False,
            "mode": "span_corruption",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 8,
            "mask_frac_start": 0.60,
            "mask_frac_end": 0.60,
            "mean_span_len": 1,
            "retry_p_factor": 0.5,
            "retry_p_floor": 0.08,
            "protect_header": True,
            "answer_only": True,
            "place_tag_after_prefix": True,
            "use_time_tag": True,
        },
        "early_stopping": {
            "enabled": False,
            "accuracy_pct_target": 99.0,
        },
    },
    "inference": {
        "target_total_inference_items": _env_int("CODET5_INFERENCE_ITEMS", _default_inference_items()),
        "max_support_pairs": _env_optional_positive_int("CODET5_INFERENCE_MAX_SUPPORT_PAIRS")
        or _CODET5_MAX_SUPPORT_PAIRS,
        "eval_batch_size": _env_int("CODET5_EVAL_BATCH_SIZE", 7 if not env_mod.USE_FLAX else 9),
        "num_beams": 2,
        "num_return_sequences": 2,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        "generation_mode": _env_str("CODET5_GENERATION_MODE", "standard"),
        "nvarc_notebook_dfs_fallback_mode": _env_str(
            "CODET5_NVARC_NOTEBOOK_DFS_FALLBACK_MODE",
            "standard",
        ).strip().lower(),
        "nvarc_notebook_rerank_enabled": _env_bool("CODET5_NVARC_NOTEBOOK_RERANK_ENABLED", False),
        "nvarc_notebook_rerank_candidates": _env_int("CODET5_NVARC_NOTEBOOK_RERANK_CANDIDATES", 4),
        "nvarc_notebook_num_guesses": _env_int("CODET5_NVARC_NOTEBOOK_NUM_GUESSES", 2),
        "nvarc_notebook_rerank_emit_candidates": _env_int(
            "CODET5_NVARC_NOTEBOOK_RERANK_EMIT_CANDIDATES",
            _env_int("CODET5_NVARC_NOTEBOOK_NUM_GUESSES", 2),
        ),
        "nvarc_notebook_selection_algorithm": _env_str(
            "CODET5_NVARC_NOTEBOOK_SELECTION_ALGORITHM",
            "score_kgmon",
        ).strip().lower(),
        "nvarc_notebook_rerank_score_mode": _env_str(
            "CODET5_NVARC_NOTEBOOK_RERANK_SCORE_MODE",
            "full",
        ).strip().lower(),
        "symbolic_filters": {
            "enabled": _env_bool("CODET5_SYMBOLIC_FILTERS_ENABLED", False),
            "fallback_enabled": _env_bool("CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED", False),
            "rules": _env_str("CODET5_SYMBOLIC_FILTER_RULES", "zero_violation"),
        },
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": _env_bool("CODET5_USE_MIXED_PRECISION_INFERENCE", True),
        "preview_interval_batches": _env_int("CODET5_PREVIEW_INTERVAL_BATCHES", 5),
        "preview_max_samples": _env_int("CODET5_PREVIEW_MAX_SAMPLES", 1),
        "preview_show_terminal_grid": _env_bool("CODET5_PREVIEW_SHOW_TERMINAL_GRID", True),
        "preview_snippet_chars": _env_int("CODET5_PREVIEW_SNIPPET_CHARS", 160),
        "use_diverse_beam_search": False,
        "diverse_num_groups": 2,
        "diverse_penalty": 0.6,
        "oom_reduction_factor": 0.2,
        "min_batch_size": 1,
        "max_oom_retries": 5,
        "refine": {
            "during": {
                "enabled": False,  # enable inference-time span-corruption refinement
                "iterative_steps": 8,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.60,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "top_k": 1,
                "batch_size": 8,
                "debug": True,
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,  # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                "top_k": 2,
                "iterative_steps": 8,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.40,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "batch_size": 16,
                "temperature": 0.0,
                "num_beams": 1,
                "top_p": None,
                "replace_original": True,
                "debug": True,
            },
        },
        "consensus_synthesis": {
            "enabled": _env_bool("CODET5_CONSENSUS_SYNTHESIS_ENABLED", _SIDECARRANK_AIRV_ENABLED),
            "policy": _env_str(
                "CODET5_CONSENSUS_POLICY",
                _env_str("SIDECARRANK_POLICY", "sidecarrank_airv" if _SIDECARRANK_AIRV_ENABLED else "agreement_gate"),
            ).strip().lower(),
            "qwen_top_k": _env_int("CODET5_CONSENSUS_QWEN_TOP_K", 4),
            "codet5_top_k": _env_int("CODET5_CONSENSUS_CODET5_TOP_K", 16),
            "qwen_weight_mode": "rank",
            "codet5_weight_mode": "votes",
            "codet5_min_agreement": _env_float("CODET5_CONSENSUS_CODET5_MIN_AGREEMENT", 0.90),
            "codet5_margin": _env_float("CODET5_CONSENSUS_CODET5_MARGIN", -0.05),
            "min_group_size": _env_int("CODET5_CONSENSUS_MIN_GROUP_SIZE", 2),
            "sidecarrank_filter": _env_str("SIDECARRANK_FILTER", "symbolic"),
            "sidecarrank_mode": _env_str("SIDECARRANK_MODE", "symbolic_vote"),
            "sidecarrank_top_similarity_k": _env_int("SIDECARRANK_TOP_SIMILARITY_K", 16),
            "sidecarrank_feature_limit": _env_int("SIDECARRANK_FEATURE_LIMIT", 0),
            "verbose": _env_bool("CODET5_CONSENSUS_VERBOSE", True),
            "log_task_limit": _env_int("CODET5_CONSENSUS_LOG_TASK_LIMIT", 40),
            "score_if_solutions_available": _env_bool("CODET5_CONSENSUS_SCORE_IF_SOLUTIONS", True),
        },
    },
    "ensembling": {
        "enable_self_ensemble": True,
        "enable_model_ensemble": True,
        "enable_run_tracking": True,
        "iterative_ensemble_mode": False,
        "airv_last_cycle_only": False,
    },
}

apply_unsloth_config_defaults(MODEL_CONFIG, env_mod)
