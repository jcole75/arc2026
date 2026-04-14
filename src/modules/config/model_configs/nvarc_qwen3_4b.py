from __future__ import annotations

import os
from pathlib import Path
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


def _env_optimizer(name: str, default: str) -> str:
    raw = _env_lookup(name)
    text = str(raw or default).strip().lower()
    if text == "adamw_torch":
        return "adamw"
    if text in {"adamw", "muon", "adamuon", "adafactor"}:
        return text
    return default


def _env_scheduler(name: str, default: str) -> str:
    raw = _env_lookup(name)
    text = str(raw or default).strip().lower()
    if text in {"linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup", "inverse_sqrt", "reduce_lr_on_plateau"}:
        return text
    return default


def _iter_candidate_roots(candidate: str | None):
    if not candidate:
        return
    root = Path(candidate)
    yield root
    if not root.is_dir():
        return
    try:
        for child in root.iterdir():
            if child.is_dir():
                yield child
    except OSError:
        return


def _resolve_model_path() -> str:
    env_override = (
        os.environ.get("NVARC_MODEL_PATH")
        or os.environ.get("QWEN3_4B_GRIDS15_SFT139_PATH")
    )
    candidates = [
        env_override,
        "/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139",
        "/media/jcole75/Seagate Expansion Drive/arc2026-models/nvarc/qwen3_4b_grids15_sft139",
        "/media/jcole75/NetworkDisk/arc2026-models/nvarc/qwen3_4b_grids15_sft139",
        "/kaggle/input/qwen3_4b_grids15_sft139",
        "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
        "/kaggle/input/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
        "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
        "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
    ]
    for candidate in candidates:
        for root in _iter_candidate_roots(candidate):
            config_path = root / "config.json"
            if config_path.is_file():
                return str(config_path.parent)
    return str(candidates[1])


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False
_DEFAULT_MAX_LENGTH = _env_int("NVARC_MAX_SEQ_LENGTH", 3072)
# Match the original notebook's QwenFormatter.max_new_tokens() budget.
_DEFAULT_MAX_GENERATION_LENGTH = _env_int("NVARC_MAX_GENERATION_LENGTH", 931)
_DEFAULT_MAX_INPUT_LENGTH = _env_int(
    "NVARC_MAX_INPUT_LENGTH",
    max(256, _DEFAULT_MAX_LENGTH - _DEFAULT_MAX_GENERATION_LENGTH),
)
_DEFAULT_MAX_TARGET_LENGTH = _env_int(
    "NVARC_MAX_TARGET_LENGTH",
    _DEFAULT_MAX_GENERATION_LENGTH,
)

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "causal_lm",
        "airv_enabled": True,
        "ttt_enabled": True,
        "fast_backend": str(_env_lookup("NVARC_FAST_BACKEND") or "unsloth").strip().lower(),
        # The notebook-faithful runner is currently the stable high-performing path for this model.
        "use_notebook_runner": _env_bool("NVARC_USE_NOTEBOOK_RUNNER", True),
        "enable_embed_lora": _env_bool("NVARC_ENABLE_EMBED_LORA", False),
        "prompt_format": "nvarc_chat",
        "output_label": "",
        "max_length": _DEFAULT_MAX_LENGTH,
        "max_input_length": _DEFAULT_MAX_INPUT_LENGTH,
        "max_target_length": _DEFAULT_MAX_TARGET_LENGTH,
        "max_generation_length": _DEFAULT_MAX_GENERATION_LENGTH,
        "enable_token_filtering": True,
        "bitsandbytes": {
            "enabled": True,
            "allow_training": True,
            "load_in_4bit": True,
            "compute_dtype": "float16",
            "quant_type": "nf4",
            "use_double_quant": True,
            "low_cpu_mem_usage": True,
        },
        "unsloth": {
            "use_rslora": _env_bool("NVARC_UNSLOTH_USE_RSLORA", True),
            "temporary_location": str(_env_lookup("NVARC_UNSLOTH_TEMP") or "/tmp/unsloth_offload"),
            "local_files_only": True,
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int("NVARC_TASK_GROUP_SIZE", 1),
        "model_averaging": False,
        "learning_rate": _env_float("NVARC_LEARNING_RATE", 5e-6),
        "weight_decay": _env_float("NVARC_WEIGHT_DECAY", 0.0),
        "optimizer": _env_optimizer("NVARC_OPTIM", "adamw"),
        "lr_scheduler_type": _env_scheduler("NVARC_LR_SCHEDULER_TYPE", "cosine"),
        "num_train_epochs": 1,
        "train_batch_size": _env_int("NVARC_TRAIN_BATCH_SIZE", 1),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": _env_int("NVARC_GRADIENT_ACCUMULATION_STEPS", 1),
        "num_processes": _env_int("NVARC_TRAIN_NUM_PROCESSES", 0) or None,
        "seed": _env_int("NVARC_SEED", 42),
        "gradient_checkpointing": _env_bool("NVARC_USE_GRADIENT_CHECKPOINTING", True),
        "nvarc_use_notebook_aug_counts": _env_bool("NVARC_USE_NOTEBOOK_AUG_COUNTS", True),
        "nvarc_notebook_train_augs": _env_int("NVARC_TRAIN_AUGS", 8),
        "use_bf16": False,
        "use_fp16": False,
        "max_length": _DEFAULT_MAX_LENGTH,
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "logging_steps": 10,
        "warmup_ratio": 0.0,
        "dataloader_num_workers": 0,
        "save_steps": 2000,
        "save_strategy": "no",
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "early_stopping": {
            "enabled": _env_bool("NVARC_EARLY_STOP_ENABLED", True),
            "accuracy_pct_target": _env_float("NVARC_EARLY_STOP_ACCURACY", 100.0),
            "warmup_steps": _env_int("NVARC_EARLY_STOP_WARMUP_STEPS", 100),
        },
        "lora": {
            "enabled": True,
            "r": _env_int("NVARC_LORA_R", 64),
            "alpha": _env_float("NVARC_LORA_ALPHA", 128.0),
            "dropout": _env_float("NVARC_LORA_DROPOUT", 0.0),
            "bias": "none",
            "task_type": "causal_lm",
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
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "eval_batch_size": _env_int("NVARC_EVAL_BATCH_SIZE", 16),
        "num_beams": 1,
        "num_return_sequences": 2,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        "max_length": _DEFAULT_MAX_LENGTH,
        "max_generation_length": _DEFAULT_MAX_GENERATION_LENGTH,
        "generation_mode": str(_env_lookup("NVARC_GENERATION_MODE") or "nvarc_notebook_dfs").strip().lower(),
        "dfs_min_prob": _env_float("NVARC_NOTEBOOK_DFS_MIN_PROB", 0.2),
        "nvarc_notebook_rerank_enabled": _env_bool("NVARC_NOTEBOOK_RERANK_ENABLED", True),
        "nvarc_notebook_rerank_candidates": _env_int("NVARC_NOTEBOOK_RERANK_CANDIDATES", 4),
        "nvarc_notebook_rerank_aug_limit": _env_int("NVARC_NOTEBOOK_RERANK_AUG_LIMIT", 0),
        "nvarc_notebook_rerank_score_batch_size": _env_int("NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE", 16),
        "nvarc_notebook_num_guesses": _env_int("NVARC_NOTEBOOK_NUM_GUESSES", 2),
        "nvarc_notebook_global_inference_backend": str(
            _env_lookup("NVARC_GLOBAL_INFERENCE_BACKEND") or "vllm"
        ).strip().lower(),
        "nvarc_notebook_selection_algorithm": str(
            _env_lookup("NVARC_NOTEBOOK_SELECTION_ALGORITHM") or "score_kgmon"
        ).strip().lower(),
        "nvarc_use_notebook_aug_counts": _env_bool("NVARC_USE_NOTEBOOK_AUG_COUNTS", True),
        "nvarc_notebook_eval_augs": _env_int("NVARC_EVAL_AUGS", 2),
        "disable_unsloth_import": _env_bool("NVARC_DISABLE_UNSLOTH_INFERENCE_IMPORT", False),
        "z_score_filtering_threshold": Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": _env_bool("NVARC_USE_MIXED_PRECISION_INFERENCE", False),
        "preview_interval_batches": 5,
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
        "reuse_finetuned_base_between_groups": _env_bool("NVARC_REUSE_FINETUNED_BETWEEN_GROUPS", False),
        "airv_last_cycle_only": False,
    },
}
