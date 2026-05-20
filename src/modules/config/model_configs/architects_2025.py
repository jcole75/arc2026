from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .. import env as env_mod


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
        os.environ.get("ARCHITECTS_2025_MODEL_PATH")
        or os.environ.get("WB55L_NEMOMINI_FULLEVAL_PATH")
    )
    candidates = [
        env_override,
        "/media/jcole75/Acer/arc2026-models/architects/wb55l_nemomini_fulleval",
        "/media/jcole75/Seagate Expansion Drive/arc2026-models/architects/wb55l_nemomini_fulleval",
        "/media/jcole75/NetworkDisk/arc2026-models/architects/wb55l_nemomini_fulleval",
        "/kaggle/input/wb55l_nemomini_fulleval/transformers/default/1",
        "/kaggle/input/wb55l_nemomini_fulleval/Transformers/default/1",
        "/kaggle/input/models/dfranzen/wb55l_nemomini_fulleval/transformers/default/1",
        "/kaggle/input/models/dfranzen/wb55l_nemomini_fulleval/Transformers/default/1",
    ]
    for candidate in candidates:
        for root in _iter_candidate_roots(candidate):
            config_path = root / "config.json"
            if config_path.is_file():
                return str(config_path.parent)
    return str(candidates[1])


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False
_MAX_SEQ_LENGTH = _env_int("ARCHITECTS_MAX_SEQ_LENGTH", 8192)


MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "causal_lm",
        "airv_enabled": True,
        "ttt_enabled": True,
        "use_notebook_runner": True,
        "notebook_runner": "architects_2025",
        "prompt_format": "architects_premix_3",
        "output_label": "",
        "fast_backend": str(_env_lookup("ARCHITECTS_FAST_BACKEND") or "unsloth").strip().lower(),
        "architects_load_mode": str(_env_lookup("ARCHITECTS_LOAD_MODE") or "unsloth_4bit").strip().lower(),
        "architects_formatter": str(_env_lookup("ARCHITECTS_FORMATTER") or "ArcFormatter_premix_3").strip(),
        "architects_perm_aug": str(_env_lookup("ARCHITECTS_PERM_AUG") or "rnd_all").strip(),
        "local_files_only": _env_bool("ARCHITECTS_LOCAL_FILES_ONLY", True),
        "max_length": _MAX_SEQ_LENGTH,
        "max_input_length": _MAX_SEQ_LENGTH,
        "max_target_length": _env_int("ARCHITECTS_MAX_TARGET_LENGTH", 1024),
        "max_generation_length": _env_int("ARCHITECTS_MAX_GENERATION_LENGTH", 1024),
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
            "use_rslora": _env_bool("ARCHITECTS_UNSLOTH_USE_RSLORA", True),
            "temporary_location": str(_env_lookup("ARCHITECTS_UNSLOTH_TEMP") or "/tmp/unsloth_offload"),
            "local_files_only": True,
        },
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int("ARCHITECTS_TASK_GROUP_SIZE", 1),
        "model_averaging": False,
        "architects_train_augs": _env_int("ARCHITECTS_TRAIN_AUGS", 10),
        "architects_perm_aug": str(_env_lookup("ARCHITECTS_PERM_AUG") or "rnd_all").strip(),
        "learning_rate": _env_float("ARCHITECTS_LEARNING_RATE", 2e-4),
        "embedding_learning_rate": _env_float("ARCHITECTS_EMBEDDING_LEARNING_RATE", 2e-5),
        "weight_decay": _env_float("ARCHITECTS_WEIGHT_DECAY", 0.01),
        "optimizer": str(_env_lookup("ARCHITECTS_OPTIM") or "adamw_8bit").strip(),
        "lr_scheduler_type": str(_env_lookup("ARCHITECTS_LR_SCHEDULER_TYPE") or "cosine").strip(),
        "num_train_epochs": 10,
        "train_batch_size": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": _env_int("ARCHITECTS_GRADIENT_ACCUMULATION_STEPS", 1),
        "seed": _env_int("ARCHITECTS_SEED", 42),
        "gradient_checkpointing": _env_bool("ARCHITECTS_USE_GRADIENT_CHECKPOINTING", True),
        "warmup_ratio": _env_float("ARCHITECTS_WARMUP_RATIO", 0.1),
        "use_bf16": False,
        "use_fp16": False,
        "max_length": _MAX_SEQ_LENGTH,
        # The notebook runner builds ARChitects-format TTT examples internally.
        # Keep the generic pipeline dataset builder idle unless explicitly requested.
        "target_total_ttt_items": _env_int("ARCHITECTS_GENERIC_TTT_ITEMS", 0),
        "logging_steps": 10,
        "save_steps": 2000,
        "save_strategy": "no",
        "use_torch_compile": False,
        "label_smoothing": 0.0,
        "loss_variant": "standard",
        "lora": {
            "enabled": True,
            "r": _env_int("ARCHITECTS_LORA_R", 4),
            "alpha": _env_float("ARCHITECTS_LORA_ALPHA", 16.0),
            "dropout": _env_float("ARCHITECTS_LORA_DROPOUT", 0.0),
            "bias": "none",
            "task_type": "causal_lm",
            "use_rslora": _env_bool("ARCHITECTS_LORA_USE_RSLORA", True),
            "use_gradient_checkpointing": _env_bool("ARCHITECTS_USE_GRADIENT_CHECKPOINTING", True),
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "embed_tokens",
                "lm_head",
            ],
        },
    },
    "inference": {
        # The notebook runner builds ARChitects-format inference examples internally.
        "target_total_inference_items": _env_int("ARCHITECTS_GENERIC_INF_ITEMS", 0),
        "eval_batch_size": 1,
        "num_beams": 1,
        "num_return_sequences": 2,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        "max_length": _MAX_SEQ_LENGTH,
        "max_generation_length": _env_int("ARCHITECTS_MAX_GENERATION_LENGTH", 1024),
        "generation_mode": "architects_turbo_dfs",
        "architects_min_prob": _env_float("ARCHITECTS_MIN_PROB", 0.13),
        "architects_use_turbo": _env_bool("ARCHITECTS_USE_TURBO", True),
        "architects_use_aug_score": _env_bool("ARCHITECTS_USE_AUG_SCORE", True),
        "architects_infer_aug_n": _env_int("ARCHITECTS_INFER_AUGS", 1),
        "architects_num_guesses": _env_int("ARCHITECTS_NUM_GUESSES", 2),
        "architects_prob_baseline": _env_float("ARCHITECTS_PROB_BASELINE", 0.05),
        "architects_perm_aug": str(_env_lookup("ARCHITECTS_PERM_AUG") or "rnd_all").strip(),
        "use_mixed_precision_inference": False,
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
        "reuse_finetuned_base_between_groups": False,
        "airv_last_cycle_only": False,
    },
}
