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
    candidates = [
        _env_lookup("ARCHITECTS_LLADA_MODEL_PATH"),
        "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC",
        "/kaggle/input/architects-llada-8b-recursive-arc",
        "/kaggle/input/datasets/jcole75/architects-llada-8b-recursive-arc",
    ]
    for candidate in candidates:
        for root in _iter_candidate_roots(candidate):
            if (root / "config.json").is_file():
                return str(root)
    return str(candidates[1])


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False


MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "masked_diffusion",
        "airv_enabled": True,
        "ttt_enabled": _env_bool("ARCHITECTS_LLADA_TTT_ENABLED", False),
        "use_notebook_runner": True,
        "notebook_runner": "architects_llada",
        "prompt_format": "architects_llada_demask",
        "output_label": "",
        "local_files_only": True,
        "architects_llada_dtype": str(_env_lookup("ARCHITECTS_LLADA_DTYPE") or "bf16").strip().lower(),
        "architects_llada_device_map": str(_env_lookup("ARCHITECTS_LLADA_DEVICE_MAP") or "auto").strip(),
        "architects_llada_load_in_4bit": _env_bool("ARCHITECTS_LLADA_LOAD_IN_4BIT", False),
        "architects_llada_recursions": _env_int("ARCHITECTS_LLADA_RECURSIONS", 32),
        "max_length": _env_int("ARCHITECTS_LLADA_MAX_SEQ_LENGTH", 5600),
        "max_input_length": _env_int("ARCHITECTS_LLADA_MAX_SEQ_LENGTH", 5600),
        "max_target_length": _env_int("ARCHITECTS_LLADA_MAX_TARGET_LENGTH", 1024),
        "max_generation_length": _env_int("ARCHITECTS_LLADA_MAX_TARGET_LENGTH", 1024),
        "enable_token_filtering": False,
    },
    "training": {
        "self_ensemble_count": env_mod.SE,
        "task_group_size": _env_int("ARCHITECTS_LLADA_TASK_GROUP_SIZE", 1),
        "model_averaging": False,
        "learning_rate": _env_float("ARCHITECTS_LLADA_LEARNING_RATE", 2e-4),
        "num_train_epochs": 1,
        "train_batch_size": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "seed": _env_int("ARCHITECTS_LLADA_SEED", 42),
        "target_total_ttt_items": 0,
        "save_strategy": "no",
        "use_torch_compile": False,
        "lora": {
            "enabled": False,
            "r": _env_int("ARCHITECTS_LLADA_LORA_R", 32),
            "alpha": _env_float("ARCHITECTS_LLADA_LORA_ALPHA", 24.0),
            "dropout": 0.0,
            "bias": "none",
            "task_type": "masked_lm",
        },
    },
    "inference": {
        "target_total_inference_items": 0,
        "eval_batch_size": 1,
        "num_beams": 1,
        "num_return_sequences": _env_int("ARCHITECTS_LLADA_NUM_GUESSES", 2),
        "temperature": 0.0,
        "max_length": _env_int("ARCHITECTS_LLADA_MAX_SEQ_LENGTH", 5600),
        "max_generation_length": _env_int("ARCHITECTS_LLADA_MAX_TARGET_LENGTH", 1024),
        "generation_mode": "architects_llada_demask",
        "architects_llada_recursions": _env_int("ARCHITECTS_LLADA_RECURSIONS", 32),
        "architects_llada_infer_augs": _env_int("ARCHITECTS_LLADA_INFER_AUGS", 1),
        "architects_llada_num_guesses": _env_int("ARCHITECTS_LLADA_NUM_GUESSES", 2),
        # "solutions" is useful only for controlled known-shape validation.
        # "symbolic" uses zero-leakage shape rules and then falls back according to the next setting.
        "architects_llada_shape_source": str(_env_lookup("ARCHITECTS_LLADA_SHAPE_SOURCE") or "symbolic").strip().lower(),
        "architects_llada_shape_fallback": str(_env_lookup("ARCHITECTS_LLADA_SHAPE_FALLBACK") or "input").strip().lower(),
        "architects_llada_allow_constant_output_shape": _env_bool("ARCHITECTS_LLADA_ALLOW_CONSTANT_OUTPUT_SHAPE", False),
        "use_mixed_precision_inference": False,
        "preview_interval_batches": 1,
        "preview_max_samples": 1,
        "preview_show_terminal_grid": True,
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
