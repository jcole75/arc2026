from __future__ import annotations

import copy
import importlib
import os
from typing import Any

from . import codet5_small as _base_module


_base_module = importlib.reload(_base_module)


def _env_lookup(name: str) -> Any:
    env_map = getattr(_base_module.env_mod, "_ENV", {}) if hasattr(_base_module, "env_mod") else {}
    return os.environ.get(name, env_map.get(name))


def _first_env(names: str | tuple[str, ...]) -> Any:
    for name in ((names,) if isinstance(names, str) else names):
        raw = _env_lookup(name)
        if raw is not None and str(raw).strip() != "":
            return raw
    return None


def _env_bool(names: str | tuple[str, ...], default: bool) -> bool:
    raw = _first_env(names)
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
    raw = _first_env(names)
    try:
        return int(raw) if raw is not None else int(default)
    except Exception:
        return int(default)


MODEL_PATH = os.environ.get("CODET5_SMALL_MODEL_PATH", _base_module.MODEL_PATH)
DEFAULT_ACTIVE = False

MODEL_CONFIG: dict[str, Any] = copy.deepcopy(_base_module.MODEL_CONFIG)

general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["airv_enabled"] = True
general_cfg["ttt_enabled"] = True
general_cfg["use_notebook_runner"] = False

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["deduplicate_ttt_keys"] = _env_bool("CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS", True)
training_cfg["self_ensemble_count"] = _env_int("SE", int(training_cfg.get("self_ensemble_count", 1) or 1))
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = _env_int(
    ("CODET5_AIRV_GIOTTO_TTT_ITEMS", "TEST_MODE_TTT_ITEMS"),
    int(training_cfg.get("target_total_ttt_items", 0) or 0),
)
training_cfg["num_train_epochs"] = _env_int(
    ("CODET5_AIRV_GIOTTO_TRAIN_EPOCHS", "CODET5_TRAIN_EPOCHS"),
    int(training_cfg.get("num_train_epochs", 1) or 1),
)
training_cfg["gradient_accumulation_steps"] = _env_int(
    ("CODET5_AIRV_GIOTTO_GRADIENT_ACCUMULATION_STEPS", "CODET5_GRADIENT_ACCUMULATION_STEPS"),
    int(training_cfg.get("gradient_accumulation_steps", 16) or 16),
)
training_cfg.setdefault("self_ttt", {})["enabled"] = _env_bool("CODET5_SELF_TTT_ENABLED", False)

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int(
    ("CODET5_AIRV_GIOTTO_INFERENCE_ITEMS", "TEST_MODE_INFERENCE_ITEMS"),
    int(inference_cfg.get("target_total_inference_items", 0) or 0),
)
inference_cfg["eval_batch_size"] = _env_int(
    ("CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE", "CODET5_EVAL_BATCH_SIZE"),
    int(inference_cfg.get("eval_batch_size", 100) or 100),
)
