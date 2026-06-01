from __future__ import annotations

import copy
import importlib
import os

from . import codet5_small as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["prompt_format"] = os.environ.get("CODET5_PROMPT_FORMAT", "legacy")
general_cfg["use_notebook_runner"] = False
general_cfg["max_target_length"] = _env_int("CODET5_SINGLE_CHAR_MAX_TARGET_LENGTH", 1000)
general_cfg["max_generation_length"] = _env_int("CODET5_SINGLE_CHAR_MAX_GENERATION_LENGTH", 1000)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["self_ensemble_count"] = 1
training_cfg["task_group_size"] = _env_int("GROUP_SIZE", 1)
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["target_total_ttt_items"] = _env_int("TEST_MODE_TTT_ITEMS", training_cfg.get("target_total_ttt_items", 0))
training_cfg["num_train_epochs"] = _env_int(
    "CODET5_SINGLE_CHAR_EPOCHS",
    int(training_cfg.get("num_train_epochs", 1) or 1),
)
training_cfg["force_single_char_targets"] = [False, True]
training_cfg["max_support_pairs"] = None
self_ttt_cfg = training_cfg.setdefault("self_ttt", {})
self_ttt_cfg["enabled"] = False

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int(
    "TEST_MODE_INFERENCE_ITEMS",
    inference_cfg.get("target_total_inference_items", 0),
)
inference_cfg["max_generation_length"] = general_cfg["max_generation_length"]
inference_cfg["force_single_char_decoding"] = [False, True]
inference_cfg["single_char_allowed_chars"] = os.environ.get("CODET5_SINGLE_CHAR_ALLOWED_CHARS", "0123456789 .\\n")
inference_cfg["single_char_min_new_tokens"] = _env_int("CODET5_SINGLE_CHAR_MIN_NEW_TOKENS", 4)
inference_cfg["generation_mode"] = "standard"

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.force_single_char_targets",
        "inference.force_single_char_decoding",
    ]
]
