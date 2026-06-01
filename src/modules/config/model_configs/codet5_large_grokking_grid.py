from __future__ import annotations

import copy
import importlib
import os

from . import codet5_large as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int_list(name: str, default: list[int]) -> list[int]:
    raw = os.environ.get(name)
    if not raw:
        return default
    values: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError:
            raise ValueError(f"{name} contains a non-integer value: {part!r}") from None
    return values or default


general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["prompt_format"] = os.environ.get("CODET5_PROMPT_FORMAT", "legacy")
general_cfg["use_notebook_runner"] = False
general_cfg["max_target_length"] = _env_int("CODET5_GROKKING_MAX_TARGET_LENGTH", 1000)
general_cfg["max_generation_length"] = _env_int("CODET5_GROKKING_MAX_GENERATION_LENGTH", 1000)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["self_ensemble_count"] = 1
training_cfg["task_group_size"] = _env_int("GROUP_SIZE", 1)
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["target_total_ttt_items"] = _env_int_list(
    "CODET5_GROKKING_TTT_ITEMS",
    [20000, 6667, 2000],
)
training_cfg["num_train_epochs"] = _env_int_list("CODET5_GROKKING_EPOCHS", [1, 3, 10])
training_cfg["force_single_char_targets"] = False
training_cfg["max_support_pairs"] = None
training_cfg.setdefault("self_ttt", {})["enabled"] = False

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int(
    "CODET5_GROKKING_INFERENCE_ITEMS",
    _env_int("TEST_MODE_INFERENCE_ITEMS", 5000),
)
inference_cfg["max_generation_length"] = general_cfg["max_generation_length"]
inference_cfg["force_single_char_decoding"] = False
inference_cfg["generation_mode"] = "standard"

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "CodeT5-large grokking grid: paired distinct augmented TTT item count "
        "and repeated TTT epochs, with standard output tokenization."
    )

if _env_bool("CODET5_GROKKING_ZIP_GRID", False):
    MODEL_CONFIG["_grid_zip_groups"] = [
        [
            "training.target_total_ttt_items",
            "training.num_train_epochs",
        ]
    ]
    if isinstance(notes, list):
        notes.append("CODET5_GROKKING_ZIP_GRID enabled: paired TTT item counts with epoch counts.")
