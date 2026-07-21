from __future__ import annotations

import copy
import importlib
import os

from . import t5gemma2_1b_numericchars_nvarc as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = os.environ.get("T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH", _base_module.MODEL_PATH)
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


def _env_int_list(name: str, default: str) -> list[int]:
    values: list[int] = []
    for part in str(os.environ.get(name, default)).split(","):
        text = part.strip()
        if text:
            values.append(int(text))
    return values


def _env_raw(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _mode_specific_raw(public_name: str, private_name: str, generic_names: list[str], default: str) -> tuple[str, str]:
    test_mode = bool(getattr(_base_module.env_mod, "TEST_MODE", False))
    mode_name = "public" if test_mode else "private"
    mode_raw = _env_raw(public_name if test_mode else private_name)
    if mode_raw is not None:
        return mode_raw, mode_name
    for name in generic_names:
        generic_raw = _env_raw(name)
        if generic_raw is not None:
            return generic_raw, f"generic:{name}"
    return default, "default"


def _parse_int_list(raw: str) -> list[int]:
    values: list[int] = []
    for part in str(raw).split(","):
        text = part.strip()
        if text:
            values.append(int(text))
    return values


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


ttt_items_raw, ttt_items_source = _mode_specific_raw(
    "T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP",
    "T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP",
    ["T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP", "T5GEMMA2_1B_GRID_TTT_ITEMS"],
    "0,100,500,1000",
)
ttt_items = _parse_int_list(ttt_items_raw)

inference_items_per_test_item_raw, inference_items_per_test_item_source = _mode_specific_raw(
    "T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM",
    "T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM",
    ["T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM"],
    "",
)
inference_items_per_test_item = (
    _parse_int_list(inference_items_per_test_item_raw) if inference_items_per_test_item_raw else []
)

inference_items_raw, inference_items_source = _mode_specific_raw(
    "T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS",
    "T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS",
    ["T5GEMMA2_1B_GRID_INFERENCE_ITEMS"],
    "0,25,50,100",
)
inference_items = _parse_int_list(inference_items_raw)
use_per_test_item_inference = bool(inference_items_per_test_item)
active_inference_grid = inference_items_per_test_item if use_per_test_item_inference else inference_items
active_airv_grid = [items > 0 for items in active_inference_grid]

general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["ttt_enabled"] = True
general_cfg["use_notebook_runner"] = False
general_cfg["airv_enabled"] = active_airv_grid if len(active_airv_grid) > 1 else bool(active_airv_grid[0])
general_cfg["max_input_length"] = _env_int("T5GEMMA2_1B_MAX_INPUT_LENGTH", 2048)
general_cfg["max_target_length"] = _env_int("T5GEMMA2_1B_MAX_TARGET_LENGTH", 1024)
general_cfg["max_generation_length"] = _env_int("T5GEMMA2_1B_MAX_GENERATION_LENGTH", 1024)
general_cfg["left_truncation"] = _env_bool("T5GEMMA2_1B_LEFT_TRUNCATION", True)
general_cfg["safe_uniform_crop"] = {
    "enabled": _env_bool("T5GEMMA2_1B_SAFE_UNIFORM_CROP", _env_bool("ARC_SAFE_UNIFORM_CROP", False)),
    "border_only": _env_bool(
        "T5GEMMA2_1B_SAFE_UNIFORM_CROP_BORDER_ONLY",
        _env_bool("ARC_SAFE_UNIFORM_CROP_BORDER_ONLY", False),
    ),
}

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["task_group_size"] = _env_int("T5GEMMA2_1B_TASK_GROUP_SIZE", 0)
training_cfg["group_itemized_test_items"] = _env_bool("T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS", True)
training_cfg["target_total_ttt_items"] = ttt_items
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["max_support_pairs"] = _env_int(
    "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS",
    int(training_cfg.get("max_support_pairs", -1) or -1),
)
training_cfg["support_pair_mode"] = os.environ.get(
    "T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE",
    str(training_cfg.get("support_pair_mode", "original") or "original"),
)
training_cfg["ttt_grouped_batching"] = _env_bool(
    "T5GEMMA2_1B_GROUP_TTT_BATCHES",
    bool(training_cfg.get("ttt_grouped_batching", False)),
)
training_cfg["ttt_group_chunks_adjacent"] = _env_bool(
    "T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT",
    bool(training_cfg.get("ttt_group_chunks_adjacent", False)),
)
training_cfg["self_ensemble_count"] = _env_int("SE", int(training_cfg.get("self_ensemble_count", 1) or 1))
training_cfg["grouped_self_ensemble_per_group"] = _env_bool(
    "T5GEMMA2_1B_GROUPED_SELF_ENSEMBLE_PER_GROUP",
    bool(training_cfg.get("grouped_self_ensemble_per_group", False)),
)
training_cfg["train_batch_size"] = _env_int("T5GEMMA2_1B_TRAIN_BATCH_SIZE", int(training_cfg.get("train_batch_size", 2) or 2))
training_cfg["per_device_train_batch_size"] = training_cfg["train_batch_size"]
training_cfg["gradient_accumulation_steps"] = _env_int("T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS", 1)
training_cfg["gradient_checkpointing"] = _env_bool("T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING", False)
training_cfg["num_train_epochs"] = _env_int("T5GEMMA2_1B_GRID_TRAIN_EPOCHS", 1)
training_cfg.setdefault("self_ttt", {})["enabled"] = False

# These grid runs evaluate an already-pretrained checkpoint. Keep the
# pretraining hook disabled so every row starts from the same model path.
training_cfg["pretrain_dir"] = None
training_cfg["pretrain_file"] = None
training_cfg["pretraining_examples"] = 0
training_cfg["pretraining_steps"] = 0
training_cfg["require_pretraining_success"] = False
training_cfg["hf_pretraining"] = {"enabled": False}

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
if use_per_test_item_inference:
    inference_cfg["target_total_inference_items"] = 0
    inference_cfg["target_inference_items_per_test_item"] = (
        inference_items_per_test_item
        if len(inference_items_per_test_item) > 1
        else int(inference_items_per_test_item[0])
    )
else:
    inference_cfg.pop("target_inference_items_per_test_item", None)
    inference_cfg["target_total_inference_items"] = (
        inference_items if len(inference_items) > 1 else int(inference_items[0])
    )
inference_cfg["max_support_pairs"] = _env_int(
    "T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS",
    int(inference_cfg.get("max_support_pairs", -1) or -1),
)
inference_cfg["support_pair_mode"] = os.environ.get(
    "T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE",
    str(inference_cfg.get("support_pair_mode", training_cfg.get("support_pair_mode", "original")) or "original"),
)
inference_cfg["match_ttt_augmentations"] = _env_bool(
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS",
    bool(inference_cfg.get("match_ttt_augmentations", False)),
)
inference_cfg["match_ttt_augmentations_fallback"] = os.environ.get(
    "T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK",
    str(inference_cfg.get("match_ttt_augmentations_fallback", "none") or "none"),
)
inference_cfg["eval_batch_size"] = _env_int(
    "T5GEMMA2_1B_EVAL_BATCH_SIZE",
    int(inference_cfg.get("eval_batch_size", 25) or 25),
)
inference_cfg["use_dynamic_batching"] = _env_bool("T5GEMMA2_1B_USE_DYNAMIC_BATCHING", False)
inference_cfg["max_tokens_per_batch"] = _env_int("T5GEMMA2_1B_MAX_TOKENS_PER_BATCH", 120_000)
inference_cfg["dynamic_max_batch_size"] = _env_int("T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE", 128)
inference_cfg["generation_use_cache"] = _env_bool("T5GEMMA2_1B_GENERATION_USE_CACHE", True)

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    inference_note = (
        "inference item counts are per test item"
        if use_per_test_item_inference
        else "inference item counts are total per run/group"
    )
    notes.append(
        "T5Gemma2 1B numericchars ARC 1.5 10-task TTT/AIRV scaling grid. "
        f"TTT item counts are per run/group ({ttt_items_source}); {inference_note} "
        f"({inference_items_per_test_item_source if use_per_test_item_inference else inference_items_source}). "
        "Inference item count 0 is zipped with AIRV disabled, yielding ordinary zero-shot/TTT decode."
    )

if use_per_test_item_inference and len(inference_items_per_test_item) > 1:
    MODEL_CONFIG["_grid_zip_groups"] = [
        [
            "general.airv_enabled",
            "inference.target_inference_items_per_test_item",
        ]
    ]
elif not use_per_test_item_inference and len(inference_items) > 1:
    MODEL_CONFIG["_grid_zip_groups"] = [
        [
            "general.airv_enabled",
            "inference.target_total_inference_items",
        ]
    ]
