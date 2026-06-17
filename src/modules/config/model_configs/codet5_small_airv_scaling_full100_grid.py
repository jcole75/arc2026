from __future__ import annotations

import copy
import importlib
import os

from . import codet5_small_airv_giotto_decode as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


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


def _env_int_list(name: str, default: str) -> list[int]:
    raw = os.environ.get(name, default)
    values: list[int] = []
    for part in str(raw).split(","):
        text = part.strip()
        if text:
            values.append(int(text))
    return values


ttt_items = _env_int_list("CODET5_AIRV_SCALING_TTT_ITEMS", "50000,100000,200000,200000")
inference_items = _env_int_list("CODET5_AIRV_SCALING_INFERENCE_ITEMS", "30000,30000,10000,60000")
if len(ttt_items) != len(inference_items):
    raise ValueError(
        "CODET5_AIRV_SCALING_TTT_ITEMS and CODET5_AIRV_SCALING_INFERENCE_ITEMS "
        f"must have the same length, got {len(ttt_items)} and {len(inference_items)}"
    )

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["self_ensemble_count"] = _env_int("SE", int(training_cfg.get("self_ensemble_count", 1) or 1))
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = ttt_items
training_cfg["num_train_epochs"] = _env_int("CODET5_AIRV_GIOTTO_TRAIN_EPOCHS", 1)
training_cfg.setdefault("self_ttt", {})["enabled"] = _env_bool("CODET5_SELF_TTT_ENABLED", False)

# Keep this scaling grid on ordinary CE. NextLat and focal loss are separate variables.
training_cfg["loss_variant"] = "standard"
training_cfg["label_smoothing"] = 0.0
training_cfg["focal_dice_weight"] = 0.0
training_cfg["focal_gamma_scaling_enabled"] = False

nextlat_cfg = training_cfg.setdefault("nextlat", {})
nextlat_cfg["enabled"] = False
nextlat_cfg["lambda_h"] = 0.0
nextlat_cfg["use_kl"] = False
nextlat_cfg["lambda_kl"] = 0.0

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = inference_items
inference_cfg["eval_batch_size"] = _env_int(
    "CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE",
    _env_int("CODET5_EVAL_BATCH_SIZE", int(inference_cfg.get("eval_batch_size", 100) or 100)),
)

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "CodeT5-small full hard100 CE-only SidecarRank-AIRV scaling grid. "
        f"Rows are zipped TTT/inference item counts: {list(zip(ttt_items, inference_items))}."
    )

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.target_total_ttt_items",
        "inference.target_total_inference_items",
    ]
]
