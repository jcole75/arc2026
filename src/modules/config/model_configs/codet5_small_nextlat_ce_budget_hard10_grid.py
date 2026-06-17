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


# Zipped recipes, not a cross product. Each TTT budget gets a plain CE row and
# a CE+NextLat row using the best low-impact lambda from the previous CE sweep.
ttt_items = [
    2000,
    2000,
    5000,
    5000,
    10000,
    10000,
    20000,
    20000,
]
enabled = [
    False,
    True,
    False,
    True,
    False,
    True,
    False,
    True,
]
lambda_h = [
    0.0,
    0.05,
    0.0,
    0.05,
    0.0,
    0.05,
    0.0,
    0.05,
]

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["self_ensemble_count"] = _env_int("SE", int(training_cfg.get("self_ensemble_count", 1) or 1))
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = ttt_items
training_cfg["num_train_epochs"] = _env_int("CODET5_AIRV_GIOTTO_TRAIN_EPOCHS", 1)
training_cfg.setdefault("self_ttt", {})["enabled"] = _env_bool("CODET5_SELF_TTT_ENABLED", False)

# Force ordinary cross-entropy. The inherited CodeT5-small config uses focal.
training_cfg["loss_variant"] = "standard"
training_cfg["label_smoothing"] = 0.0
training_cfg["focal_dice_weight"] = 0.0
training_cfg["focal_gamma_scaling_enabled"] = False

nextlat_cfg = training_cfg.setdefault("nextlat", {})
nextlat_cfg["enabled"] = enabled
nextlat_cfg["horizon"] = 1
nextlat_cfg["lambda_h"] = lambda_h
nextlat_cfg["use_kl"] = False
nextlat_cfg["lambda_kl"] = 0.0
nextlat_cfg["kl_temperature"] = 1.0
nextlat_cfg["mlp_hidden_mult"] = 1.0
nextlat_cfg["dropout"] = 0.0

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int(
    "CODET5_NEXTLAT_GRID_INFERENCE_ITEMS",
    _env_int("TEST_MODE_INFERENCE_ITEMS", 3000),
)
inference_cfg["eval_batch_size"] = _env_int(
    "CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE",
    _env_int("CODET5_EVAL_BATCH_SIZE", int(inference_cfg.get("eval_batch_size", 100) or 100)),
)

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "CodeT5-small NextLat hard10 CE budget grid: standard CE and CE+NextLat "
        "lambda_h=0.05 at 2k, 5k, 10k, and 20k TTT budgets."
    )

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.target_total_ttt_items",
        "training.nextlat.enabled",
        "training.nextlat.lambda_h",
    ]
]
