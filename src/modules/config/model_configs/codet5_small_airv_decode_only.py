from __future__ import annotations

import copy
import importlib
import os

from . import codet5_small as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = os.environ.get("CODET5_SMALL_MODEL_PATH", _base_module.MODEL_PATH)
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


general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["ttt_enabled"] = False
general_cfg["use_notebook_runner"] = False

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["deduplicate_ttt_keys"] = True
training_cfg["self_ensemble_count"] = _env_int("SE", int(training_cfg.get("self_ensemble_count", 1) or 1))
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = 0
training_cfg.setdefault("self_ttt", {})["enabled"] = False

# Keep decode-only comparisons on the same ordinary CE / no-NextLat family as
# the TTT scaling runs. These are mostly inert with TTT disabled, but recording
# them avoids ambiguity in implicit-grid reports.
training_cfg["loss_variant"] = "standard"
training_cfg["label_smoothing"] = 0.0
training_cfg["focal_dice_weight"] = 0.0
training_cfg["focal_gamma_scaling_enabled"] = False

nextlat_cfg = training_cfg.setdefault("nextlat", {})
nextlat_cfg["enabled"] = False
nextlat_cfg["lambda_h"] = 0.0
nextlat_cfg["use_kl"] = False
nextlat_cfg["lambda_kl"] = 0.0

inference_items = _env_int_list(
    "CODET5_AIRV_DECODE_INFERENCE_ITEMS",
    os.environ.get("TEST_MODE_INFERENCE_ITEMS", "30000"),
)
# Inference item count 0 means zero-shot decode (AIRV off). Zip the flags so
# implicit-grid rows report the intended decode mode instead of "AIRV on, 0 items".
general_cfg["airv_enabled"] = [items > 0 for items in inference_items]

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = inference_items
inference_cfg["eval_batch_size"] = _env_int(
    "CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE",
    _env_int("CODET5_EVAL_BATCH_SIZE", int(inference_cfg.get("eval_batch_size", 100) or 100)),
)

consensus_cfg = inference_cfg.setdefault("consensus_synthesis", {})
consensus_cfg["enabled"] = _env_bool("SIDECARRANK_AIRV_ENABLED", True)
consensus_cfg["policy"] = os.environ.get("SIDECARRANK_POLICY", "sidecarrank_airv")
consensus_cfg["sidecarrank_filter"] = os.environ.get("SIDECARRANK_FILTER", "symbolic")
consensus_cfg["sidecarrank_mode"] = os.environ.get("SIDECARRANK_MODE", "symbolic_vote")
consensus_cfg["sidecarrank_top_similarity_k"] = _env_int("SIDECARRANK_TOP_SIMILARITY_K", 16)
consensus_cfg["sidecarrank_feature_limit"] = _env_int("SIDECARRANK_FEATURE_LIMIT", 0)

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "CodeT5-small decode-only SidecarRank-AIRV grid. TTT is disabled so "
        "CODET5_SMALL_MODEL_PATH should point at either the base model or a "
        "preserved fine-tuned checkpoint. Rows with 0 inference items use "
        "zero-shot decode (AIRV disabled)."
    )

if len(inference_items) > 1 or len({items > 0 for items in inference_items}) > 1:
    MODEL_CONFIG["_grid_zip_groups"] = [
        [
            "general.airv_enabled",
            "inference.target_total_inference_items",
        ]
    ]
