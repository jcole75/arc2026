from __future__ import annotations

import copy
import os
import re
from pathlib import Path

from . import nvarc_qwen3_2b as base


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


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except Exception:
        return default


def _diffusionblocks_grid(lambda_ce: float) -> tuple[list[bool], list[float]]:
    raw = os.environ.get("NVARC_DIFFUSIONBLOCKS_GRID", "off,on").strip().lower()
    aliases = {
        "on": True,
        "true": True,
        "1": True,
        "enabled": True,
        "db": True,
        "db_on": True,
        "off": False,
        "false": False,
        "0": False,
        "disabled": False,
        "baseline": False,
        "db_off": False,
    }
    enabled: list[bool] = []
    for part in raw.replace(";", ",").split(","):
        key = part.strip()
        if not key:
            continue
        if key not in aliases:
            continue
        enabled.append(aliases[key])
    if not enabled:
        enabled = [False, True]
    return enabled, [lambda_ce if flag else 0.0 for flag in enabled]


def _has_config(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def _latest_2b_export() -> str | None:
    root = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports")
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.glob("qwen3_2b_nemo_rebuilt_step*_hf"):
        match = re.search(r"step(\d+)_hf$", child.name)
        if match and _has_config(child):
            candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    return str(sorted(candidates, key=lambda item: item[0])[-1][1])


def _resolve_model_path() -> str:
    raw = os.environ.get("NVARC_DIFFUSIONBLOCKS_MODEL_PATH", "step12600").strip()
    aliases = {
        "step12600": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step12600_hf",
        "12600": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step12600_hf",
        "nemo_rebuilt_2b_full_sft_step_12600": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step12600_hf",
        "/media/jcole75/8t/1aaa-2026-arc-data/work/checkpoints/nemo_rebuilt_2b_full_sft_step_12600": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step12600_hf",
        "best": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step17800_hf",
        "step17800": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step17800_hf",
        "17800": "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step17800_hf",
        "latest": _latest_2b_export(),
        "newest": _latest_2b_export(),
    }
    candidate = aliases.get(raw.lower(), raw)
    if candidate and _has_config(Path(candidate)):
        return str(Path(candidate))
    if _has_config(Path(base.MODEL_PATH)):
        return str(base.MODEL_PATH)
    fallback = aliases["step17800"]
    return str(fallback)


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False
MODEL_CONFIG = copy.deepcopy(base.MODEL_CONFIG)

general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["model_variant"] = f"qwen3_2b_diffusionblocks:{Path(MODEL_PATH).name}"
general_cfg["use_notebook_runner"] = True
general_cfg["ttt_enabled"] = True
general_cfg["trainable_fp32"] = _env_bool("NVARC_TRAINABLE_FP32", bool(general_cfg.get("trainable_fp32", True)))
general_cfg.setdefault("bitsandbytes", {})["load_in_4bit"] = _env_bool(
    "NVARC_LOAD_IN_4BIT",
    bool(general_cfg.get("bitsandbytes", {}).get("load_in_4bit", False)),
)
general_cfg.setdefault("bitsandbytes", {})["enabled"] = bool(general_cfg["bitsandbytes"]["load_in_4bit"])
general_cfg["max_length"] = _env_int("NVARC_MAX_SEQ_LENGTH", int(general_cfg.get("max_length", 4096) or 4096))
general_cfg["max_generation_length"] = _env_int(
    "NVARC_MAX_GENERATION_LENGTH",
    int(general_cfg.get("max_generation_length", 931) or 931),
)
general_cfg["max_input_length"] = max(256, int(general_cfg["max_length"]) - int(general_cfg["max_generation_length"]))

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["loss_variant"] = "standard"
training_cfg["label_smoothing"] = 0.0
training_cfg["learning_rate"] = _env_float("NVARC_LEARNING_RATE", float(training_cfg.get("learning_rate", 5e-6) or 5e-6))
training_cfg["num_train_epochs"] = _env_int("NVARC_TTT_NUM_TRAIN_EPOCHS", int(training_cfg.get("num_train_epochs", 1) or 1))
training_cfg["gradient_checkpointing"] = _env_bool(
    "NVARC_USE_GRADIENT_CHECKPOINTING",
    bool(training_cfg.get("gradient_checkpointing", False)),
)
training_cfg["nvarc_notebook_train_augs"] = _env_int(
    "NVARC_TRAIN_AUGS",
    12,
)
# Keep all selected tasks in one wrapper group and force the legacy notebook
# worker below. The May step12600 baseline loads the model once, then processes
# each queued notebook key as a singleton TTT/inference group internally.
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = _env_int(
    "NVARC_DIFFUSIONBLOCKS_TTT_ITEMS",
    _env_int("TEST_MODE_TTT_ITEMS", 96),
)

lambda_ce = _env_float("NVARC_DIFFUSIONBLOCKS_LAMBDA_CE", 0.05)
enabled_grid, lambda_grid = _diffusionblocks_grid(lambda_ce)
dblocks_cfg = training_cfg.setdefault("diffusionblocks", {})
dblocks_cfg["enabled"] = enabled_grid
dblocks_cfg["lambda_ce"] = lambda_grid
dblocks_cfg["num_blocks"] = _env_int("NVARC_DIFFUSIONBLOCKS_NUM_BLOCKS", 4)
dblocks_cfg["gamma"] = _env_float("NVARC_DIFFUSIONBLOCKS_GAMMA", 0.1)
dblocks_cfg["sigma_min"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_MIN", 0.002)
dblocks_cfg["sigma_max"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_MAX", 80.0)
dblocks_cfg["p_mean"] = _env_float("NVARC_DIFFUSIONBLOCKS_P_MEAN", -1.2)
dblocks_cfg["p_std"] = _env_float("NVARC_DIFFUSIONBLOCKS_P_STD", 1.2)
dblocks_cfg["sigma_data"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_DATA", 0.5)
dblocks_cfg["hidden_mult"] = _env_float("NVARC_DIFFUSIONBLOCKS_HIDDEN_MULT", 1.0)
dblocks_cfg["dropout"] = _env_float("NVARC_DIFFUSIONBLOCKS_DROPOUT", 0.0)
dblocks_cfg["weight_clip"] = _env_float("NVARC_DIFFUSIONBLOCKS_WEIGHT_CLIP", 100.0)

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["target_total_inference_items"] = _env_int(
    "NVARC_DIFFUSIONBLOCKS_INFERENCE_ITEMS",
    _env_int("TEST_MODE_INFERENCE_ITEMS", 16),
)
inference_cfg["nvarc_notebook_eval_augs"] = _env_int(
    "NVARC_EVAL_AUGS",
    int(inference_cfg.get("nvarc_notebook_eval_augs", 2) or 2),
)
inference_cfg["nvarc_notebook_global_inference_backend"] = os.environ.get(
    "NVARC_NOTEBOOK_GLOBAL_INFERENCE_BACKEND",
    str(inference_cfg.get("nvarc_notebook_global_inference_backend") or "unsloth"),
).strip().lower()
inference_cfg["nvarc_notebook_selection_algorithm"] = os.environ.get(
    "NVARC_NOTEBOOK_SELECTION_ALGORITHM",
    "score_nvarc_scoreagg_tiebreak",
).strip()
inference_cfg["nvarc_notebook_num_processes"] = 1
inference_cfg["nvarc_notebook_force_single_task_worker"] = True

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "NVARC Qwen3 2B DiffusionBlocks-lite experiment. Baseline and auxiliary "
        f"denoising rows share checkpoint {MODEL_PATH}; lambda_ce={lambda_ce}; "
        f"grid={','.join('on' if flag else 'off' for flag in enabled_grid)}; "
        "forced through the legacy May notebook worker with wrapper-side trainer patching."
    )

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.diffusionblocks.enabled",
        "training.diffusionblocks.lambda_ce",
    ]
]
