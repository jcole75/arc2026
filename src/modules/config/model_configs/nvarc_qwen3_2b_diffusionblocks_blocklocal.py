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


def _parse_bool_grid(raw: str | None, default: str = "on") -> list[bool]:
    aliases = {
        "on": True,
        "true": True,
        "1": True,
        "enabled": True,
        "blocklocal": True,
        "block_local": True,
        "off": False,
        "false": False,
        "0": False,
        "disabled": False,
        "baseline": False,
        "full": False,
    }
    values: list[bool] = []
    for part in str(raw or default).replace(";", ",").split(","):
        key = part.strip().lower()
        if key in aliases:
            values.append(aliases[key])
    return values or [True]


def _parse_block_index(value: str | int | None, default: int = -1) -> int:
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"last", "tail", "-1"}:
        return -1
    if text in {"first", "head"}:
        return 0
    try:
        return int(text)
    except Exception:
        return default


def _parse_block_grid(raw: str | None, count: int) -> list[int]:
    parts = [part.strip() for part in str(raw or "last").replace(";", ",").split(",") if part.strip()]
    if not parts:
        parts = ["last"]
    values = [_parse_block_index(part, -1) for part in parts]
    if len(values) == 1 and count > 1:
        values = values * count
    return values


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
    fallback = aliases["step12600"]
    return str(fallback)


MODEL_PATH = _resolve_model_path()
DEFAULT_ACTIVE = False
MODEL_CONFIG = copy.deepcopy(base.MODEL_CONFIG)

general_cfg = MODEL_CONFIG.setdefault("general", {})
general_cfg["model_variant"] = f"qwen3_2b_dblocks_blocklocal:{Path(MODEL_PATH).name}"
general_cfg["use_notebook_runner"] = True
general_cfg["ttt_enabled"] = True
general_cfg["enable_embed_lora"] = _env_bool("NVARC_DBLOCK_LOCAL_INCLUDE_EMBED", False)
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
general_cfg["left_truncation"] = _env_bool("NVARC_LEFT_TRUNCATION", False)

training_cfg = MODEL_CONFIG.setdefault("training", {})
training_cfg["loss_variant"] = "standard"
training_cfg["label_smoothing"] = 0.0
training_cfg["learning_rate"] = _env_float("NVARC_LEARNING_RATE", float(training_cfg.get("learning_rate", 5e-6) or 5e-6))
training_cfg["num_train_epochs"] = _env_int("NVARC_TTT_NUM_TRAIN_EPOCHS", int(training_cfg.get("num_train_epochs", 1) or 1))
training_cfg["gradient_checkpointing"] = _env_bool(
    "NVARC_USE_GRADIENT_CHECKPOINTING",
    bool(training_cfg.get("gradient_checkpointing", False)),
)
training_cfg["nvarc_notebook_train_augs"] = _env_int("NVARC_TRAIN_AUGS", 12)
training_cfg["train_batch_size"] = _env_int("NVARC_TRAIN_BATCH_SIZE", 1)
training_cfg["per_device_train_batch_size"] = int(training_cfg["train_batch_size"])
training_cfg["task_group_size"] = None
training_cfg["target_total_ttt_items"] = _env_int(
    "NVARC_DIFFUSIONBLOCKS_TTT_ITEMS",
    _env_int("TEST_MODE_TTT_ITEMS", 96),
)
training_cfg.setdefault("lora", {})["r"] = _env_int("NVARC_LORA_R", int(training_cfg.get("lora", {}).get("r", 64) or 64))
training_cfg.setdefault("lora", {})["alpha"] = _env_float(
    "NVARC_LORA_ALPHA",
    float(training_cfg.get("lora", {}).get("alpha", 128) or 128),
)

enabled_grid = _parse_bool_grid(os.environ.get("NVARC_DBLOCK_LOCAL_GRID"), "on")
block_grid = _parse_block_grid(os.environ.get("NVARC_DBLOCK_LOCAL_BLOCK_GRID"), len(enabled_grid))
if len(block_grid) != len(enabled_grid):
    block_grid = block_grid[:1] * len(enabled_grid)

num_blocks = _env_int("NVARC_DIFFUSIONBLOCKS_NUM_BLOCKS", _env_int("NVARC_DBLOCK_LOCAL_NUM_BLOCKS", 4))
aux_lambda = _env_float("NVARC_DBLOCK_LOCAL_AUX_LAMBDA", 0.0)
dblocks_cfg = training_cfg.setdefault("diffusionblocks", {})
dblocks_cfg["mode"] = "block_local_lora"
dblocks_cfg["enabled"] = aux_lambda != 0.0
dblocks_cfg["lambda_ce"] = aux_lambda
dblocks_cfg["num_blocks"] = num_blocks
dblocks_cfg["gamma"] = _env_float("NVARC_DIFFUSIONBLOCKS_GAMMA", 0.1)
dblocks_cfg["sigma_min"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_MIN", 0.002)
dblocks_cfg["sigma_max"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_MAX", 80.0)
dblocks_cfg["p_mean"] = _env_float("NVARC_DIFFUSIONBLOCKS_P_MEAN", -1.2)
dblocks_cfg["p_std"] = _env_float("NVARC_DIFFUSIONBLOCKS_P_STD", 1.2)
dblocks_cfg["sigma_data"] = _env_float("NVARC_DIFFUSIONBLOCKS_SIGMA_DATA", 0.5)
dblocks_cfg["hidden_mult"] = _env_float("NVARC_DIFFUSIONBLOCKS_HIDDEN_MULT", 1.0)
dblocks_cfg["dropout"] = _env_float("NVARC_DIFFUSIONBLOCKS_DROPOUT", 0.0)
dblocks_cfg["weight_clip"] = _env_float("NVARC_DIFFUSIONBLOCKS_WEIGHT_CLIP", 100.0)
dblocks_cfg["block_local"] = {
    "enabled": enabled_grid,
    "num_blocks": num_blocks,
    "block_index": block_grid,
    "include_embeddings": _env_bool("NVARC_DBLOCK_LOCAL_INCLUDE_EMBED", False),
    "include_lm_head": _env_bool("NVARC_DBLOCK_LOCAL_INCLUDE_LM_HEAD", False),
    "freeze_non_block_lora": True,
}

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
        "NVARC Qwen3 2B DiffusionBlocks block-local LoRA setup. This is the "
        "true memory-saving branch for the current HF/Unsloth path: train only "
        f"one LoRA block group out of {num_blocks}, default block_grid={block_grid}, "
        f"embed_lora={dblocks_cfg['block_local']['include_embeddings']}, "
        f"lm_head_lora={dblocks_cfg['block_local']['include_lm_head']}, "
        f"checkpoint={MODEL_PATH}. The auxiliary DB CE loss is disabled unless "
        "NVARC_DBLOCK_LOCAL_AUX_LAMBDA is nonzero."
    )

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "training.diffusionblocks.block_local.enabled",
        "training.diffusionblocks.block_local.block_index",
    ]
]
