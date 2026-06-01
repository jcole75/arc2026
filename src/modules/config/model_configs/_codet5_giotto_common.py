from __future__ import annotations

import os
from typing import Any

from .. import env as env_mod


def _env_lookup(name: str) -> Any:
    env_map = getattr(env_mod, "_ENV", {}) if hasattr(env_mod, "_ENV") else {}
    return os.environ.get(name, env_map.get(name))


def _first_env(names: tuple[str, ...]) -> Any:
    for name in names:
        raw = _env_lookup(name)
        if raw is not None and str(raw).strip() != "":
            return raw
    return None


def _env_bool(names: str | tuple[str, ...], default: bool) -> bool:
    raw = _first_env((names,) if isinstance(names, str) else names)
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
    raw = _first_env((names,) if isinstance(names, str) else names)
    try:
        return int(raw) if raw is not None else int(default)
    except Exception:
        return int(default)


def _env_str_list(names: str | tuple[str, ...], default: list[str]) -> list[str]:
    raw = _first_env((names,) if isinstance(names, str) else names)
    if raw is None:
        return list(default)
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
        return parts or list(default)
    if isinstance(raw, (list, tuple, set)):
        parts = [str(part).strip() for part in raw if str(part).strip()]
        return parts or list(default)
    text = str(raw).strip()
    return [text] if text else list(default)


def resolve_hf_or_kaggle_path(env_name: str, kaggle_path: str, hf_path: str) -> str:
    explicit = _env_lookup(env_name)
    if explicit:
        return str(explicit).strip()
    if os.path.exists(kaggle_path):
        return kaggle_path
    return hf_path


def apply_codet5_giotto_profile(model_config: dict[str, Any], *, model_label: str) -> dict[str, Any]:
    general_cfg = model_config.setdefault("general", {})
    general_cfg["prompt_format"] = "legacy"
    general_cfg["use_notebook_runner"] = False
    general_cfg["max_input_length"] = _env_int(
        ("CODET5_GIOTTO_MAX_INPUT_LENGTH", "GIOTTO_MAX_INPUT_LENGTH"),
        int(general_cfg.get("max_input_length", 4096) or 4096),
    )
    general_cfg["max_target_length"] = _env_int(
        ("CODET5_GIOTTO_MAX_TARGET_LENGTH", "GIOTTO_MAX_TARGET_LENGTH"),
        int(general_cfg.get("max_target_length", 1000) or 1000),
    )
    general_cfg["max_generation_length"] = _env_int(
        ("CODET5_GIOTTO_MAX_GENERATION_LENGTH", "GIOTTO_MAX_GENERATION_LENGTH"),
        int(general_cfg.get("max_generation_length", general_cfg["max_target_length"]) or general_cfg["max_target_length"]),
    )
    notes = general_cfg.setdefault("notes", [])
    if isinstance(notes, list):
        notes.append(
            f"{model_label} Giotto profile: use Giotto view/candidate/rerank pipeline "
            "with CodeT5 legacy prompt and output serialization."
        )

    training_cfg = model_config.setdefault("training", {})
    training_cfg["self_ensemble_count"] = 1
    training_cfg["task_group_size"] = 1
    training_cfg["model_averaging"] = False
    training_cfg["deduplicate_ttt_keys"] = _env_bool(
        ("CODET5_GIOTTO_DEDUPLICATE_TTT_KEYS", "GIOTTO_DEDUPLICATE_TTT_KEYS"),
        True,
    )
    training_cfg["num_train_epochs"] = _env_int(
        ("CODET5_GIOTTO_TRAIN_EPOCHS", "GIOTTO_TRAIN_EPOCHS"),
        int(training_cfg.get("num_train_epochs", 1) or 1),
    )
    training_cfg["gradient_accumulation_steps"] = _env_int(
        ("CODET5_GIOTTO_GRADIENT_ACCUMULATION_STEPS", "GIOTTO_GRADIENT_ACCUMULATION_STEPS"),
        int(training_cfg.get("gradient_accumulation_steps", 1) or 1),
    )
    training_cfg["gradient_checkpointing"] = _env_bool(
        ("CODET5_GIOTTO_USE_GRADIENT_CHECKPOINTING", "GIOTTO_USE_GRADIENT_CHECKPOINTING"),
        bool(training_cfg.get("gradient_checkpointing", False)),
    )
    training_cfg["use_bf16"] = _env_bool(
        ("CODET5_GIOTTO_USE_BF16", "GIOTTO_USE_BF16"),
        bool(training_cfg.get("use_bf16", True)),
    )
    training_cfg["use_fp16"] = _env_bool(
        ("CODET5_GIOTTO_USE_FP16", "GIOTTO_USE_FP16"),
        bool(training_cfg.get("use_fp16", False)),
    )
    training_cfg["train_batch_size"] = _env_int(
        ("CODET5_GIOTTO_TRAIN_BATCH_SIZE", "GIOTTO_TRAIN_BATCH_SIZE"),
        int(training_cfg.get("train_batch_size", 1) or 1),
    )
    training_cfg.setdefault("self_ttt", {})["enabled"] = False

    inference_cfg = model_config.setdefault("inference", {})
    beam_size = _env_int(("CODET5_GIOTTO_GENERATION_BEAM_SIZE", "GIOTTO_GENERATION_BEAM_SIZE"), 5)
    inference_cfg["eval_batch_size"] = _env_int(
        ("CODET5_GIOTTO_EVAL_BATCH_SIZE", "GIOTTO_EVAL_BATCH_SIZE"),
        int(inference_cfg.get("eval_batch_size", 1) or 1),
    )
    inference_cfg["num_beams"] = beam_size
    inference_cfg["num_return_sequences"] = beam_size
    inference_cfg["max_generation_length"] = general_cfg["max_generation_length"]
    inference_cfg["generation_mode"] = "standard"
    inference_cfg["force_single_char_decoding"] = False
    inference_cfg["use_mixed_precision_inference"] = _env_bool(
        ("CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE", "GIOTTO_USE_MIXED_PRECISION_INFERENCE"),
        bool(training_cfg.get("use_bf16") or training_cfg.get("use_fp16")),
    )

    scoring_limit = _env_int(("CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT", "GIOTTO_SCORING_CANDIDATE_LIMIT"), 16)
    candidate_pool_top_k = _env_int(
        ("CODET5_GIOTTO_CANDIDATE_POOL_TOP_K", "GIOTTO_CANDIDATE_POOL_TOP_K"),
        scoring_limit,
    )
    max_support_pairs = _env_int(("CODET5_GIOTTO_MAX_SUPPORT_PAIRS", "GIOTTO_MAX_SUPPORT_PAIRS"), 0)

    giotto_cfg = inference_cfg.setdefault("giotto", {})
    giotto_cfg.update(
        {
            "enabled": True,
            "serialization_format": "legacy",
            "force_single_worker": _env_bool(
                ("CODET5_GIOTTO_FORCE_SINGLE_WORKER", "GIOTTO_FORCE_SINGLE_WORKER"),
                True,
            ),
            "disable_task_sharding": _env_bool(
                ("CODET5_GIOTTO_DISABLE_TASK_SHARDING", "GIOTTO_DISABLE_TASK_SHARDING"),
                True,
            ),
            "worker_processes": _env_int(("CODET5_GIOTTO_NUM_PROCS", "GIOTTO_NUM_PROCS"), 0),
            "group_all_tasks": _env_bool(("CODET5_GIOTTO_GROUP_ALL_TASKS", "GIOTTO_GROUP_ALL_TASKS"), False),
            "return_top_k": _env_int(("CODET5_GIOTTO_RETURN_TOP_K", "GIOTTO_RETURN_TOP_K"), 2),
            "candidate_pool_top_k": candidate_pool_top_k,
            "oom_retries": _env_int(("CODET5_GIOTTO_OOM_RETRIES", "GIOTTO_OOM_RETRIES"), 2),
            "filtering_fallback_enabled": _env_bool(
                ("CODET5_GIOTTO_FILTERING_FALLBACK_ENABLED", "GIOTTO_FILTERING_FALLBACK_ENABLED"),
                True,
            ),
            "ttt_train_epochs": training_cfg["num_train_epochs"],
        }
    )

    giotto_cfg["generation"] = {
        "num_views": _env_int(("CODET5_GIOTTO_GENERATION_NUM_VIEWS", "GIOTTO_GENERATION_NUM_VIEWS"), 16),
        "beam_size": beam_size,
        "traversal": "row_by_row",
        "max_support_pairs": _env_int(
            ("CODET5_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS", "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS"),
            max_support_pairs,
        ),
    }
    giotto_cfg["ttt"] = {
        "skip_task_ttt": _env_bool(
            ("CODET5_GIOTTO_SKIP_TASK_TTT", "CODET5_GIOTTO_DECODE_ONLY", "GIOTTO_SKIP_TASK_TTT", "GIOTTO_DECODE_ONLY"),
            False,
        ),
        "use_all_d4": _env_bool(("CODET5_GIOTTO_TTT_USE_ALL_D4", "GIOTTO_TTT_USE_ALL_D4"), True),
        "color_permutations": _env_int(
            ("CODET5_GIOTTO_TTT_COLOR_PERMUTATIONS", "GIOTTO_TTT_COLOR_PERMUTATIONS"),
            3,
        ),
        "demo_reorders": _env_int(("CODET5_GIOTTO_TTT_DEMO_REORDERS", "GIOTTO_TTT_DEMO_REORDERS"), 3),
        "traversals": _env_str_list(("CODET5_GIOTTO_TTT_TRAVERSALS", "GIOTTO_TTT_TRAVERSALS"), ["row_by_row"]),
        "max_items": _env_int(("CODET5_GIOTTO_TTT_MAX_ITEMS", "GIOTTO_TTT_MAX_ITEMS"), 0),
        "max_support_pairs": _env_int(
            ("CODET5_GIOTTO_TTT_MAX_SUPPORT_PAIRS", "GIOTTO_TTT_MAX_SUPPORT_PAIRS"),
            max_support_pairs,
        ),
    }
    giotto_cfg["scoring"] = {
        "use_d4": _env_bool(("CODET5_GIOTTO_SCORING_USE_D4", "GIOTTO_SCORING_USE_D4"), False),
        "traversals": _env_str_list(
            ("CODET5_GIOTTO_SCORING_TRAVERSALS", "GIOTTO_SCORING_TRAVERSALS"),
            ["row_by_row"],
        ),
        "candidate_limit": scoring_limit,
    }
    return model_config
