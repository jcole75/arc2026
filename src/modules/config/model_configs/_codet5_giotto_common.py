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


def _env_float(names: str | tuple[str, ...], default: float) -> float:
    raw = _first_env((names,) if isinstance(names, str) else names)
    try:
        return float(raw) if raw is not None else float(default)
    except Exception:
        return float(default)


def _env_str(names: str | tuple[str, ...], default: str) -> str:
    raw = _first_env((names,) if isinstance(names, str) else names)
    if raw is None:
        return str(default)
    text = str(raw).strip()
    return text if text else str(default)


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
    use_dynamic_batching = _env_bool(
        ("CODET5_GIOTTO_USE_DYNAMIC_BATCHING", "GIOTTO_USE_DYNAMIC_BATCHING"),
        bool(inference_cfg.get("use_dynamic_batching", False)),
    )
    max_tokens_per_batch = _env_int(
        ("CODET5_GIOTTO_MAX_TOKENS_PER_BATCH", "GIOTTO_MAX_TOKENS_PER_BATCH"),
        int(inference_cfg.get("max_tokens_per_batch", 0) or 0),
    )
    dynamic_max_batch_size = _env_int(
        ("CODET5_GIOTTO_MAX_BATCH_SIZE", "GIOTTO_MAX_BATCH_SIZE"),
        int(inference_cfg.get("dynamic_max_batch_size", 0) or 0),
    )
    dynamic_oom_backoff_factor = _env_float(
        ("CODET5_GIOTTO_OOM_BACKOFF_FACTOR", "GIOTTO_OOM_BACKOFF_FACTOR"),
        float(inference_cfg.get("giotto_oom_backoff_factor", inference_cfg.get("oom_backoff_factor", 0.9)) or 0.9),
    )
    inference_cfg["num_beams"] = beam_size
    inference_cfg["num_return_sequences"] = beam_size
    inference_cfg["max_generation_length"] = general_cfg["max_generation_length"]
    inference_cfg["generation_mode"] = "standard"
    inference_cfg["use_dynamic_batching"] = use_dynamic_batching
    inference_cfg["max_tokens_per_batch"] = max_tokens_per_batch
    inference_cfg["dynamic_max_batch_size"] = dynamic_max_batch_size
    inference_cfg["giotto_oom_backoff_factor"] = dynamic_oom_backoff_factor
    inference_cfg["force_single_char_decoding"] = False
    inference_cfg["use_mixed_precision_inference"] = _env_bool(
        ("CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE", "GIOTTO_USE_MIXED_PRECISION_INFERENCE"),
        bool(training_cfg.get("use_bf16") or training_cfg.get("use_fp16")),
    )

    scoring_limit = _env_int(("CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT", "GIOTTO_SCORING_CANDIDATE_LIMIT"), 16)
    scoring_batch_size = _env_int(
        ("CODET5_GIOTTO_SCORING_BATCH_SIZE", "GIOTTO_SCORING_BATCH_SIZE"),
        1,
    )
    scoring_max_tokens_per_batch = _env_int(
        ("CODET5_GIOTTO_SCORING_MAX_TOKENS_PER_BATCH", "GIOTTO_SCORING_MAX_TOKENS_PER_BATCH"),
        0,
    )
    scoring_oom_backoff_factor = _env_float(
        ("CODET5_GIOTTO_SCORING_OOM_BACKOFF_FACTOR", "GIOTTO_SCORING_OOM_BACKOFF_FACTOR"),
        dynamic_oom_backoff_factor,
    )
    candidate_pool_top_k = _env_int(
        ("CODET5_GIOTTO_CANDIDATE_POOL_TOP_K", "GIOTTO_CANDIDATE_POOL_TOP_K"),
        scoring_limit,
    )
    rerank_policy = _env_str(("CODET5_GIOTTO_RERANK_POLICY", "GIOTTO_RERANK_POLICY"), "hybrid_slot2")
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
            "rerank_policy": rerank_policy,
            "hybrid_slot2_ratio_lte": _env_float(
                ("CODET5_GIOTTO_HYBRID_SLOT2_RATIO_LTE", "GIOTTO_HYBRID_SLOT2_RATIO_LTE"),
                2.5,
            ),
            "hybrid_slot2_raw_min_occurrence": _env_int(
                ("CODET5_GIOTTO_HYBRID_SLOT2_RAW_MIN_OCCURRENCE", "GIOTTO_HYBRID_SLOT2_RAW_MIN_OCCURRENCE"),
                20,
            ),
            "hybrid_slot2_raw_min_score_per_cell_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_RAW_MIN_SCORE_PER_CELL_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_RAW_MIN_SCORE_PER_CELL_RANKPCT",
                ),
                0.85,
            ),
            "hybrid_slot2_low_occurrence_override_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_OVERRIDE_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_OVERRIDE_ENABLED",
                ),
                True,
            ),
            "hybrid_slot2_low_occurrence_max_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_OCCURRENCE",
                ),
                2,
            ),
            "hybrid_slot2_low_occurrence_max_current_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_CURRENT_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_CURRENT_OCCURRENCE",
                ),
                20,
            ),
            "hybrid_slot2_low_occurrence_min_score_per_cell_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_RANKPCT",
                ),
                0.95,
            ),
            "hybrid_slot2_low_occurrence_min_score_per_cell_delta": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_DELTA",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_DELTA",
                ),
                0.05,
            ),
            "hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT",
                ),
                0.20,
            ),
            "hybrid_slot2_low_occurrence_min_beam_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_BEAM_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_BEAM_RANKPCT",
                ),
                0.50,
            ),
            "hybrid_slot2_near_top1_override_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_OVERRIDE_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_NEAR_TOP1_OVERRIDE_ENABLED",
                ),
                True,
            ),
            "hybrid_slot2_near_top1_min_similarity": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY",
                    "GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY",
                ),
                0.998,
            ),
            "hybrid_slot2_near_top1_min_similarity_gain_vs_current": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY_GAIN_VS_CURRENT",
                    "GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY_GAIN_VS_CURRENT",
                ),
                0.02,
            ),
            "hybrid_slot2_near_top1_min_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_OCCURRENCE",
                ),
                40,
            ),
            "hybrid_slot2_near_top1_min_beam_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_BEAM_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_BEAM_RANKPCT",
                ),
                0.95,
            ),
            "hybrid_slot2_weak_raw_override_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_OVERRIDE_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_OVERRIDE_ENABLED",
                ),
                True,
            ),
            "hybrid_slot2_weak_raw_max_current_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MAX_CURRENT_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_MAX_CURRENT_OCCURRENCE",
                ),
                10,
            ),
            "hybrid_slot2_weak_raw_min_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE",
                ),
                6,
            ),
            "hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE_RATIO_VS_CURRENT",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE_RATIO_VS_CURRENT",
                ),
                0.50,
            ),
            "hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT",
                ),
                0.05,
            ),
            "hybrid_slot2_weak_raw_min_similarity_gain_vs_current": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SIMILARITY_GAIN_VS_CURRENT",
                    "GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SIMILARITY_GAIN_VS_CURRENT",
                ),
                0.0,
            ),
            "hybrid_slot2_small_consensus_raw_override_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_OVERRIDE_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_OVERRIDE_ENABLED",
                ),
                True,
            ),
            "hybrid_slot2_small_consensus_max_group_size": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MAX_GROUP_SIZE",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MAX_GROUP_SIZE",
                ),
                4,
            ),
            "hybrid_slot2_small_consensus_min_agreement": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MIN_AGREEMENT",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MIN_AGREEMENT",
                ),
                0.97,
            ),
            "hybrid_slot2_small_consensus_raw_min_occurrence": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE",
                ),
                12,
            ),
            "hybrid_slot2_small_consensus_raw_min_occurrence_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE_RANKPCT",
                ),
                0.95,
            ),
            "hybrid_slot2_small_consensus_raw_min_beam_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_BEAM_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_BEAM_RANKPCT",
                ),
                0.98,
            ),
            "hybrid_slot2_small_consensus_raw_max_similarity_to_top1": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MAX_SIMILARITY_TO_TOP1",
                    "GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MAX_SIMILARITY_TO_TOP1",
                ),
                0.999,
            ),
            "hybrid_slot2_consensus_min_agreement": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_MIN_AGREEMENT",
                    "GIOTTO_HYBRID_SLOT2_CONSENSUS_MIN_AGREEMENT",
                ),
                0.90,
            ),
            "hybrid_slot2_consensus_min_group_size": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_MIN_GROUP_SIZE",
                    "GIOTTO_HYBRID_SLOT2_CONSENSUS_MIN_GROUP_SIZE",
                ),
                2,
            ),
            "hybrid_slot2_consensus_top_k": _env_str_list(
                ("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K", "GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K"),
                ["4", "8", "16"],
            ),
            "hybrid_slot2_consensus_weight_modes": _env_str_list(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES",
                    "GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES",
                ),
                ["occurrence", "rank"],
            ),
            "hybrid_slot2_consensus_score_per_cell_weight": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_SCORE_PER_CELL_WEIGHT",
                    "GIOTTO_HYBRID_SLOT2_CONSENSUS_SCORE_PER_CELL_WEIGHT",
                ),
                0.5,
            ),
            "hybrid_slot2_slot1_swap_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_ENABLED",
                ),
                False,
            ),
            "hybrid_slot2_slot1_swap_max_occ_ratio": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MAX_OCC_RATIO",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MAX_OCC_RATIO",
                ),
                1.15,
            ),
            "hybrid_slot2_slot1_swap_min_score_diff": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_SCORE_DIFF",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_SCORE_DIFF",
                ),
                10.0,
            ),
            "hybrid_slot2_slot1_swap_min_pct_diff": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_PCT_DIFF",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_PCT_DIFF",
                ),
                0.30,
            ),
            "hybrid_slot2_slot1_guard_enabled": _env_bool(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_ENABLED",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_ENABLED",
                ),
                True,
            ),
            "hybrid_slot2_slot1_guard_score_weight": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_SCORE_WEIGHT",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_SCORE_WEIGHT",
                ),
                1.0,
            ),
            "hybrid_slot2_slot1_guard_occurrence_weight": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_OCCURRENCE_WEIGHT",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_OCCURRENCE_WEIGHT",
                ),
                0.25,
            ),
            "hybrid_slot2_slot1_guard_beam_weight": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_BEAM_WEIGHT",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_BEAM_WEIGHT",
                ),
                0.05,
            ),
            "hybrid_slot2_slot1_guard_max_occurrence_rank": _env_int(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCCURRENCE_RANK",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCCURRENCE_RANK",
                ),
                4,
            ),
            "hybrid_slot2_slot1_guard_max_occ_ratio": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCC_RATIO",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCC_RATIO",
                ),
                2.0,
            ),
            "hybrid_slot2_slot1_guard_min_occurrence": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_OCCURRENCE",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_OCCURRENCE",
                ),
                16.0,
            ),
            "hybrid_slot2_slot1_guard_min_score_per_cell_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_RANKPCT",
                ),
                0.90,
            ),
            "hybrid_slot2_slot1_guard_min_score_per_cell_delta": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_DELTA",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_DELTA",
                ),
                0.40,
            ),
            "hybrid_slot2_slot1_guard_min_beam_rankpct": _env_float(
                (
                    "CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_BEAM_RANKPCT",
                    "GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_BEAM_RANKPCT",
                ),
                0.70,
            ),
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
        "use_dynamic_batching": use_dynamic_batching,
        "max_tokens_per_batch": max_tokens_per_batch,
        "max_batch_size": dynamic_max_batch_size,
        "oom_backoff_factor": dynamic_oom_backoff_factor,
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
        "batch_size": scoring_batch_size,
        "max_tokens_per_batch": scoring_max_tokens_per_batch,
        "oom_backoff_factor": scoring_oom_backoff_factor,
    }
    return model_config
