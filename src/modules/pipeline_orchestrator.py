"""Pipeline orchestration helpers extracted from `src/main.py`."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
import csv
from dataclasses import dataclass, field, replace
import gc
import glob
import json
import math
import os
from pathlib import Path
import queue
import random
import shutil
import re
import signal
import sys
import time
import traceback
from typing import Any

import numpy as np

from . import config
from .confidence_filter import apply_confidence_filter
from .config import RunLogger, get_ensemble_settings, get_nested_setting, get_scaling_settings
from .config import env as env_mod
from .config import run_logging as _run_logging
from .data_loader import load_data
from .dataset_generator import make_datasets, prep_ttt_dataset
from .difference_map import DIFFERENCE_MAP_COLUMNS, build_difference_map_metadata
from .grid_features import GRID_FEATURE_COLUMNS, build_grid_feature_metadata
from .distributed_executor import PersistentLoraTrainingSession, predict_distributed, train_distributed
from .grid_refine_uncertainty import FINAL_PREFIX, REFINE_ANSWER_PREFIX, SEP
from .grid_utils import grid_to_string, is_valid_prediction, output_to_grid, prompt_style_uses_compact_suffix
from .legacy_output_metadata import extract_legacy_output_metadata
from .ttt_recovery import classify_ttt_failure, is_nonfinite_ttt_error
from .giotto import (
    GiottoSettings,
    _normalize_traversals,
    build_giotto_inference_payload,
    build_giotto_ttt_items,
    is_giotto_enabled,
)
from .nvarc_notebook_runner import run_nvarc_notebook_subset
from .architects_notebook_runner import run_architects_2025_subset
from .architects_llada_runner import run_architects_llada_subset
from .pretraining_loader import PretrainingLoadError, load_pretraining_records
from .refine_utils import (
    build_refine_prompt,
    ensure_general_prompt_prefix,
    ensure_refine_prompt_prefix,
    looks_like_refine_prompt,
)
from .span_corruption_refine import SpanCorruptionRefineSettings, build_scr_training_example, refine_grid_predictions
from .scaling_logging import SCALING_CSV_COLUMNS, PhaseContext, ScalingMetricsCollector, resolve_task_log_dir
from .scaling_utils import (
    _evaluate_ood_panel,
    build_ttft_task_rows,
    collect_device_summary,
    collect_repo_state,
    export_scaling_artifacts,
    load_ood_panel,
    run_scaling_inference_phase,
)
from .scoring import get_solutions_path, score_if_solutions_available
from .session_logger import finalize_session_logger, get_session_logger, initialize_session_logger
from .submission_handler import make_submission, make_submission_with_consensus, make_submission_with_refinement
from .transformations import apply_decoder_description


try:
    from .path_utils import clean_model_basename
except ImportError:
    from path_utils import clean_model_basename

try:
    from .utils import (
        average_model_weights,
        cleanup_directories,
        cleanup_ensemble_models,
        debug_print,
        display_working_directory_contents,
        get_model_ensemble_paths,
        setup_kaggle_environment,
        setup_multiprocessing,
        validate_models_for_averaging,
    )
except ImportError:
    from .utils import (
        average_model_weights,
        cleanup_directories,
        cleanup_ensemble_models,
        display_working_directory_contents,
        get_model_ensemble_paths,
        setup_kaggle_environment,
        setup_multiprocessing,
        validate_models_for_averaging,
    )

    def debug_print(*args, **kwargs):
        if getattr(config, "DEBUG_MODE", False) or getattr(config, "VERBOSE_LOGGING", False):
            print(*args, **kwargs)


try:  # pragma: no cover - torch optional
    import torch  # type: ignore
except ImportError:  # pragma: no cover - gracefully degrade when torch missing
    torch = None

DISABLE_REFINEMENT = str(os.environ.get("DISABLE_REFINEMENT", "0")).strip().lower() in {"1", "true", "yes", "on"}


def _find_real_task_dir_for_pretrained():
    """Reuse shared resolver so pretrain logic stays consistent."""
    return resolve_task_log_dir()


def _attempted_task_keys_for_scoring(
    aggregated_predictions: dict[str, list[Any]] | None,
    scope_keys: list[str] | None = None,
) -> list[str]:
    """Return the scoped task keys that currently have predictions."""
    if not isinstance(aggregated_predictions, dict):
        return []

    ordered_keys = list(scope_keys) if scope_keys else list(aggregated_predictions.keys())
    attempted: list[str] = []
    seen: set[str] = set()
    for task_key in ordered_keys:
        if task_key in seen:
            continue
        seen.add(task_key)
        preds_for_task = aggregated_predictions.get(task_key)
        if isinstance(preds_for_task, list) and preds_for_task:
            attempted.append(task_key)
    return attempted


# ======================================================================================
# Small utilities
# ======================================================================================
MODEL_FILE_PATTERNS = [
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.safetensors",
    "pytorch_model-*.safetensors",
    "model.safetensors",
    "model-*.safetensors",
    "model.bin",
    "flax_model.msgpack",
]


def _safe_gpu_clear() -> None:
    gc.collect()
    if torch and torch.cuda.is_available():
        torch.cuda.empty_cache()


_RUNTIME_BUFFER_WARNING_EMITTED = False


def _effective_buffer_seconds() -> float:
    global _RUNTIME_BUFFER_WARNING_EMITTED
    total = max(0.0, float(config.TOTAL_TIME))
    requested = max(0.0, float(config.BUFFER_TIME))
    if total <= 0.0:
        return 0.0
    if total <= 2.0 * 60.0 * 60.0:
        max_safe_buffer = max(30.0, min(total * 0.15, 10.0 * 60.0))
    else:
        min_runtime_window = max(5.0 * 60.0, min(total * 0.10, 30.0 * 60.0))
        max_safe_buffer = max(0.0, total - min_runtime_window)
    effective = min(requested, max_safe_buffer)
    if requested > effective and not _RUNTIME_BUFFER_WARNING_EMITTED:
        _RUNTIME_BUFFER_WARNING_EMITTED = True
        print(
            "⚠️ Runtime buffer reduced to preserve execution window: "
            f"requested={requested:.0f}s effective={effective:.0f}s total={total:.0f}s"
        )
    return effective


def _global_runtime_deadline(start_time: float) -> float:
    return float(start_time) + max(0.0, float(config.TOTAL_TIME) - _effective_buffer_seconds())


def _effective_runtime_deadline(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
) -> float:
    deadline = _global_runtime_deadline(start_time)
    for candidate in (model_deadline, stage_deadline):
        if candidate is None:
            continue
        try:
            deadline = min(deadline, float(candidate))
        except Exception:
            continue
    return deadline


def _remaining_runtime_seconds(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
) -> float:
    return max(
        0.0,
        _effective_runtime_deadline(
            start_time,
            model_deadline=model_deadline,
            stage_deadline=stage_deadline,
        )
        - time.time(),
    )


def _time_limit_reached(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
) -> bool:
    return (
        _remaining_runtime_seconds(
            start_time,
            model_deadline=model_deadline,
            stage_deadline=stage_deadline,
        )
        <= 0.0
    )


def _coerce_optional_seconds(value: Any) -> float | None:
    try:
        if value in (None, "", False):
            return None
        seconds = float(value)
    except Exception:
        return None
    return max(0.0, seconds)


def _configured_model_time_limit_seconds(model_idx: int) -> float | None:
    per_model_seconds = getattr(config, "MODEL_TIME_LIMITS_SECONDS", []) or []
    if model_idx < len(per_model_seconds):
        resolved = _coerce_optional_seconds(per_model_seconds[model_idx])
        if resolved is not None:
            return resolved
    per_model_minutes = getattr(config, "MODEL_TIME_LIMITS_MINUTES", []) or []
    if model_idx < len(per_model_minutes):
        resolved = _coerce_optional_seconds(per_model_minutes[model_idx])
        if resolved is not None:
            return resolved * 60.0
    default_minutes = _coerce_optional_seconds(getattr(config, "MODEL_TIME_LIMIT_MINUTES", None))
    if default_minutes is not None:
        return default_minutes * 60.0
    return None


def _model_time_weights(total_models: int) -> list[float]:
    raw = getattr(config, "MODEL_TIME_WEIGHTS", []) or []
    weights: list[float] = []
    for idx in range(total_models):
        try:
            weight = float(raw[idx]) if idx < len(raw) else 1.0
        except Exception:
            weight = 1.0
        weights.append(max(0.0, weight))
    if not any(weight > 0.0 for weight in weights):
        return [1.0] * max(1, total_models)
    return weights


def _resolve_model_runtime_budget(start_time: float, *, model_idx: int, total_models: int) -> dict[str, Any]:
    remaining_global = _remaining_runtime_seconds(start_time)
    explicit_seconds = _configured_model_time_limit_seconds(model_idx)
    proportional_seconds = None
    weights = _model_time_weights(total_models)
    if bool(getattr(config, "MODEL_TIME_LIMIT_PROPORTIONAL", False)):
        remaining_weights = sum(weights[model_idx:])
        if remaining_weights > 0.0:
            proportional_seconds = remaining_global * (weights[model_idx] / remaining_weights)
    effective_seconds = remaining_global
    for candidate in (explicit_seconds, proportional_seconds):
        if candidate is not None:
            effective_seconds = min(effective_seconds, max(0.0, float(candidate)))
    deadline = None
    if explicit_seconds is not None or proportional_seconds is not None:
        deadline = time.time() + max(0.0, effective_seconds)
    return {
        "enabled": explicit_seconds is not None or proportional_seconds is not None,
        "effective_seconds": max(0.0, effective_seconds),
        "remaining_global_seconds": max(0.0, remaining_global),
        "explicit_seconds": explicit_seconds,
        "proportional_seconds": proportional_seconds,
        "weight": weights[model_idx] if model_idx < len(weights) else 1.0,
        "weights_remaining": sum(weights[model_idx:]) if model_idx < len(weights) else 1.0,
        "deadline": deadline,
    }


def _runtime_budget_seconds(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
    reserve_seconds: float = 0.0,
) -> int | None:
    remaining = _remaining_runtime_seconds(
        start_time,
        model_deadline=model_deadline,
        stage_deadline=stage_deadline,
    )
    usable = remaining - max(0.0, reserve_seconds)
    if usable < 5.0:
        return None
    return max(5, int(usable))


def _env_float_value(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except Exception:
        return default


def _giotto_deadline_guard_seconds() -> float:
    default = 300.0 if bool(getattr(config, "IS_KAGGLE", False)) and float(config.TOTAL_TIME) > 2 * 60 * 60 else 45.0
    value = _env_float_value("GIOTTO_DEADLINE_GUARD_SECONDS", _env_float_value("ARC_DEADLINE_GUARD_SECONDS", default))
    return max(0.0, value)


def _giotto_subprocess_reserve_seconds() -> float:
    default = min(120.0, max(30.0, _giotto_deadline_guard_seconds() / 3.0))
    return max(0.0, _env_float_value("GIOTTO_SUBPROCESS_RESERVE_SECONDS", default))


def _giotto_remaining_runtime_seconds(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
) -> float:
    return _remaining_runtime_seconds(start_time, model_deadline=model_deadline, stage_deadline=stage_deadline)


def _giotto_has_runway(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
    min_seconds: float | None = None,
) -> bool:
    required = _giotto_deadline_guard_seconds() if min_seconds is None else max(0.0, float(min_seconds))
    return _giotto_remaining_runtime_seconds(
        start_time,
        model_deadline=model_deadline,
        stage_deadline=stage_deadline,
    ) > required


def _giotto_runtime_budget_seconds(
    start_time: float,
    *,
    model_deadline: float | None = None,
    stage_deadline: float | None = None,
    reserve_seconds: float | None = None,
) -> int | None:
    reserve = _giotto_subprocess_reserve_seconds() if reserve_seconds is None else max(0.0, float(reserve_seconds))
    return _runtime_budget_seconds(
        start_time,
        model_deadline=model_deadline,
        stage_deadline=stage_deadline,
        reserve_seconds=reserve,
    )


def _verify_submission_snapshot_durable(
    writer_result: Any,
    output_path: str | os.PathLike[str] | None = None,
) -> bool:
    """Check the on-disk submission against the writer's returned payload.

    The submission helpers intentionally catch ``OSError`` and return their
    in-memory result.  Giotto cleanup therefore needs this second check to
    distinguish a committed file from a swallowed disk-full/partial-write
    failure.  ``make_submission`` returns the submission dictionary directly,
    while the consensus writer returns ``(submission, metadata)``; a missing
    or malformed result is a failed durable boundary.
    """
    if isinstance(writer_result, dict):
        expected = writer_result
    elif isinstance(writer_result, tuple) and writer_result:
        expected = writer_result[0]
    else:
        return False
    if not isinstance(expected, dict):
        return False
    output_path = output_path or getattr(config, "SUBMISSION_PATH", None)
    if not output_path:
        return False
    path = Path(str(output_path))
    if not path.is_file():
        return False
    try:
        with path.open(encoding="utf-8") as handle:
            actual = json.load(handle)
    except (OSError, ValueError, TypeError):
        return False
    return actual == expected


def _persist_submission_snapshot(
    state,
    all_task_keys_for_submission: list[str],
    *,
    reason: str,
    verify_durable: bool = False,
) -> bool:
    """Persist a submission snapshot and expose the durable boundary to callers.

    Legacy callers keep the writer's direct path.  Giotto passes
    ``verify_durable=True`` so the writer targets a fresh sibling, whose full
    JSON is validated, fsynced, and atomically renamed into place.  An empty
    task list is a safe legacy no-op but cannot authorize Giotto cleanup.
    """
    if not all_task_keys_for_submission:
        # A durable Giotto cleanup boundary needs an actual submission file;
        # an empty wave is a safe no-op for legacy callers but cannot authorize
        # deletion of a task artifact.
        return not verify_durable
    print(f"Updating submission ({reason})…")
    target_path = str(getattr(config, "SUBMISSION_PATH", "") or "")
    target = Path(target_path) if target_path else None
    temporary: Path | None = None
    writer_path = target_path
    if verify_durable:
        if target is None or not target.name:
            print(
                f"Submission snapshot verification failed ({reason}): output path is empty; "
                "retaining Giotto artifacts.",
                file=sys.stderr,
                flush=True,
            )
            return False
        temporary = target.with_name(f".{target.name}.giotto-{os.getpid()}-{time.time_ns()}.tmp")
        writer_path = str(temporary)
    consensus_cfg = get_nested_setting("consensus_synthesis", "inference", default_value={})
    try:
        if isinstance(consensus_cfg, dict) and consensus_cfg.get("enabled"):
            writer_result = make_submission_with_consensus(
                state.aggregated_predictions,
                all_task_keys_for_submission,
                writer_path,
                consensus_settings=consensus_cfg,
                solutions_path=get_solutions_path(config.DATA_PATH),
            )
        else:
            writer_result = make_submission(
                state.aggregated_predictions,
                all_task_keys_for_submission,
                writer_path,
            )
    except BaseException:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()
        raise
    if verify_durable and temporary is not None:
        try:
            # The submission helpers catch OSError and return their in-memory
            # payload.  Validate the sibling before replacing the last valid
            # submission.  Writers return either the dict or (dict, metadata).
            if not _verify_submission_snapshot_durable(writer_result, temporary):
                raise OSError("submission sibling is missing or differs from writer payload")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, target)
            temporary = None
            try:
                directory_fd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                # The file has already been atomically replaced.  A directory
                # fsync is best effort on filesystems without directory fds.
                pass
        except (OSError, TypeError, ValueError) as exc:
            print(
                f"Submission snapshot verification failed ({reason}): {exc}; "
                "retaining Giotto artifacts.",
                file=sys.stderr,
                flush=True,
            )
            return False
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink()
    return True


def _record_runtime_error(
    state,
    *,
    bucket: str,
    model_name: str,
    run_num: int,
    task_key: str,
    stage: str,
    exc: BaseException,
) -> None:
    entry = {
        "model": model_name,
        "run": run_num + 1,
        "task_key": task_key,
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "time_elapsed": time.time() - float(config.START_TIME or time.time()),
    }
    state.error_tracker.setdefault(bucket, []).append(entry)
    state.error_tracker.setdefault("current_run_errors", []).append(entry)


def _should_stop_gracefully(exc: BaseException) -> bool:
    if isinstance(exc, (KeyboardInterrupt, TimeoutError, SystemExit)):
        return True
    lowered = str(exc).strip().lower()
    return any(
        token in lowered
        for token in (
            "timeout",
            "timed out",
            "time limit",
            "preserving partial outputs",
            "interrupted",
            "sigterm",
            "terminated",
        )
    )


def _is_timeout_like_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, KeyboardInterrupt, SystemExit)):
        return True
    lowered = str(exc).strip().lower()
    return any(
        token in lowered
        for token in (
            "training timeout",
            "inference timeout",
            "timed out",
            "time limit",
            "timeout",
        )
    )


def _is_oom_like_error(exc: BaseException) -> bool:
    lowered = f"{type(exc).__name__}: {exc}".strip().lower()
    return any(
        token in lowered
        for token in (
            "outofmemoryerror",
            "out of memory",
            "cuda out of memory",
            "cublas_status_alloc_failed",
            "cusparse_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "memory allocation",
            "cannot allocate memory",
            "oom",
        )
    )


def _detect_total_gpu_memory_gb() -> float | None:
    if not (torch and torch.cuda.is_available()):
        return None
    try:
        return float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3)
    except Exception:
        return None


def _resolve_giotto_runtime_settings(
    settings: GiottoSettings,
    *,
    model_settings: dict[str, Any],
    total_time_seconds: float,
    remaining_time_seconds: float,
    active_task_count: int,
    tasks_remaining: int,
    gpu_memory_gb: float | None,
) -> tuple[GiottoSettings, dict[str, Any]]:
    inference_block = model_settings.get("inference") if isinstance(model_settings, dict) else {}
    giotto_cfg = None
    if isinstance(inference_block, dict):
        giotto_cfg = inference_block.get("giotto") or inference_block.get("giotti")
    adaptive_cfg = giotto_cfg.get("adaptive") if isinstance(giotto_cfg, dict) else None
    if not isinstance(adaptive_cfg, dict):
        adaptive_cfg = {}
    if not bool(adaptive_cfg.get("enabled", True)):
        return settings, {
            "profile": "base",
            "seconds_per_task": remaining_time_seconds / max(tasks_remaining, 1),
            "remaining_time_seconds": remaining_time_seconds,
            "tasks_remaining": tasks_remaining,
        }

    seconds_per_task = remaining_time_seconds / max(tasks_remaining, 1)
    long_run_hours = float(adaptive_cfg.get("long_run_hours_threshold", 11.0) or 11.0)
    fast_seconds = float(adaptive_cfg.get("fast_seconds_per_task", 4 * 60) or 4 * 60)
    balanced_seconds = float(adaptive_cfg.get("balanced_seconds_per_task", 6 * 60) or 6 * 60)
    max_seconds = float(adaptive_cfg.get("max_seconds_per_task", 15 * 60) or 15 * 60)
    high_mem_gb = float(adaptive_cfg.get("high_memory_gb", 14.0) or 14.0)
    allow_heavier_beams = gpu_memory_gb is None or gpu_memory_gb >= high_mem_gb
    long_run = total_time_seconds >= long_run_hours * 60.0 * 60.0

    profile = "base"
    profile_cfg: dict[str, Any] = {}
    if seconds_per_task <= fast_seconds:
        profile = "fast"
        profile_cfg = adaptive_cfg.get("fast") if isinstance(adaptive_cfg.get("fast"), dict) else {}
    elif long_run and seconds_per_task >= max_seconds:
        profile = "max"
        profile_cfg = adaptive_cfg.get("max") if isinstance(adaptive_cfg.get("max"), dict) else {}
    elif long_run and seconds_per_task >= balanced_seconds:
        profile = "balanced"
        profile_cfg = adaptive_cfg.get("balanced") if isinstance(adaptive_cfg.get("balanced"), dict) else {}

    if profile == "base":
        return settings, {
            "profile": profile,
            "seconds_per_task": seconds_per_task,
            "remaining_time_seconds": remaining_time_seconds,
            "tasks_remaining": tasks_remaining,
        }

    next_settings = settings

    def _cfg_int(name: str, current: int, *, minimum: int = 1) -> int:
        raw = profile_cfg.get(name)
        try:
            return max(minimum, int(raw)) if raw is not None else current
        except Exception:
            return current

    def _cfg_bool(name: str, current: bool) -> bool:
        raw = profile_cfg.get(name)
        return bool(raw) if raw is not None else current

    beam_size = _cfg_int("generation_beam_size", settings.generation_beam_size)
    if beam_size > settings.generation_beam_size and not allow_heavier_beams:
        beam_size = settings.generation_beam_size

    next_settings = replace(
        next_settings,
        generation_num_views=_cfg_int("generation_num_views", settings.generation_num_views),
        generation_beam_size=beam_size,
        ttt_train_epochs=_cfg_int("ttt_train_epochs", settings.ttt_train_epochs),
        ttt_use_all_d4=_cfg_bool("ttt_use_all_d4", settings.ttt_use_all_d4),
        ttt_color_permutations=_cfg_int("ttt_color_permutations", settings.ttt_color_permutations),
        ttt_demo_reorders=_cfg_int("ttt_demo_reorders", settings.ttt_demo_reorders),
        ttt_max_items=_cfg_int("ttt_max_items", settings.ttt_max_items, minimum=0),
        scoring_use_d4=_cfg_bool("scoring_use_d4", settings.scoring_use_d4),
        scoring_candidate_limit=_cfg_int(
            "scoring_candidate_limit",
            settings.scoring_candidate_limit,
            minimum=0,
        ),
        oom_retries=_cfg_int("oom_retries", settings.oom_retries, minimum=0),
    )

    scoring_traversals = profile_cfg.get("scoring_traversals")
    if scoring_traversals is not None:
        next_settings = replace(next_settings, scoring_traversals=tuple(_normalize_traversals(scoring_traversals)))

    ttt_traversals = profile_cfg.get("ttt_traversals")
    if ttt_traversals is not None:
        next_settings = replace(next_settings, ttt_traversals=tuple(_normalize_traversals(ttt_traversals)))

    return next_settings, {
        "profile": profile,
        "seconds_per_task": seconds_per_task,
        "remaining_time_seconds": remaining_time_seconds,
        "tasks_remaining": tasks_remaining,
        "gpu_memory_gb": gpu_memory_gb,
        "active_task_count": active_task_count,
    }


def _build_giotto_inference_overrides(settings: GiottoSettings) -> dict[str, Any]:
    diagnostics_cfg: dict[str, Any] = {
        "dir": settings.diagnostics_dir,
        "include_raw": settings.diagnostics_include_raw,
        "raw_limit": settings.diagnostics_raw_limit,
        "ranked_limit": settings.diagnostics_ranked_limit,
    }
    if settings.diagnostics_enabled is not None:
        diagnostics_cfg["enabled"] = settings.diagnostics_enabled
    return {
        "max_input_length": settings.max_input_length,
        "max_target_length": settings.max_target_length,
        "max_generation_length": settings.max_generation_length,
        "use_dynamic_batching": settings.use_dynamic_batching,
        "max_tokens_per_batch": settings.max_tokens_per_batch,
        "dynamic_max_batch_size": settings.dynamic_max_batch_size,
        "giotto_oom_backoff_factor": settings.dynamic_oom_backoff_factor,
        "num_beams": settings.generation_beam_size,
        "num_return_sequences": settings.generation_beam_size,
        "force_single_worker": settings.force_single_worker,
        "disable_task_sharding": settings.disable_task_sharding,
        "giotto": {
            "enabled": settings.enabled,
            "force_single_worker": settings.force_single_worker,
            "disable_task_sharding": settings.disable_task_sharding,
            "worker_processes": settings.worker_processes,
            "return_top_k": settings.return_top_k,
            "serialization_format": settings.serialization_format,
            "candidate_pool_top_k": settings.candidate_pool_top_k,
            "oom_retries": settings.oom_retries,
            "diagnostics": diagnostics_cfg,
            "filtering_fallback_enabled": settings.filtering_fallback_enabled,
            "ttt_train_epochs": settings.ttt_train_epochs,
            "generation": {
                "num_views": settings.generation_num_views,
                "beam_size": settings.generation_beam_size,
                "traversal": settings.generation_traversal,
                "use_dynamic_batching": settings.use_dynamic_batching,
                "max_tokens_per_batch": settings.max_tokens_per_batch,
                "max_batch_size": settings.dynamic_max_batch_size,
                "oom_backoff_factor": settings.dynamic_oom_backoff_factor,
            },
            "ttt": {
                "use_all_d4": settings.ttt_use_all_d4,
                "color_permutations": settings.ttt_color_permutations,
                "demo_reorders": settings.ttt_demo_reorders,
                "traversals": list(settings.ttt_traversals),
            },
            "scoring": {
                "use_d4": settings.scoring_use_d4,
                "traversals": list(settings.scoring_traversals),
                "candidate_limit": settings.scoring_candidate_limit,
                "batch_size": settings.scoring_batch_size,
                "max_tokens_per_batch": settings.scoring_max_tokens_per_batch,
                "oom_backoff_factor": settings.scoring_oom_backoff_factor,
            },
        },
    }


def _iter_prediction_augments(raw_pred: dict[str, Any]) -> list[dict[str, Any]]:
    augments: list[dict[str, Any]] = []
    if not isinstance(raw_pred, dict):
        return augments
    for predictions in raw_pred.values():
        if isinstance(predictions, dict):
            augments.append(predictions)
            continue
        if isinstance(predictions, list):
            augments.extend(item for item in predictions if isinstance(item, dict))
    return augments


def _extract_giotto_dynamic_batching_adjustment(raw_pred: dict[str, Any]) -> dict[str, int] | None:
    token_budgets: list[int] = []
    max_batch_sizes: list[int] = []
    oom_count = 0
    for augment in _iter_prediction_augments(raw_pred):
        metadata_items: list[dict[str, Any]] = []
        direct = augment.get("giotto_dynamic_batching")
        if isinstance(direct, dict):
            metadata_items.append(direct)
        candidate_metadata = augment.get("predecoded_candidate_metadata")
        if isinstance(candidate_metadata, list):
            metadata_items.extend(
                item.get("giotto_dynamic_batching")
                for item in candidate_metadata
                if isinstance(item, dict) and isinstance(item.get("giotto_dynamic_batching"), dict)
            )
        for metadata in metadata_items:
            token_budget = _coerce_int_value(metadata.get("effective_max_tokens_per_batch"))
            if token_budget is not None and token_budget > 0:
                token_budgets.append(int(token_budget))
            max_batch_size = _coerce_int_value(metadata.get("effective_max_batch_size"))
            if max_batch_size is not None and max_batch_size > 0:
                max_batch_sizes.append(int(max_batch_size))
            item_oom_count = _coerce_int_value(metadata.get("oom_count"))
            if item_oom_count is not None and item_oom_count > 0:
                oom_count += int(item_oom_count)
    if not token_budgets and not max_batch_sizes:
        return None
    adjustment: dict[str, int] = {"oom_count": oom_count}
    if token_budgets:
        adjustment["max_tokens_per_batch"] = min(token_budgets)
    if max_batch_sizes:
        adjustment["max_batch_size"] = min(max_batch_sizes)
    return adjustment


def _limit_giotto_ttt_items(
    ttt_items: list[dict[str, Any]],
    *,
    max_items: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_items <= 0 or len(ttt_items) <= max_items:
        return ttt_items
    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(range(len(ttt_items)), max_items))
    return [ttt_items[idx] for idx in chosen_indices]


def _estimate_giotto_inference_reserve_seconds(
    settings: GiottoSettings,
    *,
    task_budget_seconds: float,
) -> float:
    base_reserve = 25.0
    view_cost = float(settings.generation_num_views) * 6.0
    beam_cost = float(settings.generation_beam_size) * 8.0
    scoring_cost = float(max(1, settings.scoring_candidate_limit or settings.return_top_k)) * 6.0
    d4_cost = 20.0 if settings.scoring_use_d4 else 0.0
    estimated = base_reserve + view_cost + beam_cost + scoring_cost + d4_cost
    min_fraction = task_budget_seconds * 0.35
    max_fraction = task_budget_seconds * 0.65
    return max(20.0, min(max_fraction, max(min_fraction, estimated)))


def _print_mini_lr_trial_table(trial_records: list[dict[str, Any]], metric_keys: list[str]) -> None:
    if not trial_records:
        return
    headers = ["trial", "learning_rate", "metric", "status", "origin"]
    rows: list[dict[str, str]] = []
    metric_name = metric_keys[0] if metric_keys else "metric"
    for record in trial_records:
        lr_display = f"{record['learning_rate']:.6g}"
        metric_value = record.get("metric")
        metric_source = record.get("metric_source")
        metric_details = record.get("metric_details")
        if not isinstance(metric_value, (int, float)) and isinstance(metric_details, dict):
            for key in metric_keys:
                if key in metric_details:
                    metric_value = metric_details[key]
                    if not metric_source:
                        metric_source = key
                    break
        if isinstance(metric_value, (int, float)):
            metric_display = f"{metric_value:.6g}"
            if metric_source and metric_keys and metric_source != metric_keys[0]:
                metric_display += f" ({metric_source})"
        else:
            metric_display = "-"
        rows.append(
            {
                "trial": str(record.get("sequence", "?")),
                "learning_rate": lr_display,
                "metric": metric_display,
                "status": record.get("status", "-"),
                "origin": record.get("origin", "-") or "-",
            }
        )
    widths = {header: len(header) for header in headers}
    for row in rows:
        for header in headers:
            widths[header] = max(widths[header], len(row[header]))
    print("📊 Mini LR trial records:")
    header_line = "   " + "  ".join(header.ljust(widths[header]) for header in headers)
    print(header_line)
    print("   " + "  ".join("-" * widths[header] for header in headers))
    for row in rows:
        print("   " + "  ".join(row[header].ljust(widths[header]) for header in headers))
    for record in trial_records:
        extra_parts: list[str] = []
        details = record.get("metric_details")
        if isinstance(details, dict) and details:
            detail_bits: list[str] = []
            seen_keys: set[str] = set()
            for key in metric_keys:
                if key in details and key not in seen_keys:
                    detail_bits.append(f"{key}={details[key]:.6g}")
                    seen_keys.add(key)
            for key, value in details.items():
                if key in seen_keys:
                    continue
                if isinstance(value, (int, float)):
                    detail_bits.append(f"{key}={value:.6g}")
            if detail_bits:
                extra_parts.append("metrics: " + ", ".join(detail_bits))
        if not isinstance(record.get("metric"), (int, float)):
            available = record.get("metric_keys_available")
            if isinstance(available, list) and available:
                preview = ", ".join(str(item) for item in available[:8])
                if len(available) > 8:
                    preview += ", …"
                extra_parts.append(f"available keys: {preview}")
        for part in extra_parts:
            print(f"   ↳ trial {record.get('sequence', '?')}: {part}")
    print(f"   metric column uses: {metric_name}")


def _maybe_generate_mini_lr_chart(
    trial_records: list[dict[str, Any]],
    best_info: dict[str, Any] | None,
    interpolation_summary: dict[str, Any] | None,
    loess_summary: dict[str, Any] | None,
    metric_keys: list[str],
) -> Path | None:
    successful = [
        record
        for record in trial_records
        if record.get("status") == "success" and isinstance(record.get("metric"), (int, float))
    ]
    if not successful:
        return None
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        print(f"⚠️  Mini LR chart skipped (matplotlib unavailable: {exc})", file=sys.stderr)
        return None
    metric_name = metric_keys[0] if metric_keys else "metric"
    lrs = np.array([float(entry["learning_rate"]) for entry in successful], dtype=float)
    metrics = np.array([float(entry["metric"]) for entry in successful], dtype=float)
    log_lrs = np.log10(lrs)
    jitter_log_lrs = np.array(log_lrs, copy=True)
    jitter_step = 0.012
    rounded = np.round(log_lrs, decimals=12)
    for unique_value in np.unique(rounded):
        idxs = np.flatnonzero(rounded == unique_value)
        if len(idxs) <= 1:
            continue
        offsets = jitter_step * (np.arange(len(idxs)) - (len(idxs) - 1) / 2.0)
        jitter_log_lrs[idxs] += offsets
    jittered_lrs = np.power(10.0, jitter_log_lrs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(jittered_lrs, metrics, color="#1f77b4", label="Trials", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate (log scale)")
    ax.set_ylabel(metric_name)
    ax.set_title("Mini LR Grid Search")
    best_lr = float(best_info["learning_rate"]) if best_info and best_info.get("learning_rate") else None
    best_metric = (
        float(best_info["metric_value"]) if best_info and best_info.get("metric_value") is not None else None
    )
    if best_lr and best_metric is not None:
        ax.scatter([best_lr], [best_metric], color="#d62728", marker="*", s=160, label="Selected LR", zorder=5)
        ax.annotate(
            f"{best_lr:.2e}",
            xy=(best_lr, best_metric),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color="#d62728",
        )
    elif best_lr:
        ax.axvline(best_lr, color="#d62728", linestyle="--", linewidth=1.2, label="Selected LR", zorder=4)
    if interpolation_summary and interpolation_summary.get("coefficients"):
        coeffs = interpolation_summary["coefficients"]
        try:
            a, b, c = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))
        except Exception:
            a = b = c = None
        if a is not None:
            lr_min = float(np.min(lrs))
            lr_max = float(np.max(lrs))
            log_lr_space = np.linspace(np.log10(lr_min), np.log10(lr_max), num=200)
            lr_space = np.power(10.0, log_lr_space)
            curve = a * log_lr_space**2 + b * log_lr_space + c
            ax.plot(lr_space, curve, color="#ff7f0e", linewidth=1.5, label="Quadratic fit", zorder=2)
            cov = interpolation_summary.get("coefficient_covariance")
            if cov is not None:
                try:
                    cov_matrix = np.asarray(cov, dtype=float).reshape(3, 3)
                    design = np.stack((log_lr_space**2, log_lr_space, np.ones_like(log_lr_space)), axis=1)
                    variances = np.einsum("ij,jk,ik->i", design, cov_matrix, design)
                    std = np.sqrt(np.clip(variances, a_min=0.0, a_max=None))
                    ax.fill_between(
                        lr_space,
                        curve - 2 * std,
                        curve + 2 * std,
                        color="#ff7f0e",
                        alpha=0.16,
                        linewidth=0,
                        label="Quadratic fit ±2σ",
                        zorder=1.5,
                    )
                except Exception:
                    pass
            predicted_lr = interpolation_summary.get("verification_learning_rate") or interpolation_summary.get(
                "predicted_learning_rate"
            )
            predicted_metric = interpolation_summary.get("verification_metric") or interpolation_summary.get("predicted_metric")
            if (
                predicted_metric is None
                and predicted_lr
                and best_lr
                and abs(predicted_lr - best_lr) / max(predicted_lr, 1e-12) < 1e-6
                and best_metric is not None
            ):
                predicted_metric = best_metric
            if predicted_lr and predicted_metric is not None:
                ax.scatter(
                    [predicted_lr],
                    [predicted_metric],
                    color="#2ca02c",
                    marker="P",
                    s=120,
                    label="Interpolation verification",
                    zorder=6,
                )
            elif predicted_lr:
                ax.axvline(
                    predicted_lr,
                    color="#2ca02c",
                    linestyle=":",
                    linewidth=1.2,
                    label="Interpolation prediction",
                    zorder=4,
                )
            if predicted_lr and predicted_metric is not None:
                ax.annotate(
                    f"{predicted_lr:.2e}",
                    xy=(predicted_lr, predicted_metric),
                    xytext=(-12, 10),
                    textcoords="offset points",
                    fontsize=8,
                    color="#2ca02c",
                    ha="right",
                )
    if loess_summary and loess_summary.get("log10_lrs") and loess_summary.get("metrics"):
        try:
            loess_log = np.asarray(loess_summary["log10_lrs"], dtype=float)
            loess_metrics = np.asarray(loess_summary["metrics"], dtype=float)
            loess_lrs = np.power(10.0, loess_log)
            ax.plot(loess_lrs, loess_metrics, color="#9467bd", linewidth=1.4, label="LOWESS fit", zorder=2.2)
            loess_lr_star = float(loess_summary.get("predicted_learning_rate") or np.nan)
            loess_metric_star = float(loess_summary.get("predicted_metric") or np.nan)
            if np.isfinite(loess_lr_star) and np.isfinite(loess_metric_star):
                ax.scatter(
                    [loess_lr_star],
                    [loess_metric_star],
                    color="#9467bd",
                    marker="X",
                    s=90,
                    label="LOWESS min",
                    zorder=5.5,
                )
                ax.annotate(
                    f"{loess_lr_star:.2e}",
                    xy=(loess_lr_star, loess_metric_star),
                    xytext=(-6, -6),
                    textcoords="offset points",
                    fontsize=8,
                    color="#9467bd",
                    ha="right",
                    va="top",
                )
        except Exception:
            pass
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(loc="best")
    out_dir = Path("artifacts") / "mini_lr_grid"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    metric_safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in metric_name)
    figure_path = out_dir / f"mini_lr_grid_{metric_safe}_{timestamp}.png"
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return figure_path


def _directory_has_model_weights(directory: str | None) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    if any(glob.glob(os.path.join(directory, pattern)) for pattern in MODEL_FILE_PATTERNS):
        return True
    adapter_cfg = os.path.join(directory, "adapter_config.json")
    if not os.path.isfile(adapter_cfg):
        return False
    return any(
        os.path.exists(os.path.join(directory, candidate))
        for candidate in ("adapter_model.bin", "adapter_model.safetensors")
    )


def _estimate_global_batch(per_device_bs: int, grad_accum: int) -> int:
    world_size = 1
    try:
        env_ws = os.environ.get("WORLD_SIZE")
        if env_ws:
            world_size = max(1, int(env_ws))
        elif torch and torch.cuda.is_available():
            detected = torch.cuda.device_count()
            if detected:
                world_size = detected
    except Exception:  # pragma: no cover - defensive
        pass
    per_device_bs = max(1, int(per_device_bs or 1))
    grad_accum = max(1, int(grad_accum or 1))
    return max(1, per_device_bs * grad_accum * world_size)


def _apply_pretraining_step_budget(args: dict, dataset_len: int, explicit_steps: int | None) -> int | str:
    if explicit_steps == -1:
        args["max_steps"] = -1
        return "unlimited"
    if isinstance(explicit_steps, int) and explicit_steps > 0:
        args["max_steps"] = int(explicit_steps)
        return int(explicit_steps)
    if dataset_len <= 0:
        return 0
    per_device = int(args.get("per_device_train_batch_size", 1) or 1)
    grad_accum = int(args.get("gradient_accumulation_steps", 1) or 1)
    global_batch = _estimate_global_batch(per_device, grad_accum)
    auto_steps = max(1, math.ceil(dataset_len / global_batch))
    args["max_steps"] = auto_steps
    return auto_steps


def _get_early_stopping_config(mc: ModelContext) -> dict[str, Any]:
    cfg = mc.get("early_stopping", "training", None)
    return cfg if isinstance(cfg, dict) else {}


def _apply_train_until_early_stop_budget(
    args: dict[str, Any],
    dataset_len: int,
    mc: ModelContext,
) -> int | None:
    early_stop_cfg = _get_early_stopping_config(mc)
    if not early_stop_cfg:
        return None
    if not _truthy(early_stop_cfg.get("enabled")):
        return None
    if not _truthy(
        early_stop_cfg.get("train_until_stop")
        or early_stop_cfg.get("train_until_early_stop")
        or early_stop_cfg.get("continue_until_stop")
    ):
        return None

    max_steps = _coerce_int_value(
        early_stop_cfg.get("max_steps")
        if early_stop_cfg.get("max_steps") is not None
        else args.get("max_steps")
    )
    if max_steps is None or max_steps <= 0:
        max_epochs = _coerce_int_value(early_stop_cfg.get("max_epochs"))
        if max_epochs is None or max_epochs <= 0:
            max_epochs = 20
        per_device = _coerce_int_value(args.get("per_device_train_batch_size")) or 1
        grad_accum = _coerce_int_value(args.get("gradient_accumulation_steps")) or 1
        global_batch = _estimate_global_batch(per_device, grad_accum)
        steps_per_epoch = max(1, math.ceil(max(1, dataset_len) / global_batch))
        max_steps = max(1, steps_per_epoch * max_epochs)

    args["max_steps"] = int(max_steps)
    target = early_stop_cfg.get("accuracy_pct_target", early_stop_cfg.get("target", ""))
    patience = early_stop_cfg.get("patience", 1)
    print(
        "  • Early-stop train-until-stop enabled: "
        f"target={target}, patience={patience}, max_steps={max_steps}",
        flush=True,
    )
    return int(max_steps)


def _determine_save_steps(dataset_len: int, args: dict[str, Any], fallback: int | None = None) -> int:
    env_override = getattr(config, "SAVE_STEPS", None)
    base: int | None = None
    for candidate in (env_override, fallback):
        if candidate is None:
            continue
        try:
            candidate_int = int(candidate)
        except Exception:
            continue
        if candidate_int <= 0:
            continue
        base = max(1, candidate_int)
        break

    per_device = int(args.get("per_device_train_batch_size", 1) or 1)
    grad_accum = int(args.get("gradient_accumulation_steps", 1) or 1)
    global_batch = max(1, _estimate_global_batch(per_device, grad_accum))
    epochs_raw = args.get("num_train_epochs", 1)
    try:
        epochs = max(1, math.ceil(float(epochs_raw)))
    except Exception:
        epochs = 1
    max_steps = _coerce_int_value(args.get("max_steps"))
    total_updates = 1
    if max_steps is not None and max_steps > 0:
        total_updates = max(1, max_steps)
    elif dataset_len > 0:
        total_updates = max(1, math.ceil(dataset_len / global_batch) * epochs)

    if base is None:
        base = 1 if total_updates <= 1 else max(1, total_updates // 2)
    else:
        base = 1 if total_updates <= 1 else min(base, max(1, total_updates - 1))

    return max(1, base)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _env_truthy(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        try:
            value = env_mod._lookup_env(name)
        except Exception:
            value = None
    if value is None:
        return default
    return _truthy(value)


def _intermediate_scoring_visuals_enabled() -> bool:
    if _env_truthy("ARC_DISABLE_SCORING_VISUALS", False):
        return False
    return _env_truthy("ARC_INTERMEDIATE_SCORING_VISUALS", False)


def _final_scoring_visuals_enabled() -> bool:
    if _env_truthy("ARC_DISABLE_SCORING_VISUALS", False):
        return False
    return _env_truthy("ARC_FINAL_SCORING_VISUALS", True)


def _env_lookup(name: str) -> Any:
    value = os.environ.get(name)
    if value is not None:
        return value
    try:
        return env_mod._lookup_env(name)
    except Exception:
        return None


def _coerce_int(value: Any, *, allow_zero: bool = False) -> int | None:
    if value is None or value == "":
        return None
    try:
        coerced = int(value)
    except Exception:
        return None
    if coerced < 0:
        return None
    if coerced == 0 and not allow_zero:
        return None
    return coerced


def _configure_ttt_checkpoint_args(
    args: dict[str, Any],
    dataset_len: int,
    mc: ModelContext,
    *,
    context: str = "TTT",
    explicit_save_steps: Any = None,
    fallback_save_steps: Any = None,
) -> int | None:
    """Keep TTT artifacts light by default; final model/adapter saving is handled by the worker."""
    explicit_steps = _coerce_int(explicit_save_steps)
    if explicit_steps is None:
        explicit_steps = _coerce_int(mc.get("ttt_save_steps", "training", None))
    env_steps = _coerce_int(getattr(config, "SAVE_STEPS", None))
    intermediate_requested = _truthy(
        mc.get(
            "ttt_intermediate_checkpoints",
            "training",
            _env_lookup("ARC_TTT_INTERMEDIATE_CHECKPOINTS"),
        )
    )

    save_source = None
    save_default = None
    if explicit_steps is not None:
        save_default = explicit_steps
        save_source = "explicit TTT save_steps"
    elif env_steps is not None:
        save_default = env_steps
        save_source = "SAVE_STEPS"
    elif intermediate_requested:
        save_default = fallback_save_steps if fallback_save_steps is not None else mc.get("save_steps", "training", None)
        save_source = "ARC_TTT_INTERMEDIATE_CHECKPOINTS"

    if save_source is None:
        args.update({"save_steps": 0, "save_strategy": "no"})
        print(f"  • {context} intermediate checkpoints disabled; final adapter/model will still be saved.")
        return None

    save_steps = _determine_save_steps(dataset_len, args, save_default)
    args.update({"save_steps": save_steps, "save_strategy": "steps"})
    print(f"  • {context} checkpoint interval: every {save_steps} step(s) ({save_source})")
    return save_steps


def _build_ttt_oom_batch_backoff_args(
    args: dict[str, Any],
    exc: BaseException,
    mc: ModelContext,
    *,
    context: str = "TTT",
) -> dict[str, Any] | None:
    """Reduce per-device batch on OOM while preserving the effective batch size."""
    enabled = mc.get(
        "ttt_oom_batch_backoff",
        "training",
        _env_lookup("ARC_TTT_OOM_BATCH_BACKOFF"),
    )
    if enabled is None:
        enabled = "1"
    if not _truthy(enabled) or not _is_oom_like_error(exc):
        return None

    batch_size = (
        _coerce_int_value(args.get("per_device_train_batch_size"))
        or _coerce_int_value(args.get("train_batch_size"))
        or 1
    )
    grad_accum = _coerce_int_value(args.get("gradient_accumulation_steps")) or 1
    if batch_size <= 1:
        return None

    next_batch = max(1, batch_size // 2)
    if next_batch >= batch_size:
        return None
    accum_multiplier = max(1, math.ceil(batch_size / max(1, next_batch)))
    next_grad_accum = max(1, grad_accum * accum_multiplier)

    retry_args = dict(args)
    retry_args["per_device_train_batch_size"] = next_batch
    retry_args["train_batch_size"] = next_batch
    retry_args["gradient_accumulation_steps"] = next_grad_accum
    print(
        f"⚠️  {context} hit an OOM-like error; retrying with "
        f"per_device_train_batch_size={next_batch}, "
        f"gradient_accumulation_steps={next_grad_accum} "
        f"(was batch={batch_size}, grad_accum={grad_accum}).",
        file=sys.stderr,
        flush=True,
    )
    return retry_args


def _pretraining_requested(training_cfg: dict[str, Any] | None) -> bool:
    if not isinstance(training_cfg, dict):
        return False
    rearc_cfg = training_cfg.get("rearc_pretraining") or {}
    if isinstance(rearc_cfg, dict) and _truthy(rearc_cfg.get("enabled")):
        return True
    if _truthy(_env_lookup("RE_ARC_PRETRAIN")):
        return True
    hf_cfg = training_cfg.get("hf_pretraining")
    if isinstance(hf_cfg, dict) and _truthy(hf_cfg.get("enabled", False)):
        return True
    if training_cfg.get("pretrain_dir") or _env_lookup("PRETRAINING_DATA_DIR"):
        return True
    if (
        training_cfg.get("pretrain_file")
        or training_cfg.get("pretraining_file")
        or _env_lookup("PRETRAINING_DATA_FILE")
    ):
        return True
    return False


def _resolve_pretraining_steps(training_cfg: dict[str, Any]) -> int | None:
    candidates = (
        training_cfg.get("pretraining_steps"),
        os.environ.get("PRETRAINING_STEPS"),
        env_mod.PRETRAINING_STEPS_OVERRIDE,
    )
    for candidate in candidates:
        steps = env_mod.parse_pretraining_steps(candidate)
        if steps is not None:
            return steps
    return None


def _resolve_pretraining_record_limit(training_cfg: dict[str, Any], explicit_steps: int | None) -> int | None:
    candidates = (
        training_cfg.get("pretraining_examples"),
        _env_lookup("PRETRAINING_EXAMPLES"),
        training_cfg.get("pretraining_record_limit"),
        _env_lookup("PRETRAINING_RECORD_LIMIT"),
        env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
    )
    for candidate in candidates:
        limit = env_mod.parse_pretraining_examples(candidate)
        if limit is not None:
            return limit
    return explicit_steps


def _resolve_pretraining_seed(training_cfg: dict[str, Any]) -> int | None:
    for candidate in (training_cfg.get("pretraining_seed"), os.environ.get("PRETRAINING_SEED")):
        seed = _coerce_int(candidate, allow_zero=True)
        if seed is not None:
            return seed
    return None


def _normalize_power_sampling_config(model_settings: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(model_settings, dict):
        return None
    training_block = model_settings.get("training")
    if not isinstance(training_block, dict):
        return None
    cfg = training_block.get("power_sampling")
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return dict(cfg)
    if _truthy(cfg):
        return {"enabled": True}
    return None


def _resolve_pretrained_output_dir(base_dir: Path, model_basename: str, training_cfg: dict[str, Any]) -> Path:
    flat_flag = training_cfg.get("pretraining_flat_dir")
    if flat_flag is None:
        flat_flag = os.environ.get("PRETRAINING_FLAT_DIR")
    if _truthy(flat_flag):
        return base_dir

    subdir_override = training_cfg.get("pretraining_subdir")
    if isinstance(subdir_override, str) and subdir_override.strip():
        return base_dir / subdir_override.strip()

    return base_dir / model_basename


def _build_pretraining_dataset(
    records: list[dict[str, Any]],
    *,
    include_grid_features: bool | None = None,
):
    try:
        from datasets import Dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PretrainingLoadError("The 'datasets' package is required for pretraining but is not installed.") from exc

    prompts: list[str] = []
    answers: list[str] = []
    group_keys: list[str] = []
    saw_group_key = False
    difference_labels: list[list[int]] = []
    difference_targets: list[list[int]] = []
    saw_difference_map = False
    feature_rows: list[dict[str, Any] | None] = []
    saw_grid_features = False
    for record in records:
        prompt = record.get("prompt")
        answer = record.get("correct_answer")
        if prompt is None or answer is None:
            continue
        prompts.append(str(prompt))
        answers.append(str(answer))
        group_key = record.get("ttt_group_key")
        if group_key is None and isinstance(record.get("metadata"), dict):
            group_key = record["metadata"].get("ttt_group_key")
        group_key_text = str(group_key or "")
        if group_key_text:
            saw_group_key = True
        group_keys.append(group_key_text)
        labels = record.get("difference_map_labels")
        targets = record.get("difference_map_target_values")
        if not isinstance(labels, (list, tuple)) or not isinstance(targets, (list, tuple)):
            metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
            input_grid = record.get("input_grid", metadata.get("input_grid"))
            target_grid = record.get("output_grid", record.get("target_grid", metadata.get("target_grid")))
            derived = build_difference_map_metadata(input_grid, target_grid)
            labels = derived["difference_map_labels"]
            targets = derived["difference_map_target_values"]
        normalized_labels = [int(value) for value in labels]
        normalized_targets = [int(value) for value in targets]
        if normalized_labels and len(normalized_labels) == len(normalized_targets):
            saw_difference_map = True
        difference_labels.append(normalized_labels)
        difference_targets.append(normalized_targets)
        if include_grid_features:
            try:
                feature_metadata = build_grid_feature_metadata(input_grid, target_grid)
            except (TypeError, ValueError):
                feature_metadata = None
        else:
            feature_metadata = None
        feature_rows.append(feature_metadata)
        if feature_metadata is not None:
            saw_grid_features = True
    if not prompts:
        raise PretrainingLoadError("No valid prompt/correct_answer pairs found in pretraining data.")
    if include_grid_features is None:
        include_grid_features = True
    data: dict[str, list[str]] = {"prompt": prompts, "correct_answer": answers}
    if saw_group_key:
        data["ttt_group_key"] = group_keys
    if saw_difference_map:
        data["difference_map_labels"] = difference_labels
        data["difference_map_target_values"] = difference_targets
    if include_grid_features and saw_grid_features and all(row is not None for row in feature_rows):
        for column in sorted(GRID_FEATURE_COLUMNS):
            data[column] = [row[column] for row in feature_rows if row is not None]
    return Dataset.from_dict(data)


def _resolve_scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _get_setting(model_settings: dict, model_path: str, name: str, section: str | None = None, default=None):
    if section and section in model_settings and name in model_settings[section]:
        return _resolve_scalar(model_settings[section][name])
    if name in model_settings:
        return _resolve_scalar(model_settings[name])
    return _resolve_scalar(get_nested_setting(name, section, default, model_path))


def _select_mask_token_str(tokenizer) -> str:
    try:
        if hasattr(tokenizer, "mask_token") and tokenizer.mask_token:
            return str(tokenizer.mask_token)
        vocab = {}
        try:
            vocab = tokenizer.get_vocab() or {}
        except Exception:  # pragma: no cover - tokenizer quirks
            vocab = {}
        if "<mask>" in vocab:
            return "<mask>"
        if "<extra_id_0>" in vocab:
            return "<extra_id_0>"
    except Exception:  # pragma: no cover
        pass
    return "[MASK]"


def _mask_answer_text(
    ans: str,
    frac: float,
    add_confidence_masks: bool = False,
    *,
    tokenizer=None,
    mask_token_str: str | None = None,
) -> str:
    try:
        core = _prepare_answer_string(ans)
    except Exception as exc:
        print(f"[Refine] Warning: mask failed: {exc}", file=sys.stderr)
        return str(ans)

    try:
        if tokenizer is not None:
            masked = _mask_with_tokenizer(core, frac, tokenizer, mask_token_str)
        else:
            masked = _mask_with_words(core, frac)
        if add_confidence_masks:
            masked = f"[CONF=LOW] {masked}"
        return masked
    except Exception as exc:
        print(f"[Refine] Warning: mask failed: {exc}", file=sys.stderr)
        return ans


def _prepare_answer_string(ans: str) -> str:
    if not isinstance(ans, str):
        ans = str(ans)
    core = ans.strip()
    if core.endswith("."):
        core = core[:-1].rstrip()
    return core


def _mask_with_tokenizer(core: str, frac: float, tokenizer, mask_token_str: str | None) -> str:
    mask_tok = mask_token_str or _select_mask_token_str(tokenizer)
    tokens = tokenizer(core, return_offsets_mapping=True, add_special_tokens=False)
    offsets = tokens.get("offset_mapping") or []
    token_ids = tokens.get("input_ids") or []
    if not offsets:
        return core
    step = max(1, int(1 / frac)) if frac > 0 else len(offsets) + 1
    keep: list[str] = []
    for idx, offset in enumerate(offsets):
        span = core[offset[0] : offset[1]]
        if not span.strip() or len(token_ids) <= idx or frac <= 0:
            keep.append(span)
            continue
        if frac >= 1 or (idx % step == 0):
            keep.append(mask_tok)
        else:
            keep.append(span)
    return " ".join(keep)


def _mask_with_words(core: str, frac: float) -> str:
    words = core.split()
    if not words:
        return core
    if frac >= 1:
        return " ".join("[MASK]" for _ in words)
    replace_every = max(1, int(1 / frac)) if frac > 0 else len(words) + 1
    masked_words = ["[MASK]" if (i % replace_every == 0) else w for i, w in enumerate(words)]
    return " ".join(masked_words)


def _resolve_mask_fraction(refine_cfg: dict, default: float = 0.5) -> float:
    if refine_cfg is None:
        return default
    if "mask_fraction" in refine_cfg and refine_cfg.get("mask_fraction") is not None:
        try:
            return float(refine_cfg.get("mask_fraction"))
        except (TypeError, ValueError):
            pass
    start = refine_cfg.get("mask_frac_start")
    end = refine_cfg.get("mask_frac_end")
    try:
        if start is not None and end is not None:
            return float(start + end) / 2.0
        if start is not None:
            return float(start)
        if end is not None:
            return float(end)
    except (TypeError, ValueError):
        return default
    return default


def _normalize_window_tuple(value, default: tuple[int, ...] = (5, 4, 3, 2, 1)) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for v in value:
            try:
                iv = int(v)
            except (TypeError, ValueError):
                continue
            if iv > 0:
                out.append(iv)
        return tuple(out) if out else default
    try:
        iv = int(value)
        return (iv,) if iv > 0 else default
    except (TypeError, ValueError):
        return default


def _build_uncertainty_training_prompt(
    base_prompt: str,
    corrupted_answer: str,
    *,
    general_prefix: str = "",
    refine_prefix: str = "",
) -> str:
    base_with_prefix = ensure_general_prompt_prefix(base_prompt, general_prefix, refine_prefix)
    base = base_with_prefix.rstrip()
    prompt = f"{base} {SEP} {REFINE_ANSWER_PREFIX} {corrupted_answer} {FINAL_PREFIX}"
    prompt = re.sub(r"\s+", " ", prompt).strip()
    return ensure_refine_prompt_prefix(prompt, general_prefix, refine_prefix)


def _select_uncertainty_training_spans_for_row(
    row_len: int,
    budget: int,
    windows: tuple[int, ...],
    rng: random.Random,
) -> list[tuple[int, int]]:
    if row_len <= 0 or budget <= 0:
        return []
    viable = [w for w in windows if 0 < w <= row_len]
    if not viable:
        viable = [min(3, max(1, row_len))]
    selected: list[tuple[int, int]] = []
    covered = 0
    for window in viable:
        positions = list(range(0, row_len - window + 1))
        rng.shuffle(positions)
        for start in positions:
            end = start + window
            if any(start < e and end > s for s, e in selected):
                continue
            if covered + window > budget:
                continue
            selected.append((start, end))
            covered += window
            if covered >= budget:
                break
        if covered >= budget:
            break
    if not selected:
        start = rng.randrange(0, row_len)
        selected = [(start, min(row_len, start + 1))]
    selected.sort(key=lambda span: span[0])
    return selected


def _apply_sentinels_to_row_for_training(
    row_str: str,
    spans: list[tuple[int, int]],
    sentinel_id: int,
) -> tuple[str, list[str], int, int]:
    pieces: list[str] = []
    targets: list[str] = []
    cursor = 0
    masked_digits = 0
    base_id = sentinel_id
    for start, end in spans:
        chunk = row_str[cursor:start]
        if chunk:
            pieces.append(chunk)
        pieces.append(f" <extra_id_{sentinel_id}> ")
        targets.append(f"<extra_id_{sentinel_id}>")
        segment = row_str[start:end]
        if segment:
            targets.append(segment)
            masked_digits += len(segment)
        sentinel_id += 1
        cursor = end
    if cursor < len(row_str):
        pieces.append(row_str[cursor:])
    corrupted = re.sub(r"\s+", " ", "".join(pieces)).strip()
    if not corrupted:
        corrupted = " ".join(f"<extra_id_{base_id + idx}>" for idx in range(len(spans))).strip()
    return corrupted, targets, sentinel_id, masked_digits


def _build_uncertainty_training_example(
    grid_str: str,
    *,
    mask_frac: float,
    windows: tuple[int, ...],
    rng: random.Random,
) -> tuple[str, str] | None:
    rows = [row for row in grid_str.split(" ") if row != ""]
    if not rows:
        return None
    total_digits = sum(len(row) for row in rows)
    if total_digits == 0:
        return None

    mask_frac = max(1e-3, min(mask_frac, 0.9))
    total_budget = max(1, round(mask_frac * total_digits))
    remaining_budget = total_budget

    corrupted_rows: list[str] = []
    target_parts: list[str] = []
    sentinel_id = 0

    for _idx, row in enumerate(rows):
        row_len = len(row)
        if row_len == 0:
            corrupted_rows.append(row)
            continue
        if remaining_budget <= 0:
            # No budget left; keep row as-is
            corrupted_rows.append(row)
            continue
        desired_row_budget = max(1, round(mask_frac * row_len))
        row_budget = min(row_len, min(remaining_budget, desired_row_budget))
        spans = _select_uncertainty_training_spans_for_row(row_len, row_budget, windows, rng)
        corrupted_row, row_targets, sentinel_id, masked_in_row = _apply_sentinels_to_row_for_training(
            row, spans, sentinel_id
        )
        corrupted_rows.append(corrupted_row)
        target_parts.extend(row_targets)
        remaining_budget = max(0, remaining_budget - masked_in_row)

    if not target_parts:
        # Fallback: mask first digit of first non-empty row
        first_row = rows[0]
        if first_row:
            corrupted_rows[0] = "<extra_id_0>"
            target_parts = ["<extra_id_0>", first_row[0], "<extra_id_1>"]
            sentinel_id = 1
            return " ".join(corrupted_rows).strip(), " ".join(target_parts).strip()
        return None

    target_parts.append(f"<extra_id_{sentinel_id}>")
    corrupted_text = " ".join(filter(None, corrupted_rows))
    corrupted_text = re.sub(r"\s+", " ", corrupted_text).strip()
    target_text = " ".join(part.strip() for part in target_parts if part)
    target_text = re.sub(r"\s+", " ", target_text).strip()
    return corrupted_text, target_text


def _apply_refine_training_mask(ttt_items, refine_cfg: dict, *, rng: random.Random, train_prob: float):
    general_prefix = str(refine_cfg.get("_prompt_general_prefix") or "")
    refine_prefix = str(refine_cfg.get("_prompt_refine_prefix") or general_prefix)
    tok = None
    mask_frac = _resolve_mask_fraction(refine_cfg, 0.5)
    add_conf = bool(refine_cfg.get("add_confidence_masks"))
    tokenizer_path = refine_cfg.get("tokenizer_path")
    if tokenizer_path and not config.USE_FLAX:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[Refine] Unable to load tokenizer {tokenizer_path}: {exc}")
            tok = None
    mask_tok_str = _select_mask_token_str(tok) if tok is not None else None

    as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
    new_items = []
    for it in ttt_items:
        if as_dict:
            prompt = it.get("prompt")
            target = it.get("correct_answer") or it.get("target")
        else:
            prompt, target = it
        if target is None or rng.random() > train_prob:
            new_items.append(it)
            continue
        prompt = ensure_general_prompt_prefix(prompt, general_prefix, refine_prefix)
        draft = _mask_answer_text(
            target,
            mask_frac,
            add_confidence_masks=add_conf,
            tokenizer=tok,
            mask_token_str=mask_tok_str,
        )
        refine_prompt = build_refine_prompt(prompt, draft)
        refine_prompt = ensure_refine_prompt_prefix(refine_prompt, general_prefix, refine_prefix)
        if as_dict:
            ne = dict(it)
            ne["prompt"] = refine_prompt
            new_items.append(ne)
        else:
            new_items.append((refine_prompt, target))
    return new_items


def _apply_refine_training_span_corruption(
    ttt_items,
    refine_cfg: dict,
    *,
    rng: random.Random,
    train_prob: float,
    model_path: str,
    log_summary: bool = False,
):
    general_prefix = str(refine_cfg.get("_prompt_general_prefix") or "")
    refine_prefix = str(refine_cfg.get("_prompt_refine_prefix") or general_prefix)
    tokenizer_path = refine_cfg.get("tokenizer_path") or model_path
    try:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, trust_remote_code=True)
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[Refine] Unable to load tokenizer {tokenizer_path}: {exc}")
        return ttt_items

    settings = SpanCorruptionRefineSettings(
        steps=max(1, int(refine_cfg.get("iterative_steps", 8) or 8)),
        min_mask_pct=_coerce_pct(refine_cfg.get("mask_frac_start"), 60.0),
        max_mask_pct=_coerce_pct(refine_cfg.get("mask_frac_end"), 60.0),
        mean_span_len=int(refine_cfg.get("mean_span_len", 1) or 1),
        retry_p_factor=float(refine_cfg.get("retry_p_factor", 0.5) or 0.5),
        retry_p_floor=float(refine_cfg.get("retry_p_floor", 0.08) or 0.08),
        protect_header=bool(refine_cfg.get("protect_header", True)),
        answer_only=bool(refine_cfg.get("answer_only", True)),
        place_tag_after_prefix=bool(refine_cfg.get("place_tag_after_prefix", True)),
        use_time_tag=bool(refine_cfg.get("use_time_tag", True)),
        timestep_prefix=str(refine_cfg.get("timestep_prefix", "diff_t=") or "diff_t="),
    )

    as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
    new_items: list = []
    sample_prompt: str | None = None
    for it in ttt_items:
        if as_dict:
            prompt = it.get("prompt")
            target = it.get("correct_answer") or it.get("target")
        else:
            prompt, target = it
        if target is None or rng.random() > train_prob:
            new_items.append(it)
            continue
        prompt = ensure_general_prompt_prefix(prompt, general_prefix, refine_prefix)

        np_rng = np.random.default_rng(rng.randint(0, 1 << 32))
        example = build_scr_training_example(prompt, target, tokenizer, settings, rng=np_rng)
        if example is None:
            new_items.append(it)
            continue
        refine_prompt, target_text = example
        refine_prompt = ensure_refine_prompt_prefix(refine_prompt, general_prefix, refine_prefix)
        if as_dict:
            ne = dict(it)
            ne["prompt"] = refine_prompt
            ne["target"] = target_text
            ne["correct_answer"] = target_text
            new_items.append(ne)
        else:
            new_items.append((refine_prompt, target_text))
        if sample_prompt is None:
            sample_prompt = refine_prompt

    if log_summary:
        print(
            " 🔧 SCR refine config:"
            f" steps={settings.steps}"
            f" mask={settings.min_mask_pct:.1f}->{settings.max_mask_pct:.1f}%"
            f" mean_span={settings.mean_span_len}"
            f" protect_header={settings.protect_header}"
            f" answer_only={settings.answer_only}"
            f" place_tag_after_prefix={settings.place_tag_after_prefix}"
            f" use_time_tag={settings.use_time_tag}"
        )
        if sample_prompt:
            print("    Sample refined prompt:")
            print(f"    {sample_prompt}")

    return new_items


def _apply_refine_training_uncertainty(ttt_items, refine_cfg: dict, *, rng: random.Random, train_prob: float):
    unc_cfg = refine_cfg.get("uncertainty") or {}
    mask_frac = float(
        unc_cfg.get("train_mask_frac", unc_cfg.get("max_mask_frac", _resolve_mask_fraction(refine_cfg, 0.18)))
    )
    mask_frac = max(1e-3, min(mask_frac, 0.9))
    windows_raw = unc_cfg.get("train_windows") or unc_cfg.get("windows") or (5, 4, 3, 2, 1)
    windows = _normalize_window_tuple(windows_raw)

    general_prefix = str(refine_cfg.get("_prompt_general_prefix") or "")
    refine_prefix = str(refine_cfg.get("_prompt_refine_prefix") or general_prefix)
    as_dict = isinstance(ttt_items, list) and ttt_items and isinstance(ttt_items[0], dict)
    new_items = []
    for it in ttt_items:
        if as_dict:
            prompt = it.get("prompt")
            target = it.get("correct_answer") or it.get("target")
        else:
            prompt, target = it
        if target is None or rng.random() > train_prob:
            new_items.append(it)
            continue
        prompt = ensure_general_prompt_prefix(prompt, general_prefix, refine_prefix)
        grid = output_to_grid(target)
        if grid is None:
            new_items.append(it)
            continue
        grid_str = grid_to_string(grid)
        example = _build_uncertainty_training_example(
            grid_str,
            mask_frac=mask_frac,
            windows=windows,
            rng=rng,
        )
        if example is None:
            new_items.append(it)
            continue
        corrupted, target_text = example
        refine_prompt = _build_uncertainty_training_prompt(
            prompt,
            corrupted,
            general_prefix=general_prefix,
            refine_prefix=refine_prefix,
        )
        if as_dict:
            ne = dict(it)
            ne["prompt"] = refine_prompt
            ne["target"] = target_text
            ne["correct_answer"] = target_text
            new_items.append(ne)
        else:
            new_items.append((refine_prompt, target_text))
    return new_items


def apply_refine_training(ttt_items, model_path_for_config: str):
    try:
        model_settings = config.MODEL_SETTINGS.get(model_path_for_config, {})
        refine_cfg = model_settings.get("training", {}).get("refine", {})
        if not refine_cfg or not refine_cfg.get("enabled"):
            return ttt_items
        prompt_general_prefix, prompt_refine_prefix = _get_prompt_prefixes_for_model(model_path_for_config)
        refine_cfg = dict(refine_cfg)
        refine_cfg["_prompt_general_prefix"] = prompt_general_prefix
        refine_cfg["_prompt_refine_prefix"] = prompt_refine_prefix
        train_prob = float(refine_cfg.get("train_prob", 1.0) or 0.0)
        train_prob = min(max(train_prob, 0.0), 1.0)
        seed = refine_cfg.get("seed")
        rng = random.Random(seed if isinstance(seed, int) else 0)
        mode_raw = refine_cfg.get("mode") or refine_cfg.get("strategy") or "mask"
        mode = str(mode_raw).strip().lower()
        if mode in {"span_corruption", "scr", "span-corruption"}:
            return _apply_refine_training_span_corruption(
                ttt_items,
                refine_cfg,
                rng=rng,
                train_prob=train_prob,
                model_path=model_path_for_config,
                log_summary=True,
            )
        if mode in {"uncertainty", "uncertainty_guided", "uncertainty-guided", "percentile"}:
            return _apply_refine_training_uncertainty(ttt_items, refine_cfg, rng=rng, train_prob=train_prob)
        return _apply_refine_training_mask(ttt_items, refine_cfg, rng=rng, train_prob=train_prob)
    except Exception as exc:
        if getattr(config, "DEBUG_MODE", False) or getattr(config, "VERBOSE_LOGGING", False):
            traceback.print_exc()
        print(f"[Refine] Warning: refine training transformation failed: {exc}", file=sys.stderr)
        return ttt_items


def select_refine_after_vote_source(model_paths: list[str], model_settings: dict) -> tuple[str | None, dict]:
    best = None
    best_priority = -1
    best_cfg = {}
    for path in model_paths:
        cfg = model_settings.get(path, {}) or {}
        refine_cfg = (cfg.get("inference", {}) or {}).get("refine", {}).get("after_vote", {}) or (cfg.get("inference", {}) or {}).get("refine_after_vote", {})
        if refine_cfg.get("enabled"):
            priority = refine_cfg.get("priority", 0)
            if priority > best_priority:
                best = path
                best_priority = priority
                best_cfg = refine_cfg
    if best is None and model_paths:
        default_path = model_paths[0]
        cfg = model_settings.get(default_path, {}) or {}
        refine_cfg = (cfg.get("inference", {}) or {}).get("refine", {}).get("after_vote", {}) or (cfg.get("inference", {}) or {}).get("refine_after_vote", {})
        return default_path, refine_cfg
    return best, best_cfg


def resolve_refine_model_path(rfv_cfg: dict, default_model_path: str) -> str:
    """Select which model path to use for refine-after-vote.
    Preference order:
      1) rfv_cfg['model_path'] if provided and not 'reload'
      2) config.RELOAD_PATH if it appears to contain a saved model
      3) default_model_path
    """
    mp = (rfv_cfg or {}).get("model_path")
    if isinstance(mp, str) and mp.strip() and mp.strip().lower() != "reload":
        return mp
    try:
        saved_files = ["config.json", "pytorch_model.bin", "model.safetensors", "pytorch_model.safetensors", "model.bin"]
        if os.path.isdir(config.RELOAD_PATH) and any(os.path.exists(os.path.join(config.RELOAD_PATH, f)) for f in saved_files):
            return config.RELOAD_PATH
    except Exception:
        pass
    return default_model_path


def refine_after_vote_enhancement(
    aggregated_predictions: dict,
    all_task_data: dict,
    refine_model_path: str,
    *,
    top_k: int = 1,
    steps: int = 2,
    rfv_settings: dict | None = None,
):
    rfv_settings = rfv_settings or {}
    if not aggregated_predictions:
        return None

    def _coerce_bool(value, default=False):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    try:
        from .inference_worker import get_model  # type: ignore
        from .grid_utils import makeprompt, is_grid
    except ImportError as exc:
        print(f"[Refine-After-Vote] Required modules unavailable ({exc}); skipping.")
        return None

    model, tokenizer, device = get_model(
        refine_model_path,
        rank=0,
        use_torch_compile=False,
        model_type="seq2seq",
        is_causal_lm=False,
        tokenizer_dropout_enabled=False,
        tokenizer_dropout_rate=0.0,
        attn_implementation=None,
    )
    model.eval()

    prompt_general_prefix, prompt_refine_prefix = _get_prompt_prefixes_for_model(refine_model_path)
    prompt_format = str(
        getattr(config, "MODEL_SETTINGS", {}).get(refine_model_path, {}).get("general", {}).get("prompt_format") or "legacy"
    ).lower()

    default_settings = SpanCorruptionRefineSettings(steps=steps, top_k=max(1, int(top_k)))
    min_mask = _coerce_pct(rfv_settings.get("mask_frac_start"), default_settings.min_mask_pct)
    max_mask = _coerce_pct(rfv_settings.get("mask_frac_end"), default_settings.max_mask_pct)
    retry_factor = float(rfv_settings.get("retry_p_factor", default_settings.retry_p_factor))
    retry_floor = float(rfv_settings.get("retry_p_floor", default_settings.retry_p_floor))
    batch_size = int(rfv_settings.get("batch_size", default_settings.batch_size))

    refine_settings = SpanCorruptionRefineSettings(
        steps=max(1, steps),
        top_k=max(1, int(top_k)),
        min_mask_pct=min_mask,
        max_mask_pct=max_mask,
        schedule=str(rfv_settings.get("schedule", default_settings.schedule) or default_settings.schedule).strip().lower(),
        mean_span_len=int(rfv_settings.get("mean_span_len", default_settings.mean_span_len)),
        protect_header=_coerce_bool(rfv_settings.get("protect_header", default_settings.protect_header)),
        answer_only=_coerce_bool(rfv_settings.get("answer_only", default_settings.answer_only)),
        place_tag_after_prefix=_coerce_bool(
            rfv_settings.get("place_tag_after_prefix", default_settings.place_tag_after_prefix)
        ),
        use_time_tag=_coerce_bool(rfv_settings.get("use_time_tag", default_settings.use_time_tag)),
        retry_p_factor=retry_factor,
        retry_p_floor=retry_floor,
        max_gen_tokens_default=int(
            rfv_settings.get("max_gen_tokens_default", default_settings.max_gen_tokens_default)
        ),
        batch_size=batch_size,
        debug=_coerce_bool(rfv_settings.get("debug", False)),
        show_raw_generations=_coerce_bool(rfv_settings.get("show_raw_generations", False)),
        max_input_length=int(rfv_settings.get("max_input_length", default_settings.max_input_length)),
    )

    replace_original = _coerce_bool(rfv_settings.get("replace_original"), False)

    num_beams = int(rfv_settings.get("num_beams", 1))
    sampling_top_k = _safe_int(rfv_settings.get("top_k_sampling"), None)
    sampling_top_p = _safe_float(rfv_settings.get("top_p"), None)
    sampling_temperature = _safe_float(rfv_settings.get("temperature"), 0.0)
    generation_kwargs = {
        "num_beams": num_beams,
        "do_sample": num_beams <= 1,
    }
    if generation_kwargs["do_sample"]:
        if sampling_temperature and sampling_temperature > 0:
            generation_kwargs["temperature"] = sampling_temperature
        if sampling_top_k and sampling_top_k > 0:
            generation_kwargs["top_k"] = sampling_top_k
        if sampling_top_p and 0.0 < sampling_top_p < 1.0:
            generation_kwargs["top_p"] = sampling_top_p

    task_keys: list[str] = []
    prompts: list[str] = []
    grid_candidates: list[list[list[int]]] = []

    for task_key, predictions in aggregated_predictions.items():
        task = all_task_data.get(task_key)
        if not task:
            continue
        prompt_raw = makeprompt(task, style=prompt_format)
        prompt_prefixed = ensure_general_prompt_prefix(prompt_raw, prompt_general_prefix, prompt_refine_prefix).rstrip()
        prompt = (
            prompt_prefixed
            if prompt_style_uses_compact_suffix(prompt_format)
            else f"{prompt_prefixed} "
        )
        uniques: list[list[int]] = []
        for grid in predictions:
            if is_grid(grid) and grid not in uniques:
                uniques.append(grid)
            if len(uniques) >= top_k:
                break
        if not uniques:
            continue
        task_keys.append(task_key)
        prompts.append(prompt)
        grid_candidates.append(uniques)

    if not prompts:
        return None

    refined_grids, stats = refine_grid_predictions(
        model,
        tokenizer,
        device,
        prompts,
        grid_candidates,
        settings=refine_settings,
        generation_kwargs=generation_kwargs,
    )

    for idx, task_key in enumerate(task_keys):
        refined_list = refined_grids[idx] if idx < len(refined_grids) else []
        originals = grid_candidates[idx] if idx < len(grid_candidates) else []
        if not refined_list:
            continue
        existing = aggregated_predictions.setdefault(task_key, [])
        for cand_idx, grid in enumerate(refined_list):
            if not is_grid(grid):
                continue
            orig_grid = originals[cand_idx] if cand_idx < len(originals) else None
            if replace_original and orig_grid is not None:
                try:
                    pos = next(i for i, g in enumerate(existing) if g == orig_grid)
                except StopIteration:
                    pos = None
                if pos is not None:
                    if existing[pos] != grid:
                        existing[pos] = grid
                    continue
            if grid not in existing:
                existing.append(grid)

    return stats


def _apply_persistent_overrides(is_kaggle: bool) -> None:
    cfg_file = "/kaggle/working/notebook_config.json" if is_kaggle else "notebook_config.json"
    if os.path.exists(cfg_file):
        try:
            with open(cfg_file) as f:
                persistent = json.load(f)
            if "DATA_PATH" in persistent:
                config.DATA_PATH = persistent["DATA_PATH"]
                print(f"📁 Applied persistent DATA_PATH: {persistent['DATA_PATH']}")
        except Exception as exc:
            print(f"⚠️ Failed to load persistent config: {exc}")
    if os.getenv("ARC_DATA_PATH"):
        config.DATA_PATH = os.getenv("ARC_DATA_PATH")
        print(f"🌍 Applied environment DATA_PATH: {os.getenv('ARC_DATA_PATH')}")
    mp_env = os.getenv("MODEL_PATHS")
    if mp_env:
        try:
            mps = (
                json.loads(mp_env)
                if mp_env.strip().startswith("[")
                else [p.strip() for p in mp_env.split(",") if p.strip()]
            )
            if mps:
                config.MODEL_PATHS[:] = mps
                print(f"🌍 Applied environment MODEL_PATHS: {config.MODEL_PATHS}")
        except Exception as exc:
            print(f"⚠️ Failed to parse MODEL_PATHS env var: {exc}")


_TRUEY_FLAG_VALUES = {"true", "1", "yes", "t", "y", "on"}
_FALSEY_FLAG_VALUES = {"false", "0", "no", "f", "n", "off"}
def _enable_test_mode_and_overrides(reason: str) -> None:
    os.environ["TEST_MODE"] = "true"
    config.TEST_MODE = True
    preserve_model_item_targets = os.getenv("ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    for mpath in config.MODEL_SETTINGS:
        if "training" in config.MODEL_SETTINGS[mpath]:
            tr = config.MODEL_SETTINGS[mpath]["training"]
            if not preserve_model_item_targets:
                tr["target_total_ttt_items"] = config.TEST_MODE_TTT_ITEMS
        if "inference" in config.MODEL_SETTINGS[mpath]:
            if not preserve_model_item_targets:
                config.MODEL_SETTINGS[mpath]["inference"]["target_total_inference_items"] = (
                    config.TEST_MODE_INFERENCE_ITEMS
                )
    config.DATA_PATH = config.get_data_path()
    print(f"🧪 TEST_MODE enabled ({reason})")
    if preserve_model_item_targets:
        print("🧪 TEST_MODE preserving model-specific TTT/AIRV item targets")


def _maybe_enable_test_mode_via_env_or_taskid() -> None:
    env_flag = os.getenv("TEST_MODE")
    if getattr(config, "IS_KAGGLE", False):
        rerun_flag = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
        if rerun_flag is not None and rerun_flag.strip().lower() in _TRUEY_FLAG_VALUES:
            if env_flag is not None and env_flag.strip().lower() in _TRUEY_FLAG_VALUES:
                print("Kaggle competition rerun detected; forcing TEST_MODE=false despite TEST_MODE env var.")
            os.environ["TEST_MODE"] = "false"
            config.TEST_MODE = False
            config.DATA_PATH = config.get_data_path()
            return
        if rerun_flag is not None and rerun_flag.strip().lower() in _FALSEY_FLAG_VALUES:
            _enable_test_mode_and_overrides("KAGGLE_IS_COMPETITION_RERUN=false")
            return

    if env_flag is not None:
        normalized_env_flag = env_flag.strip().lower()
        if normalized_env_flag in _TRUEY_FLAG_VALUES:
            _enable_test_mode_and_overrides("env var")
            return
        if normalized_env_flag not in _FALSEY_FLAG_VALUES:
            return

    if getattr(config, "IS_KAGGLE", False):
        rerun_flag = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
        if rerun_flag is not None:
            normalized_rerun_flag = rerun_flag.strip().lower()
            if normalized_rerun_flag in _TRUEY_FLAG_VALUES:
                return
            if normalized_rerun_flag in _FALSEY_FLAG_VALUES:
                _enable_test_mode_and_overrides("KAGGLE_IS_COMPETITION_RERUN=false")
                return

        normalized_env_flag = (env_flag or "").strip().lower()
        if normalized_env_flag in _FALSEY_FLAG_VALUES:
            config.TEST_MODE = False
            config.DATA_PATH = config.get_data_path()
            print("Kaggle public run with explicit TEST_MODE=false; using evaluation split.")
            return
        if normalized_env_flag in _TRUEY_FLAG_VALUES:
            _enable_test_mode_and_overrides("explicit TEST_MODE=true")
            return

        _enable_test_mode_and_overrides("public Kaggle visible run")
        return

    detect_id_flag = os.getenv("DETECT_TEST_MODE_ID")
    if detect_id_flag is not None and detect_id_flag.strip().lower() in _FALSEY_FLAG_VALUES:
        return


def build_inference_settings(model_settings: dict, model_path: str, airv_enabled: bool) -> dict:
    settings = {}
    settings.update(_collect_base_inference_settings(model_settings, model_path, airv_enabled))
    settings.update(_collect_preview_settings(model_settings, model_path))
    settings.update(_collect_refine_settings(model_settings))
    general_prefix, refine_prefix = _get_prompt_prefixes_for_model(model_path)
    general_settings = model_settings.get("general", {}) if isinstance(model_settings, dict) else {}
    if isinstance(general_settings, dict) and general_settings:
        settings["general_settings_override"] = copy.deepcopy(general_settings)
        if settings.get("disable_unsloth_import"):
            settings["general_settings_override"]["fast_backend"] = "transformers"
        if "inference_load_in_4bit" in settings:
            bnb_cfg = copy.deepcopy(settings["general_settings_override"].get("bitsandbytes") or {})
            inference_load_in_4bit = bool(settings.get("inference_load_in_4bit"))
            bnb_cfg["enabled"] = inference_load_in_4bit
            bnb_cfg["load_in_4bit"] = inference_load_in_4bit
            if not inference_load_in_4bit:
                bnb_cfg["load_in_8bit"] = False
                torch_dtype = str(settings.get("inference_torch_dtype") or "bfloat16").strip()
                if torch_dtype:
                    settings["general_settings_override"]["torch_dtype"] = torch_dtype
            settings["general_settings_override"]["bitsandbytes"] = bnb_cfg
    prompt_format = str((general_settings or {}).get("prompt_format") or "legacy")
    settings["prompt_general_prefix"] = general_prefix
    settings["prompt_refine_prefix"] = refine_prefix
    settings["prompt_format"] = prompt_format
    inference_block = model_settings.get("inference") if isinstance(model_settings, dict) else {}
    giotto_cfg = None
    if isinstance(inference_block, dict):
        giotto_cfg = inference_block.get("giotto") or inference_block.get("giotti")
    if isinstance(giotto_cfg, dict) and giotto_cfg:
        settings["giotto"] = copy.deepcopy(giotto_cfg)
        settings["giotto_enabled"] = bool(giotto_cfg.get("enabled"))
        settings["disable_task_sharding"] = bool(giotto_cfg.get("disable_task_sharding", True))
        settings["force_single_worker"] = bool(giotto_cfg.get("force_single_worker", True))

    solutions_path = get_solutions_path(config.DATA_PATH)
    if solutions_path:
        settings["solutions_path"] = solutions_path
    return settings


def _collect_base_inference_settings(model_settings: dict, model_path: str, airv_enabled: bool) -> dict[str, Any]:
    base_settings: dict[str, Any] = {}
    inference_keys = [
        "eval_batch_size",
        "num_beams",
        "num_return_sequences",
        "top_k",
        "top_p",
        "temperature",
        "max_generation_length",
        "generation_use_cache",
        "use_dynamic_batching",
        "max_tokens_per_batch",
        "dynamic_max_batch_size",
        "use_mixed_precision_inference",
        "use_diverse_beam_search",
        "diverse_num_groups",
        "diverse_penalty",
        # Refinement / TRM (inference_worker.py)
        "refine_mode",
        "trm",
        "grid_features",
        "legacy_output_metadata",
        "lbr",
        "generation_mode",
        "diffusion_steps",
        "diffusion_eps",
        "diffusion_alg",
        "diffusion_alg_temp",
        "llada_block_length",
        "llada_remasking",
        "llada_cfg_scale",
        "llada_mask_token_id",
        "llada_logits_eos_inf",
        "llada_confidence_eos_eot_inf",
        "coda_quality_profile",
        "coda_quality_presets",
        "dfs_min_prob",
        "dfs_min_prob_greedy",
        "dfs_max_expansions",
        "dfs_suppress_tokens",
        "nvarc_notebook_dfs_fallback_mode",
        "nvarc_notebook_rerank_enabled",
        "nvarc_notebook_rerank_candidates",
        "nvarc_notebook_num_guesses",
        "nvarc_notebook_rerank_emit_candidates",
        "nvarc_notebook_selection_algorithm",
        "nvarc_notebook_rerank_score_mode",
        "symbolic_filters",
        "symbolic_filtering",
        "symbolic_filters_enabled",
        "symbolic_filters_fallback_enabled",
        "symbolic_filter_rules",
        "disable_unsloth_import",
        "inference_load_in_4bit",
        "inference_torch_dtype",
        "mc_dropout",
        "mc_dropout_enabled",
        "mc_dropout_passes",
        "mc_dropout_seed",
        "force_single_char_decoding",
        "single_char_allowed_chars",
        "single_char_min_new_tokens",
    ]
    for key in inference_keys:
        value = _get_setting(model_settings, model_path, key, "inference")
        if value is not None:
            base_settings[key] = value

    max_input_len = _get_setting(model_settings, model_path, "max_input_length", "general")
    if max_input_len is not None:
        base_settings["max_input_length"] = max_input_len
    max_length = _get_setting(model_settings, model_path, "max_length", "general")
    if max_length is not None:
        base_settings["max_length"] = max_length
    left_truncation = _get_setting(model_settings, model_path, "left_truncation", "general")
    if left_truncation is not None:
        base_settings["left_truncation"] = bool(left_truncation)
    coda_enabled = _get_setting(model_settings, model_path, "coda_enabled", "general")
    if coda_enabled is not None:
        base_settings["coda_enabled"] = coda_enabled
    dream_enabled = _get_setting(model_settings, model_path, "dream_enabled", "general")
    if dream_enabled is not None:
        base_settings["dream_enabled"] = dream_enabled

    base_settings.update(
        {
            "use_torch_compile": _get_setting(model_settings, model_path, "use_torch_compile", "training", False),
            "expand_factor": config.EXPAND_FACTOR if airv_enabled else 0.0,
            "prune_factor": config.PRUNE_FACTOR if airv_enabled else 0.0,
        }
    )
    return base_settings


def _collect_preview_settings(model_settings: dict, model_path: str) -> dict[str, Any]:
    preview_settings: dict[str, Any] = {}
    preview_keys = [
        "preview_interval_batches",
        "preview_max_samples",
        "preview_include_prompt_snippet",
        "preview_show_terminal_grid",
        "preview_snippet_chars",
        "preview_prompt_chars",
        "preview_all_ranks",
    ]
    for key in preview_keys:
        value = _get_setting(model_settings, model_path, key, "inference")
        if value is not None:
            preview_settings[key] = value
    return preview_settings


def _safe_int(value, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_pct(value, default_pct: float) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default_pct
    if val <= 1.0:
        return val * 100.0
    return val


def _collect_refine_settings(model_settings: dict) -> dict[str, Any]:
    try:
        training_block, inference_block = _extract_refine_blocks(model_settings)
        combined = {**training_block, **inference_block}
        if not combined:
            return {}

        refine_settings = _build_refine_core_settings(combined)
        return refine_settings
    except Exception:  # pragma: no cover - defensive against malformed configs
        return {}


def _extract_refine_blocks(model_settings: dict) -> tuple[dict[str, Any], dict[str, Any]]:
    training_block = (model_settings.get("training", {}) or {}).get("refine", {}) or {}
    inference_block = (model_settings.get("inference", {}) or {}).get("refine", {}) or {}
    if isinstance(inference_block, dict) and "during" in inference_block:
        during_cfg = inference_block.get("during") or {}
    else:
        during_cfg = inference_block if isinstance(inference_block, dict) else {}
    training_dict = training_block if isinstance(training_block, dict) else {}
    during_dict = during_cfg if isinstance(during_cfg, dict) else {}
    return training_dict, during_dict


def _build_refine_core_settings(combined: dict[str, Any]) -> dict[str, Any]:
    refine_settings: dict[str, Any] = {}
    enabled_val = combined.get("enabled")
    if enabled_val is None and "refine_during_inference" in combined:
        enabled_val = combined.get("refine_during_inference")
    if enabled_val is not None:
        refine_settings["use_refine_predict"] = bool(enabled_val)

    steps_val = combined.get("iterative_steps", combined.get("steps"))
    if steps_val is not None:
        refine_settings["refine_steps"] = steps_val
    if "top_k" in combined:
        refine_settings["refine_top_k"] = combined.get("top_k")

    key_map = {
        "mask_frac_start": "refine_mask_frac_start",
        "mask_frac_end": "refine_mask_frac_end",
        "mean_span_len": "refine_mean_span_len",
        "retry_p_factor": "refine_retry_p_factor",
        "retry_p_floor": "refine_retry_p_floor",
        "batch_size": "refine_batch_size",
        "schedule": "refine_schedule",
        "protect_header": "refine_protect_header",
        "answer_only": "refine_answer_only",
        "place_tag_after_prefix": "refine_place_tag_after_prefix",
        "use_time_tag": "refine_use_time_tag",
        "max_gen_tokens_default": "refine_max_gen_tokens_default",
        "max_input_length": "refine_max_input_length",
        "show_raw_generations": "refine_show_raw_generations",
        "debug": "refine_debug",
        "replace_original": "refine_replace_original",
        "always_use_original": "refine_always_use_original",
    }
    for src_key, dst_key in key_map.items():
        if src_key in combined and combined[src_key] is not None:
            refine_settings[dst_key] = combined[src_key]
    return refine_settings


def log_empty_output_sample(task_key, aug_idx, text_idx, model_name, mp_inference, raw_text, prompt, context=""):
    try:
        logger = get_session_logger()
        if logger is None:
            return
        logger.log_empty_output_sample(
            task_id=task_key,
            augmentation_index=aug_idx,
            text_index=text_idx,
            model_name=model_name,
            used_mixed_precision=mp_inference,
            raw_text=raw_text,
            prompt_snippet=prompt[:500],
            context=context,
        )
    except Exception as exc:
        print(f"⚠️ Failed to log empty sample: {exc}")


def _challenge_id_from_task_key(task_key: str) -> str:
    head, sep, tail = str(task_key).rpartition("_")
    return head if sep and tail.isdigit() else str(task_key)


def _preview_text(value: Any, max_chars: int = 240) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.replace("\r", " ").replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _ensure_task_postprocess_debug(store: dict[str, dict[str, Any]], task_key: str) -> dict[str, Any]:
    entry = store.setdefault(
        task_key,
        {
            "challenge_id": _challenge_id_from_task_key(task_key),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
            "zero_length_outputs": 0,
            "parse_failed_outputs": 0,
            "invalid_decoded_outputs": 0,
            "notebook_timed_out": False,
            "timeout_reason": "",
            "timeout_elapsed_seconds": None,
            "samples": [],
        },
    )
    return entry


def _record_task_failure_sample(
    task_debug: dict[str, Any],
    *,
    stage: str,
    aug_idx: int,
    text_idx: int,
    raw_text: Any,
    prompt: Any,
    decoder: Any | None = None,
    parsed: Any | None = None,
    max_samples: int = 3,
) -> None:
    samples = task_debug.setdefault("samples", [])
    if len(samples) >= max_samples:
        return
    sample: dict[str, Any] = {
        "stage": stage,
        "augmentation_index": aug_idx,
        "text_index": text_idx,
        "raw_text_preview": _preview_text(raw_text),
        "prompt_preview": _preview_text(prompt),
    }
    if decoder is not None:
        sample["decoder_preview"] = _preview_text(decoder)
    if parsed is not None:
        sample["parsed_preview"] = _preview_text(parsed)
    samples.append(sample)


def _build_task_coverage_details(
    loaded_task_keys: list[str],
    aggregated_predictions: dict[str, list[Any]],
    task_postprocess_debug: dict[str, dict[str, Any]],
    scoring_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scoring = scoring_result if isinstance(scoring_result, dict) else {}
    task_results = scoring.get("task_results") or []
    attempted_ids = {str(row.get("task_id")) for row in task_results if isinstance(row, dict) and row.get("attempted")}
    vote_metadata = scoring.get("vote_metadata") or {}

    per_task: dict[str, dict[str, Any]] = {}
    for task_key in loaded_task_keys:
        challenge_id = _challenge_id_from_task_key(task_key)
        entry = per_task.setdefault(
            challenge_id,
            {
                "task_id": challenge_id,
                "task_keys": [],
                "raw_outputs": 0,
                "parsed_outputs": 0,
                "valid_outputs": 0,
                "final_prediction_count": 0,
                "zero_length_outputs": 0,
                "parse_failed_outputs": 0,
            "invalid_decoded_outputs": 0,
            "notebook_timed_out": False,
            "timeout_reason": "",
            "timeout_elapsed_seconds": None,
            "vote_metadata_present": False,
            "notebook_written_prediction_files": 0,
            "notebook_decoded_prediction_groups": 0,
                "samples": [],
            },
        )
        entry["task_keys"].append(task_key)
        debug_entry = task_postprocess_debug.get(task_key) or {}
        for key in (
            "raw_outputs",
            "parsed_outputs",
            "valid_outputs",
            "zero_length_outputs",
            "parse_failed_outputs",
            "invalid_decoded_outputs",
        ):
            entry[key] += int(debug_entry.get(key) or 0)
        entry["final_prediction_count"] += len(aggregated_predictions.get(task_key) or [])
        if task_key in vote_metadata:
            entry["vote_metadata_present"] = True
        entry["notebook_written_prediction_files"] += int(debug_entry.get("notebook_written_prediction_files") or 0)
        entry["notebook_decoded_prediction_groups"] += int(debug_entry.get("notebook_decoded_prediction_groups") or 0)
        entry["notebook_timed_out"] = bool(entry.get("notebook_timed_out")) or bool(debug_entry.get("notebook_timed_out"))
        if debug_entry.get("timeout_reason") and not entry.get("timeout_reason"):
            entry["timeout_reason"] = str(debug_entry.get("timeout_reason"))
        if debug_entry.get("timeout_elapsed_seconds") is not None and entry.get("timeout_elapsed_seconds") is None:
            entry["timeout_elapsed_seconds"] = debug_entry.get("timeout_elapsed_seconds")
        for sample in debug_entry.get("samples") or []:
            if len(entry["samples"]) >= 3:
                break
            sample_copy = dict(sample)
            sample_copy.setdefault("task_key", task_key)
            entry["samples"].append(sample_copy)

    unattempted_task_ids: list[str] = []
    unattempted_task_details: list[dict[str, Any]] = []
    attempted_task_ids: list[str] = []
    reason_summary: dict[str, int] = {}
    task_result_map: dict[str, dict[str, Any]] = {}
    for row in task_results:
        if not isinstance(row, dict):
            continue
        task_id = row.get("task_id")
        if task_id is None:
            continue
        task_result_map[str(task_id)] = row
    for task_id in sorted(per_task.keys()):
        detail = per_task[task_id]
        attempted = task_id in attempted_ids or detail["final_prediction_count"] > 0
        detail["attempted"] = attempted
        if attempted:
            detail["stage"] = "attempted"
            attempted_task_ids.append(task_id)
            continue
        if detail.get("notebook_timed_out"):
            stage = "timed_out"
        elif detail["raw_outputs"] <= 0:
            if detail["notebook_written_prediction_files"] > 0 or detail["notebook_decoded_prediction_groups"] > 0:
                stage = "no_notebook_decoded_output"
            else:
                stage = "no_notebook_output_files"
        elif detail["parsed_outputs"] <= 0:
            stage = "all_parse_failed"
        elif detail["valid_outputs"] <= 0:
            stage = "no_valid_prediction"
        elif detail["final_prediction_count"] <= 0:
            stage = "no_final_prediction"
        else:
            stage = "unattempted_unknown"
        detail["stage"] = stage
        unattempted_task_ids.append(task_id)
        unattempted_task_details.append(detail)
        reason_summary[stage] = reason_summary.get(stage, 0) + 1

    item_result_map: dict[str, dict[str, Any]] = {}
    for row in scoring.get("item_results") or []:
        if not isinstance(row, dict):
            continue
        task_id = row.get("task_id")
        item_index = row.get("item_index")
        if task_id is None or item_index is None:
            continue
        item_result_map[f"{task_id}_{item_index}"] = row

    per_item: dict[str, dict[str, Any]] = {}
    unattempted_item_ids: list[str] = []
    unattempted_item_details: list[dict[str, Any]] = []
    unattempted_item_reason_summary: dict[str, int] = {}
    timed_out_item_ids: list[str] = []

    def item_debug_for(item_key: str, task_id: str) -> dict[str, Any]:
        direct = task_postprocess_debug.get(item_key)
        if isinstance(direct, dict) and direct:
            return direct
        base = task_postprocess_debug.get(task_id)
        if isinstance(base, dict):
            return base
        return {}

    def stage_for_detail(detail: dict[str, Any]) -> str:
        if detail.get("notebook_timed_out"):
            return "timed_out"
        if int(detail.get("raw_outputs") or 0) <= 0:
            if int(detail.get("notebook_written_prediction_files") or 0) > 0 or int(
                detail.get("notebook_decoded_prediction_groups") or 0
            ) > 0:
                return "no_notebook_decoded_output"
            return "no_notebook_output_files"
        if int(detail.get("parsed_outputs") or 0) <= 0:
            return "all_parse_failed"
        if int(detail.get("valid_outputs") or 0) <= 0:
            return "no_valid_prediction"
        if int(detail.get("final_prediction_count") or 0) <= 0:
            return "no_final_prediction"
        return "unattempted_unknown"

    for item_key in sorted(item_result_map.keys()):
        row = item_result_map[item_key]
        task_id = str(row.get("task_id"))
        debug_entry = item_debug_for(item_key, task_id)
        detail = {
            "item_key": item_key,
            "task_id": task_id,
            "item_index": row.get("item_index"),
            "raw_outputs": int(debug_entry.get("raw_outputs") or 0),
            "parsed_outputs": int(debug_entry.get("parsed_outputs") or 0),
            "valid_outputs": int(debug_entry.get("valid_outputs") or 0),
            "final_prediction_count": len(aggregated_predictions.get(item_key) or aggregated_predictions.get(task_id) or []),
            "zero_length_outputs": int(debug_entry.get("zero_length_outputs") or 0),
            "parse_failed_outputs": int(debug_entry.get("parse_failed_outputs") or 0),
            "invalid_decoded_outputs": int(debug_entry.get("invalid_decoded_outputs") or 0),
            "notebook_written_prediction_files": int(debug_entry.get("notebook_written_prediction_files") or 0),
            "notebook_decoded_prediction_groups": int(debug_entry.get("notebook_decoded_prediction_groups") or 0),
            "notebook_timed_out": bool(debug_entry.get("notebook_timed_out")),
            "timeout_reason": str(debug_entry.get("timeout_reason") or ""),
            "timeout_elapsed_seconds": debug_entry.get("timeout_elapsed_seconds"),
            "samples": list(debug_entry.get("samples") or [])[:3],
        }
        attempted = bool(row.get("attempted")) or detail["final_prediction_count"] > 0
        detail["attempted"] = attempted
        detail["stage"] = "model_output" if attempted else stage_for_detail(detail)
        per_item[item_key] = detail
        if attempted:
            continue
        unattempted_item_ids.append(item_key)
        unattempted_item_details.append(detail)
        unattempted_item_reason_summary[detail["stage"]] = unattempted_item_reason_summary.get(detail["stage"], 0) + 1
        if detail["stage"] == "timed_out":
            timed_out_item_ids.append(item_key)

    metric_outcomes: dict[str, Any] = {}
    for metric_key, metric_name in (
        ("top1_score", "top1"),
        ("top2_score", "top2"),
        ("top_max_score", "top_max"),
    ):
        solved_ids: list[str] = []
        incorrect_ids: list[str] = []
        for task_id in sorted(per_task.keys()):
            row = task_result_map.get(task_id)
            metric_val = None
            attempted = False
            if isinstance(row, dict):
                attempted = bool(row.get("attempted"))
                try:
                    metric_val = float(row.get(metric_key))
                except Exception:
                    metric_val = None
            is_fully_correct = attempted and metric_val is not None and metric_val >= 1.0 - 1e-9
            if is_fully_correct:
                solved_ids.append(task_id)
            else:
                incorrect_ids.append(task_id)
        metric_outcomes[f"{metric_name}_solved_tasks"] = len(solved_ids)
        metric_outcomes[f"{metric_name}_solved_task_ids"] = solved_ids
        metric_outcomes[f"{metric_name}_incorrect_tasks"] = len(incorrect_ids)
        metric_outcomes[f"{metric_name}_incorrect_task_ids"] = incorrect_ids

    return {
        "attempted_task_ids": attempted_task_ids,
        "unattempted_task_ids": unattempted_task_ids,
        "unattempted_task_details": unattempted_task_details,
        "unattempted_reason_summary": reason_summary,
        "unattempted_item_ids": unattempted_item_ids,
        "unattempted_item_details": unattempted_item_details,
        "unattempted_item_reason_summary": unattempted_item_reason_summary,
        "timed_out_item_ids": timed_out_item_ids,
        "incorrect_task_ids": metric_outcomes.get("top2_incorrect_task_ids", []),
        **metric_outcomes,
        "per_task": per_task,
        "per_item": per_item,
    }


def update_augmentation_stats(global_stats: dict, dataset_stats: dict) -> None:
    if not dataset_stats:
        return
    global_stats["total_augmentations_generated"] += dataset_stats.get("total_generated", 0)
    global_stats["successful_augmentations"] += dataset_stats.get("successful", 0)
    global_stats["failed_augmentations"] += dataset_stats.get("failed", 0)
    for k, v in dataset_stats.get("by_type", {}).items():
        global_stats["augmentation_type_breakdown"][k] = global_stats["augmentation_type_breakdown"].get(k, 0) + v


def _rebuild_aggregated_predictions(
    per_model_store: dict,
    model_ensemble_flags: list,
    upto_model_idx: int,
    all_task_keys: list,
) -> dict:
    agg = {k: [] for k in all_task_keys}
    for mi in range(0, upto_model_idx + 1):
        if mi not in per_model_store:
            continue
        include = model_ensemble_flags[mi] if mi < len(model_ensemble_flags) else True
        if not include and upto_model_idx > 0:
            continue
        for tk, grids in per_model_store[mi].items():
            if tk in agg and grids:
                agg[tk].extend(grids)
    return agg


def postprocess_predictions(
    raw_pred_complex: dict[str, Any],
    counters: dict[str, Any],
    ctx: PostprocessContext,
) -> tuple[dict[str, int], dict[str, Any], dict[str, list[Any]]]:
    state = _init_postprocess_state(counters, ctx)
    for task_key, aug_list in raw_pred_complex.items():
        ctx.aggregated_store.setdefault(task_key, [])
        _process_task_predictions(task_key, aug_list, counters, ctx, state)
    return state.run_delta, state.empty_delta, state.run_contrib


def _init_postprocess_state(counters: dict[str, Any], ctx: PostprocessContext) -> PostprocessState:
    run_delta = {"raw_outputs": 0, "parsed_outputs": 0, "valid_outputs": 0}
    empty_delta = {
        "total_empty_outputs": 0,
        "zero_length_outputs": 0,
        "parsing_failed_outputs": 0,
        "mixed_precision_correlation": {
            "with_mp": 0,
            "without_mp": 0,
            "empty_with_mp": 0,
            "empty_without_mp": 0,
        },
        "by_task": {},
    }
    tgt_run = 0 if ctx.averaged_mode else ctx.run_idx
    model_runs = ctx.per_run_store.setdefault(ctx.model_idx, {})
    if tgt_run not in model_runs:
        model_runs[tgt_run] = {k: [] for k in ctx.aggregated_store}
    else:
        for key in ctx.aggregated_store:
            model_runs[tgt_run].setdefault(key, [])

    model_store = ctx.per_model_store.setdefault(ctx.model_idx, {})
    for key in ctx.aggregated_store:
        model_store.setdefault(key, [])

    run_contrib = {k: [] for k in ctx.aggregated_store}
    use_mp = _get_setting(ctx.model_settings, "", "use_mixed_precision_inference", "inference", True)
    return PostprocessState(run_delta, empty_delta, run_contrib, tgt_run, use_mp)


def _process_task_predictions(
    task_key: str,
    aug_list: list[dict[str, Any]],
    counters: dict[str, Any],
    ctx: PostprocessContext,
    state: PostprocessState,
) -> None:
    _ensure_task_postprocess_debug(ctx.task_postprocess_debug, task_key)
    final_grids: list[Any] = []
    for aug_idx, aug_res in enumerate(aug_list):
        final_grids.extend(
            _process_augmentation(task_key, aug_idx, aug_res, counters, ctx, state)
        )
    _store_final_task_grids(task_key, final_grids, ctx, state)


def _process_augmentation(
    task_key: str,
    aug_idx: int,
    aug_res: dict[str, Any],
    counters: dict[str, Any],
    ctx: PostprocessContext,
    state: PostprocessState,
) -> list[Any]:
    task_debug = _ensure_task_postprocess_debug(ctx.task_postprocess_debug, task_key)
    predecoded_grids = aug_res.get("predecoded_grids")
    if isinstance(predecoded_grids, list) and predecoded_grids:
        candidate_metadata = aug_res.get("predecoded_candidate_metadata")
        if not isinstance(candidate_metadata, list):
            candidate_metadata = []
        final_grids: list[Any] = []
        for grid_idx, grid in enumerate(predecoded_grids):
            _increment_raw_counts(task_debug, state, counters)
            counters["total_parsed"] += 1
            state.run_delta["parsed_outputs"] += 1
            task_debug["parsed_outputs"] += 1
            if not is_valid_prediction(grid):
                task_debug["invalid_decoded_outputs"] += 1
                _record_task_failure_sample(
                    task_debug,
                    stage="invalid_predecoded",
                    aug_idx=aug_idx,
                    text_idx=grid_idx,
                    raw_text=grid,
                    prompt=aug_res.get("prompt", "PROMPT_NOT_AVAILABLE"),
                )
                if config.DEBUG_MODE or config.VERBOSE_LOGGING:
                    debug_print(
                        f"Invalid predecoded grid for {task_key} "
                        f"(aug {aug_idx}, grid {grid_idx})."
                    )
                continue
            _record_valid_prediction(task_debug, counters, state)
            metadata = candidate_metadata[grid_idx] if grid_idx < len(candidate_metadata) else None
            metadata = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
            metadata.setdefault("model_basename", ctx.model_basename)
            metadata.setdefault("source_model", ctx.model_basename)
            metadata.setdefault("source", ctx.model_basename)
            metadata.setdefault("model_idx", ctx.model_idx)
            metadata.setdefault("run_idx", ctx.run_idx)
            metadata.setdefault("selection_rank", grid_idx + 1)
            metadata.setdefault("selection_score", 0.0)
            metadata.setdefault("selection_algorithm", "predecoded_grid_order")
            metadata.setdefault("effective_votes", 1)
            if aug_res.get("query_input") is not None:
                metadata.setdefault("query_input", copy.deepcopy(aug_res.get("query_input")))
            if aug_res.get("grid_feature_prediction") is not None:
                metadata.setdefault(
                    "grid_feature_prediction",
                    copy.deepcopy(aug_res.get("grid_feature_prediction")),
                )
            final_grids.append(
                {
                    "final_decoded_grid": copy.deepcopy(grid),
                    "candidate_metadata": metadata,
                }
            )
        return final_grids

    texts = aug_res.get("texts", [])
    decoder = aug_res.get("decoder", {})
    prompt = aug_res.get("prompt", "PROMPT_NOT_AVAILABLE")
    final_grids: list[Any] = []
    for text_idx, txt in enumerate(texts):
        final_grids.extend(
            _process_single_prediction(
                task_key,
                aug_idx,
                text_idx,
                txt,
                prompt,
                decoder,
                counters,
                ctx,
                state,
                aug_res=aug_res,
            )
        )
    return final_grids


def _process_single_prediction(
    task_key: str,
    aug_idx: int,
    text_idx: int,
    txt: str,
    prompt: str,
    decoder: dict[str, Any],
    counters: dict[str, Any],
    ctx: PostprocessContext,
    state: PostprocessState,
    *,
    aug_res: dict[str, Any] | None = None,
) -> list[Any]:
    task_debug = _ensure_task_postprocess_debug(ctx.task_postprocess_debug, task_key)
    _increment_raw_counts(task_debug, state, counters)
    zero_len = len(txt.strip()) == 0
    if zero_len:
        state.empty_delta["zero_length_outputs"] += 1
        task_debug["zero_length_outputs"] += 1

    parsed = output_to_grid(txt)
    if parsed is None:
        _handle_parse_failure(task_key, aug_idx, text_idx, txt, prompt, decoder, zero_len, ctx, state, counters)
        return []

    counters["total_parsed"] += 1
    state.run_delta["parsed_outputs"] += 1
    task_debug["parsed_outputs"] += 1

    mixc_dec, post_split_decoder = _extract_mixup_chain(decoder)
    if mixc_dec is not None:
        _process_mixup_prediction(
            task_key,
            parsed,
            mixc_dec,
            post_split_decoder,
            task_debug,
            counters,
            ctx,
            state,
        )
        return []

    combine_dec, combine_tail = _extract_combine_chain(decoder)
    if combine_dec is not None:
        combine_results = _process_combine_prediction(
            task_key,
            parsed,
            combine_dec,
            combine_tail,
            task_debug,
            txt,
            prompt,
            counters,
            state,
        )
        if combine_results is not None:
            return combine_results

    final_grid = apply_decoder_description(parsed, decoder)
    if not is_valid_prediction(final_grid):
        task_debug["invalid_decoded_outputs"] += 1
        _record_task_failure_sample(
            task_debug,
            stage="invalid_decoded",
            aug_idx=aug_idx,
            text_idx=text_idx,
            raw_text=txt,
            prompt=prompt,
            decoder=decoder,
            parsed=parsed,
        )
        if config.DEBUG_MODE or config.VERBOSE_LOGGING:
            debug_print(f"Invalid decoded for {task_key} (aug {aug_idx}, text {text_idx}).")
        return []

    _record_valid_prediction(task_debug, counters, state)
    augmentation_metadata = aug_res if isinstance(aug_res, dict) else {}
    legacy_sidecar = None
    legacy_token_confidence = None
    if augmentation_metadata.get("legacy_output_metadata_enabled"):
        legacy_sidecar = extract_legacy_output_metadata(txt)
        confidence_records = augmentation_metadata.get("legacy_output_token_confidence")
        if isinstance(confidence_records, list) and text_idx < len(confidence_records):
            candidate_confidence = confidence_records[text_idx]
            if isinstance(candidate_confidence, dict):
                legacy_token_confidence = copy.deepcopy(candidate_confidence)
    sample_sidecars = []
    if legacy_sidecar is not None:
        sample_record = {
            "raw_text": str(txt),
            "legacy_output_metadata": copy.deepcopy(legacy_sidecar),
        }
        if legacy_token_confidence is not None:
            sample_record["legacy_output_token_confidence"] = copy.deepcopy(legacy_token_confidence)
        sample_sidecars.append(sample_record)
    candidate_metadata = {
        "model_basename": ctx.model_basename,
        "model_idx": ctx.model_idx,
        "run_idx": ctx.run_idx,
        "selection_rank": text_idx + 1,
        "selection_score": 0.0,
        "selection_algorithm": "raw_generation_order",
        "effective_votes": 1,
        "query_input": copy.deepcopy(augmentation_metadata.get("query_input")),
        "grid_feature_prediction": copy.deepcopy(augmentation_metadata.get("grid_feature_prediction")),
    }
    if legacy_sidecar is not None:
        candidate_metadata["legacy_output_metadata"] = copy.deepcopy(legacy_sidecar)
        if legacy_token_confidence is not None:
            candidate_metadata["legacy_output_token_confidence"] = copy.deepcopy(legacy_token_confidence)
        candidate_metadata["samples"] = sample_sidecars
    return [
        {
            "final_decoded_grid": copy.deepcopy(final_grid),
            "candidate_metadata": candidate_metadata,
        }
    ]


def _increment_raw_counts(task_debug: dict[str, Any], state: PostprocessState, counters: dict[str, Any]) -> None:
    counters["total_raw"] += 1
    state.run_delta["raw_outputs"] += 1
    task_debug["raw_outputs"] += 1
    mp_key = "with_mp" if state.use_mp else "without_mp"
    state.empty_delta["mixed_precision_correlation"][mp_key] += 1


def _handle_parse_failure(
    task_key: str,
    aug_idx: int,
    text_idx: int,
    txt: str,
    prompt: str,
    decoder: dict[str, Any],
    zero_len: bool,
    ctx: PostprocessContext,
    state: PostprocessState,
    counters: dict[str, Any],
) -> None:
    task_debug = _ensure_task_postprocess_debug(ctx.task_postprocess_debug, task_key)
    state.empty_delta["total_empty_outputs"] += 1
    if not zero_len:
        state.empty_delta["parsing_failed_outputs"] += 1
        task_debug["parse_failed_outputs"] += 1
    state.empty_delta["by_task"][task_key] = state.empty_delta["by_task"].get(task_key, 0) + 1
    empty_key = "empty_with_mp" if state.use_mp else "empty_without_mp"
    state.empty_delta["mixed_precision_correlation"][empty_key] += 1
    _record_task_failure_sample(
        task_debug,
        stage="zero_length" if zero_len else "parse_failed",
        aug_idx=aug_idx,
        text_idx=text_idx,
        raw_text=txt,
        prompt=prompt,
        decoder=decoder,
    )

    if counters.get("empty_samples", 0) < counters.get("max_empty_samples", 0):
        tag = "(AVERAGED)" if ctx.averaged_mode else ""
        log_empty_output_sample(task_key, aug_idx, text_idx, ctx.model_basename, state.use_mp, txt, prompt, context=tag)
        counters["empty_samples"] = counters.get("empty_samples", 0) + 1

    if config.DEBUG_MODE or config.VERBOSE_LOGGING:
        debug_print(
            f"output_to_grid None for task {task_key} (aug {aug_idx}, text {text_idx}). "
            f"Prompt: {prompt[:150]}... Raw: {txt[:150]}..."
        )


def _process_mixup_prediction(
    task_key: str,
    parsed: Any,
    mixc_dec: dict[str, Any],
    post_split_decoder: dict | None,
    task_debug: dict[str, Any],
    counters: dict[str, Any],
    ctx: PostprocessContext,
    state: PostprocessState,
) -> None:
    decoded_entries = _decode_mixup_predictions(parsed, mixc_dec, post_split_decoder)
    if not decoded_entries:
        return
    for dest_key, grid in decoded_entries:
        if not is_valid_prediction(grid):
            continue
        _record_valid_prediction(task_debug, counters, state)
        target_key = dest_key or task_key
        _store_grid_for_task(target_key, grid, ctx, state)


def _record_valid_prediction(task_debug: dict[str, Any], counters: dict[str, Any], state: PostprocessState) -> None:
    counters["total_valid"] += 1
    state.run_delta["valid_outputs"] += 1
    task_debug["valid_outputs"] += 1


def _store_grid_for_task(task_key: str, grid: Any, ctx: PostprocessContext, state: PostprocessState) -> None:
    run_store = ctx.per_run_store.setdefault(ctx.model_idx, {}).setdefault(state.tgt_run, {})
    run_store.setdefault(task_key, []).append(grid)

    model_store = ctx.per_model_store.setdefault(ctx.model_idx, {})
    model_store.setdefault(task_key, [])
    model_store[task_key].append(grid)

    if ctx.enable_model_ensemble:
        ctx.aggregated_store.setdefault(task_key, []).append(grid)

    state.run_contrib.setdefault(task_key, []).append(grid)


def _store_final_task_grids(
    task_key: str,
    final_grids: list[Any],
    ctx: PostprocessContext,
    state: PostprocessState,
) -> None:
    if not final_grids:
        return

    run_store = ctx.per_run_store[ctx.model_idx][state.tgt_run]
    run_store.setdefault(task_key, []).extend(final_grids)

    model_store = ctx.per_model_store[ctx.model_idx]
    if ctx.enable_self_ensemble:
        model_store.setdefault(task_key, []).extend(final_grids)
    else:
        model_store[task_key] = list(final_grids)

    if ctx.enable_model_ensemble:
        ctx.aggregated_store.setdefault(task_key, []).extend(final_grids)

    state.run_contrib.setdefault(task_key, []).extend(final_grids)


def _extract_mixup_chain(decoder: dict[str, Any]) -> tuple[dict[str, Any] | None, dict | None]:
    if isinstance(decoder, dict) and decoder.get("type") == "mixup_combine":
        return decoder, None
    if isinstance(decoder, dict) and decoder.get("type") == "chain":
        sequence = decoder.get("sequence") or []
        if sequence and isinstance(sequence[0], dict) and sequence[0].get("type") == "mixup_combine":
            # Full tail after mixup_combine (mirrors combine-chain extraction).
            tail = [step for step in sequence[1:] if isinstance(step, dict)]
            post = _compose_decoder_from_sequence(tail)
            return sequence[0], post
    return None, None


def _decode_mixup_predictions(
    parsed: Any,
    mixc_dec: dict[str, Any],
    post_split_decoder: dict | None,
) -> list[tuple[str | None, Any]]:
    try:
        from .augmentation_framework import AugmentationManager

        mgr = AugmentationManager()
        aug = mgr.augmentations.get("mixup_combine")
        if not aug:
            return []
        decoded_list, _ = aug.apply_decoder_multi_task(parsed, mixc_dec)
    except Exception as exc:
        debug_print(f"mixup_combine multi-task decode failed: {exc}")
        return []

    if post_split_decoder:
        with suppress(Exception):
            decoded_list = [apply_decoder_description(grid, post_split_decoder) for grid in decoded_list]

    split_keys = list(mixc_dec.get("task_keys") or [])
    while len(split_keys) < len(decoded_list):
        split_keys.append(None)
    return list(zip(split_keys, decoded_list, strict=False))


def _extract_combine_chain(decoder: dict[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    if not isinstance(decoder, dict):
        return None, None
    if decoder.get("type") == "combine":
        return decoder, []
    if decoder.get("type") == "chain":
        sequence = decoder.get("sequence") or []
        if sequence and isinstance(sequence[0], dict) and sequence[0].get("type") == "combine":
            tail = [s for s in sequence[1:] if isinstance(s, dict)]
            return sequence[0], tail
    return None, None


def _compose_decoder_from_sequence(sequence: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not sequence:
        return None
    if len(sequence) == 1:
        return sequence[0]
    return {"type": "chain", "sequence": sequence}


def _decode_combine_predictions(
    parsed: Any,
    combine_desc: dict[str, Any],
) -> tuple[list[list[list[int]]], list[list[int]] | None]:
    try:
        from .augmentation_framework import AugmentationManager

        mgr = AugmentationManager()
        aug = mgr.augmentations.get("combine")
        if not aug:
            return [], None
        decoded_list, combined = aug.apply_decoder_multi_task(parsed, combine_desc)
        return decoded_list or [], combined
    except Exception as exc:
        debug_print(f"combine multi-task decode failed: {exc}")
        return [], None


def _apply_decoder_sequence(grid: Any, decoder_desc: dict[str, Any] | None) -> Any:
    if decoder_desc is None:
        return grid
    try:
        return apply_decoder_description(grid, decoder_desc)
    except Exception as exc:
        debug_print(f"Failed to apply chained decoder after combine split: {exc}")
        return grid


def _process_combine_prediction(
    task_key: str,
    parsed: Any,
    combine_dec: dict[str, Any],
    post_sequence: list[dict[str, Any]] | None,
    task_debug: dict[str, Any],
    raw_text: str,
    prompt: str,
    counters: dict[str, Any],
    state: PostprocessState,
) -> list[Any] | None:
    decoded_list, combined = _decode_combine_predictions(parsed, combine_dec)
    if not decoded_list and combined is None:
        return None

    tail_decoder = _compose_decoder_from_sequence(post_sequence)
    expected = len(combine_dec.get("original_sizes") or [])
    splits_success = len(decoded_list) > 1 or (expected > 1 and len(decoded_list) == expected)

    final_candidates: list[Any] = []
    if splits_success:
        for grid in decoded_list:
            processed = _apply_decoder_sequence(grid, tail_decoder)
            if not is_valid_prediction(processed):
                task_debug["invalid_decoded_outputs"] += 1
                _record_task_failure_sample(
                    task_debug,
                    stage="invalid_combine_split",
                    aug_idx=-1,
                    text_idx=-1,
                    raw_text=raw_text,
                    prompt=prompt,
                    decoder=combine_dec,
                    parsed=parsed,
                )
                continue
            _record_valid_prediction(task_debug, counters, state)
            final_candidates.append(processed)
        if final_candidates:
            return final_candidates

    if combined is not None:
        fallback = _apply_decoder_sequence(combined, tail_decoder)
        if is_valid_prediction(fallback):
            _record_valid_prediction(task_debug, counters, state)
            return [fallback]
        task_debug["invalid_decoded_outputs"] += 1
        _record_task_failure_sample(
            task_debug,
            stage="invalid_combine_fallback",
            aug_idx=-1,
            text_idx=-1,
            raw_text=raw_text,
            prompt=prompt,
            decoder=combine_dec,
            parsed=parsed,
        )
        return []

    return None


def _scaling_postprocess_wrapper(
    raw_pred_complex: dict[str, Any],
    model_basename: str,
    model_settings: dict[str, Any],
    per_run_store: dict[int, dict[int, dict[str, list[Any]]]],
    per_model_store: dict[int, dict[str, list[Any]]],
    aggregated_store: dict[str, list[Any]],
    **kwargs: Any,
) -> tuple[dict[str, int], dict[str, Any], dict[str, list[Any]]]:
    counters: dict[str, Any] = kwargs["counters"]
    ctx = PostprocessContext(
        model_basename=model_basename,
        model_settings=model_settings,
        per_run_store=per_run_store,
        per_model_store=per_model_store,
        aggregated_store=aggregated_store,
        task_postprocess_debug={},
        model_idx=kwargs["model_idx"],
        run_idx=kwargs["run_idx"],
        enable_self_ensemble=kwargs["enable_self_ensemble"],
        enable_model_ensemble=kwargs["enable_model_ensemble"],
        averaged_mode=kwargs.get("averaged_mode", False),
    )
    return postprocess_predictions(raw_pred_complex, counters, ctx)


# ======================================================================================
# Pipeline orchestrator
# ======================================================================================


@dataclass
class TaskLoadResult:
    all_task_data: dict[str, Any]
    submission_keys: list[str]
    loaded_keys: list[str]
    active_keys: list[str]


@dataclass
class PipelineState:
    aggregated_predictions: dict[str, list[Any]]
    counters: dict[str, Any]
    global_aug_stats: dict[str, Any]
    global_filter_stats: dict[str, Any]
    task_postprocess_debug: dict[str, dict[str, Any]]
    per_run_predictions: dict[int, dict[int, dict[str, list[Any]]]]
    per_model_predictions: dict[int, dict[str, list[Any]]]
    model_paths_for_tracking: list[str]
    model_ensemble_flags: list[bool]
    # Optional: store raw candidates for preference-style TTFT (TTRL/DPO)
    # Shape: {model_path: {task_key: [ {prompt, decoder, candidates:[{raw_text, parsed_ok, valid_ok, grid_str}, ...]}, ... ]}}
    ttrl_candidates: dict[str, dict[str, list[dict[str, Any]]]] = field(default_factory=dict)
    last_score: float = 0.0
    last_solved: int = 0
    progress_log: list[dict[str, Any]] = field(default_factory=list)
    error_tracker: dict[str, Any] = field(default_factory=dict)
    refine_stage_info: dict[str, Any] | None = None


@dataclass
class RuntimeContext:
    start_time: float
    session_logger: Any
    run_logger: RunLogger
    is_kaggle: bool
    repo_state: dict[str, Any] = field(default_factory=dict)
    device_summary: dict[str, Any] = field(default_factory=dict)
    scaling_collector: ScalingMetricsCollector | None = None
    world_size: int = 1
    current_model_deadline: float | None = None
    current_model_budget_info: dict[str, Any] = field(default_factory=dict)
    pretraining_exit_requested: bool = False


def initialize_environment(start_time: float) -> RuntimeContext:
    """Setup session logging, environment, and run logger."""
    session_logger = initialize_session_logger()
    session_logger.start_console_capture()
    banner = "=" * 70 + "\nARC Prize 2026 Solution\nAuthor: Jack Cole\n" + "=" * 70
    print(banner)
    session_logger.log_custom_event("session_start", "Starting ARC Prize 2026 solution execution")
    _, is_kaggle = setup_kaggle_environment()
    if is_kaggle:
        display_working_directory_contents()
        session_logger.log_custom_event("environment", "Kaggle")
        os.makedirs("/kaggle/working", exist_ok=True)
    else:
        session_logger.log_custom_event("environment", "Local")

    run_logger = RunLogger()
    print(f"🎯 Starting: {config.RUN_TITLE} | 🆔 Run ID: {run_logger.run_id}")
    session_logger.log_custom_event("run_id", f"Run ID: {run_logger.run_id}")
    run_logger.register_session_artifacts(session_logger.get_artifact_manifest())
    _run_logging.current_run_logger = run_logger
    config.current_run_logger = run_logger
    _apply_persistent_overrides(is_kaggle)
    _maybe_enable_test_mode_via_env_or_taskid()
    setup_multiprocessing()

    return RuntimeContext(
        start_time=start_time,
        session_logger=session_logger,
        run_logger=run_logger,
        is_kaggle=is_kaggle,
    )


def load_tasks(runtime: RuntimeContext) -> TaskLoadResult:
    def _challenge_id(task_key: str) -> str:
        head, sep, tail = str(task_key).rpartition("_")
        return head if sep and tail.isdigit() else str(task_key)

    if config.TEST_MODE:
        print("TEST_MODE: Loading all challenges for submission, subset for processing...")
        all_complete = load_data(config.DATA_PATH, limit=None)
        if config.TEST_MODE_TASK_IDS:
            all_proc = load_data(config.DATA_PATH, task_ids=config.TEST_MODE_TASK_IDS)
        else:
            all_proc = load_data(
                config.DATA_PATH,
                limit=config.TEST_MODE_NUM_TASKS,
                random_seed=config.TEST_MODE_SAMPLE_SEED,
            )
        submission_keys = list(all_complete.keys())
        loaded_keys = list(all_proc.keys())
        all_task_data = all_proc
        sampled_challenges = sorted({_challenge_id(k) for k in loaded_keys})
        print(
            "TEST_MODE selection: "
            f"{len(sampled_challenges)} sampled challenge(s) expanded to {len(loaded_keys)} task key(s)."
        )
        if config.TEST_MODE_TASK_IDS:
            print(f"  • Requested task ids: {', '.join(config.TEST_MODE_TASK_IDS)}")
        else:
            print(
                "  • Sampling config: "
                f"TEST_MODE_NUM_TASKS={config.TEST_MODE_NUM_TASKS}, "
                f"TEST_MODE_SAMPLE_SEED={config.TEST_MODE_SAMPLE_SEED}"
            )
    else:
        all_task_data = load_data(config.DATA_PATH, limit=None)
        submission_keys = loaded_keys = list(all_task_data.keys())
    active_keys = list(loaded_keys)
    if all_task_data:
        print("Creating initial submission file...")
        make_submission({k: [] for k in submission_keys}, submission_keys, config.SUBMISSION_PATH)
    return TaskLoadResult(
        all_task_data=all_task_data,
        submission_keys=submission_keys,
        loaded_keys=loaded_keys,
        active_keys=active_keys,
    )


def prepare_initial_state(tasks: TaskLoadResult) -> PipelineState:
    return PipelineState(
        aggregated_predictions={k: [] for k in tasks.submission_keys},
        counters={
            "total_raw": 0,
            "total_parsed": 0,
            "total_valid": 0,
            "empty_samples": 0,
            "max_empty_samples": 5,
        },
        global_aug_stats={
            "total_augmentations_generated": 0,
            "successful_augmentations": 0,
            "failed_augmentations": 0,
            "augmentation_type_breakdown": {},
        },
        global_filter_stats={
            "total_filtering_calls": 0,
            "total_tasks_filtered": 0,
            "total_correct_filtered": 0,
            "total_remaining_tasks": 0,
            "total_correct_remaining": 0,
            "filtering_history": [],
        },
        task_postprocess_debug={},
        per_run_predictions={},
        per_model_predictions={},
        model_paths_for_tracking=[],
        model_ensemble_flags=[],
        ttrl_candidates={},
        error_tracker={
            "training_errors": [],
            "inference_errors": [],
            "total_training_attempts": 0,
            "total_inference_attempts": 0,
            "current_run_errors": [],
        },
    )


def _get_ttrl_cfg_for_model(model_path: str) -> dict[str, Any]:
    cfg = (getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}).get("training", {}) or {}
    ttrl = cfg.get("ttrl") or {}
    return ttrl if isinstance(ttrl, dict) else {}


def _ttrl_enabled_for_model(model_path: str) -> bool:
    ttrl = _get_ttrl_cfg_for_model(model_path)
    return bool(ttrl.get("enabled", False))


def _ttrl_should_record_candidates(model_path: str) -> bool:
    ttrl = _get_ttrl_cfg_for_model(model_path)
    if not ttrl.get("enabled", False):
        return False
    record = ttrl.get("record_candidates", True)
    return bool(record) if record is not None else True


def _accumulate_ttrl_candidates_for_raw_pred(
    state: PipelineState,
    *,
    model_path: str,
    raw_pred: dict[str, Any],
) -> None:
    """Store raw generation candidates so a later DPO stage can construct preference pairs."""
    if not raw_pred:
        return
    if not _ttrl_should_record_candidates(model_path):
        return
    per_model = state.ttrl_candidates.setdefault(model_path, {})

    for task_key, aug_list in raw_pred.items():
        if not isinstance(aug_list, list):
            continue
        task_store = per_model.setdefault(task_key, [])
        for aug_res in aug_list:
            if not isinstance(aug_res, dict):
                continue
            texts = aug_res.get("texts") or []
            decoder = aug_res.get("decoder") or {}
            prompt = aug_res.get("prompt") or ""
            if not isinstance(texts, list) or len(texts) <= 1:
                continue

            # Skip multi-task decoders (mixup/combine) to avoid ambiguous task attribution.
            mixc_dec, _post = _extract_mixup_chain(decoder if isinstance(decoder, dict) else {})
            if mixc_dec is not None:
                continue
            combine_dec, _tail = _extract_combine_chain(decoder if isinstance(decoder, dict) else {})
            if combine_dec is not None:
                continue

            group_candidates: list[dict[str, Any]] = []
            for txt in texts:
                raw_text = "" if txt is None else str(txt)
                parsed_grid = output_to_grid(raw_text)
                parsed_ok = parsed_grid is not None
                grid_str = None
                valid_ok = False
                if parsed_ok:
                    try:
                        final_grid = apply_decoder_description(parsed_grid, decoder)
                        valid_ok = bool(is_valid_prediction(final_grid))
                        grid_str = str(final_grid) if valid_ok else None
                    except Exception:
                        valid_ok = False
                        grid_str = None
                group_candidates.append(
                    {
                        "raw_text": raw_text,
                        "parsed_ok": bool(parsed_ok),
                        "valid_ok": bool(valid_ok),
                        "grid_str": grid_str,
                    }
                )
            if len(group_candidates) <= 1:
                continue
            task_store.append(
                {
                    "prompt": str(prompt),
                    "decoder": decoder if isinstance(decoder, dict) else {},
                    "candidates": group_candidates,
                }
            )


def _record_nvarc_notebook_runner_metrics(
    task_postprocess_debug: dict[str, dict[str, Any]],
    selected_keys: list[str],
    notebook_metrics: dict[str, Any] | None,
) -> None:
    if not isinstance(notebook_metrics, dict):
        return
    per_task = notebook_metrics.get("per_task")
    artifact_dir = notebook_metrics.get("artifact_dir")
    if not isinstance(per_task, dict):
        return
    for task_key in selected_keys:
        entry = _ensure_task_postprocess_debug(task_postprocess_debug, task_key)
        metrics = per_task.get(task_key) or {}
        entry["notebook_written_prediction_files"] = int(metrics.get("written_prediction_files") or 0)
        entry["notebook_decoded_prediction_groups"] = int(metrics.get("decoded_prediction_groups") or 0)
        entry["notebook_timed_out"] = bool(metrics.get("timed_out"))
        entry["timeout_reason"] = str(metrics.get("timeout_reason") or "")
        entry["timeout_elapsed_seconds"] = metrics.get("timeout_elapsed_seconds")
        file_examples = metrics.get("written_prediction_file_examples")
        if isinstance(file_examples, list) and file_examples and not entry.get("samples"):
            entry["samples"] = [
                {
                    "stage": "notebook_output_file",
                    "task_key": task_key,
                    "raw_text_preview": _preview_text(name),
                    "prompt_preview": _preview_text(artifact_dir),
                }
                for name in file_examples[:3]
            ]


def _build_ttrl_dpo_pairs(
    candidates_by_task: dict[str, list[dict[str, Any]]],
    *,
    task_keys: list[str] | None,
    max_pairs: int | None,
    seed: int | None,
    top1_vote_count_min: int | None = None,
    top1_vote_count_max: int | None = None,
    top1_vote_count_exclude_top_pct: float | None = None,
    top1_vote_count_exclude_bottom_pct: float | None = None,
) -> list[dict[str, Any]]:
    """Build DPO-style preference pairs from per-prompt beam sets.

    Each beam set yields at most one pair:
      - chosen: candidate whose decoded grid receives the most votes (mode count)
      - rejected: any invalid candidate (format/invalid grid), else lowest-vote candidate
    """
    rng = random.Random(seed if isinstance(seed, int) else 0)
    selected_task_keys = task_keys if task_keys is not None else list(candidates_by_task.keys())
    pairs: list[dict[str, Any]] = []

    for task_key in selected_task_keys:
        groups = candidates_by_task.get(task_key) or []
        if not isinstance(groups, list):
            continue
        for group in groups:
            if not isinstance(group, dict):
                continue
            prompt = str(group.get("prompt") or "")
            if not prompt:
                continue
            cand = group.get("candidates") or []
            if not isinstance(cand, list) or len(cand) <= 1:
                continue

            valid = [c for c in cand if isinstance(c, dict) and c.get("valid_ok") and c.get("grid_str")]
            invalid = [c for c in cand if isinstance(c, dict) and not c.get("valid_ok")]
            if not valid:
                continue

            vote_counts: dict[str, int] = {}
            for c in valid:
                g = c.get("grid_str")
                if isinstance(g, str) and g:
                    vote_counts[g] = vote_counts.get(g, 0) + 1
            if not vote_counts:
                continue

            max_vote = max(vote_counts.values())
            min_vote = min(vote_counts.values())
            # If everything ties and there are no invalid candidates, there's no preference signal.
            if max_vote == min_vote and not invalid:
                continue

            chosen = next((c for c in valid if vote_counts.get(c.get("grid_str"), 0) == max_vote), None)
            if chosen is None:
                continue

            rejected = None
            if invalid:
                rejected = invalid[0]
            else:
                rejected = next(
                    (
                        c
                        for c in valid
                        if c is not chosen and vote_counts.get(c.get("grid_str"), 0) == min_vote
                    ),
                    None,
                )
            if rejected is None:
                continue

            chosen_text = str(chosen.get("raw_text") or "")
            rejected_text = str(rejected.get("raw_text") or "")
            if not (chosen_text and rejected_text):
                continue

            pairs.append(
                {
                    "task_key": str(task_key),
                    "prompt": prompt,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                    "top1_vote_count": int(max_vote),
                }
            )

    if top1_vote_count_min is not None:
        pairs = [p for p in pairs if int(p.get("top1_vote_count") or 0) >= int(top1_vote_count_min)]
    if top1_vote_count_max is not None:
        pairs = [p for p in pairs if int(p.get("top1_vote_count") or 0) <= int(top1_vote_count_max)]

    def _normalize_pct(raw: float | None) -> float:
        """Accept either a fraction (0.10) or a percent (10) and return a fraction in [0, 1]."""
        if raw is None:
            return 0.0
        try:
            val = float(raw)
        except Exception:
            return 0.0
        if val <= 0.0:
            return 0.0
        if val > 1.0:
            val = val / 100.0
        if val < 0.0:
            return 0.0
        if val > 1.0:
            return 1.0
        return val

    drop_top = _normalize_pct(top1_vote_count_exclude_top_pct)
    drop_bottom = _normalize_pct(top1_vote_count_exclude_bottom_pct)
    if drop_top > 0.0 or drop_bottom > 0.0:
        ranked = sorted(pairs, key=lambda p: int(p.get("top1_vote_count") or 0))
        n = len(ranked)
        bottom_n = int(drop_bottom * n)
        top_n = int(drop_top * n)
        keep_start = min(max(0, bottom_n), n)
        keep_end = max(keep_start, n - max(0, top_n))
        pairs = ranked[keep_start:keep_end]

    if max_pairs is not None and max_pairs > 0 and len(pairs) > max_pairs:
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs]
    return pairs


def _ensure_hf_export_artifacts(output_path: str, base_model_path: str) -> bool:
    """Ensure output_path contains config/tokenizer so HF can reload it.

    Returns True if artifacts are present after the call, else False.
    """
    if not (isinstance(output_path, str) and output_path and os.path.isdir(output_path)):
        return False
    cfg_path = os.path.join(output_path, "config.json")
    if os.path.exists(cfg_path):
        return True
    try:
        from transformers import AutoConfig, AutoTokenizer  # type: ignore

        config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
        if "codet5" in str(base_model_path).lower():
            try:
                setattr(config, "tie_word_embeddings", False)
            except Exception:
                pass
        config.save_pretrained(output_path)
        AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True).save_pretrained(output_path)
        return os.path.exists(cfg_path)
    except Exception as exc:
        print(f"[TTRL] Failed to write config/tokenizer to {output_path}: {exc}", file=sys.stderr)
        return False


def select_ttrl_after_vote_source(model_paths: list[str], model_settings: dict) -> tuple[str | None, dict]:
    best = None
    best_priority = -1
    best_cfg: dict[str, Any] = {}
    for path in model_paths:
        cfg = model_settings.get(path, {}) or {}
        ttrl_cfg = (cfg.get("training", {}) or {}).get("ttrl", {}) or {}
        if not isinstance(ttrl_cfg, dict) or not ttrl_cfg.get("enabled"):
            continue
        priority = int(ttrl_cfg.get("priority", 0) or 0)
        if priority > best_priority:
            best, best_priority, best_cfg = path, priority, ttrl_cfg
    return best, best_cfg


def _maybe_run_ttrl_after_vote_stage(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
) -> dict[str, Any] | None:
    if not config.MODEL_PATHS:
        return None
    if getattr(config, "USE_FLAX", False):
        print("[TTRL] Skipping: DPO-based TTRL is not supported in Flax training mode.")
        return None

    model_path, ttrl_cfg = select_ttrl_after_vote_source(config.MODEL_PATHS, config.MODEL_SETTINGS)
    if not model_path or not ttrl_cfg:
        return None
    candidates_by_task = state.ttrl_candidates.get(model_path) or {}
    if not candidates_by_task:
        print(
            f"[TTRL] Enabled but no recorded candidates for {os.path.basename(str(model_path))}; "
            "skipping (ensure enabled=True during inference and record_candidates=True)."
        )
        return None

    train_on_active_only = bool(ttrl_cfg.get("train_on_active_only", True))
    task_keys = tasks.active_keys if train_on_active_only else tasks.submission_keys
    max_pairs = ttrl_cfg.get("max_pairs")
    try:
        max_pairs_i = int(max_pairs) if max_pairs is not None else None
    except Exception:
        max_pairs_i = None
    seed = ttrl_cfg.get("seed")
    seed_i = int(seed) if isinstance(seed, int) else None
    top1_min = ttrl_cfg.get("top1_vote_count_min")
    try:
        top1_min_i = int(top1_min) if top1_min is not None else None
    except Exception:
        top1_min_i = None
    top1_max = ttrl_cfg.get("top1_vote_count_max")
    try:
        top1_max_i = int(top1_max) if top1_max is not None else None
    except Exception:
        top1_max_i = None
    top_excl = ttrl_cfg.get("top1_vote_count_exclude_top_pct")
    try:
        top_excl_f = float(top_excl) if top_excl is not None else 0.0
    except Exception:
        top_excl_f = 0.0
    bottom_excl = ttrl_cfg.get("top1_vote_count_exclude_bottom_pct")
    try:
        bottom_excl_f = float(bottom_excl) if bottom_excl is not None else 0.0
    except Exception:
        bottom_excl_f = 0.0

    pairs = _build_ttrl_dpo_pairs(
        candidates_by_task,
        task_keys=task_keys,
        max_pairs=max_pairs_i,
        seed=seed_i,
        top1_vote_count_min=top1_min_i,
        top1_vote_count_max=top1_max_i,
        top1_vote_count_exclude_top_pct=top_excl_f,
        top1_vote_count_exclude_bottom_pct=bottom_excl_f,
    )
    if not pairs:
        has_filters = any(
            v
            for v in (
                top1_min_i is not None,
                top1_max_i is not None,
                (top_excl_f or 0.0) > 0.0,
                (bottom_excl_f or 0.0) > 0.0,
            )
        )
        if has_filters:
            unfiltered = _build_ttrl_dpo_pairs(
                candidates_by_task,
                task_keys=task_keys,
                max_pairs=None,
                seed=seed_i,
                top1_vote_count_min=None,
                top1_vote_count_max=None,
                top1_vote_count_exclude_top_pct=0.0,
                top1_vote_count_exclude_bottom_pct=0.0,
            )
            print(
                f"[TTRL] Enabled but 0 preference pairs after filtering "
                f"(unfiltered={len(unfiltered)}). "
                "Note: *_exclude_*_pct accepts either 0.10 or 10 for 10%."
            )
        else:
            print("[TTRL] Enabled but no preference pairs found; skipping.")
        return None

    try:
        from datasets import Dataset  # type: ignore
    except Exception as exc:
        print(f"[TTRL] datasets unavailable ({exc}); skipping.")
        return None

    default_output = f"{config.RELOAD_PATH}_ttrl_{os.path.basename(model_path)}"
    output_path = str(ttrl_cfg.get("output_path") or default_output)
    print(f"\n🧪 TTRL (DPO) enabled: training on {len(pairs)} preference pair(s) -> {output_path}")
    stage_info: dict[str, Any] = {
        "model_path": model_path,
        "pairs": len(pairs),
        "output_path": output_path,
        "start_time": time.time(),
        "duration": 0.0,
        "metrics": None,
        "success": False,
    }

    current_model_settings = config.MODEL_SETTINGS.get(model_path, {}) or {}
    setting_getter = _model_getter(current_model_settings, model_path)
    prompt_general_prefix, prompt_refine_prefix = _get_prompt_prefixes_for_model(model_path)
    prompt_format = str(setting_getter("prompt_format", "general", "legacy") or "legacy").lower()

    mc = ModelContext(
        model_idx=-1,
        model_path=model_path,
        model_basename=clean_model_basename(model_path),
        settings=current_model_settings,
        get=setting_getter,
        is_causal=(setting_getter("model_type", "general", "seq2seq") == "causal_lm"),
        is_coda=bool(setting_getter("coda_enabled", "general", False)),
        ttt_enabled=False,
        airv_enabled=False,
        self_ensemble_runs=1,
        task_group_size=None,
        group_itemized_test_items=False,
        model_averaging=False,
        ensemble={},
        scaling_enabled_for_model=False,
        prompt_general_prefix=prompt_general_prefix,
        prompt_refine_prefix=prompt_refine_prefix,
        prompt_format=prompt_format,
        power_sampling_cfg=None,
    )

    train_ds = Dataset.from_list(pairs)
    enable_tf = bool(setting_getter("enable_token_filtering", "general", True))
    args = _build_train_args(
        mc,
        seed=int(time.time() * 1000) % 100000,
        enable_tf=enable_tf,
        phase="ttrl",
    )

    # Override core training knobs for TTRL if provided.
    for src, dest, caster in [
        ("learning_rate", "learning_rate", float),
        ("weight_decay", "weight_decay", float),
        ("num_train_epochs", "num_train_epochs", float),
        ("train_batch_size", "per_device_train_batch_size", int),
        ("gradient_accumulation_steps", "gradient_accumulation_steps", int),
        ("max_steps", "max_steps", int),
        ("logging_steps", "logging_steps", int),
    ]:
        val = ttrl_cfg.get(src)
        if val is not None:
            try:
                args[dest] = caster(val)
            except Exception:
                pass

    # DPO hyperparameters
    beta = ttrl_cfg.get("beta")
    try:
        args["dpo_beta"] = float(beta) if beta is not None else 0.1
    except Exception:
        args["dpo_beta"] = 0.1

    # Keep artifacts light; always save final.
    args.setdefault("save_strategy", "no")
    args.setdefault("eval_strategy", "no")
    if hasattr(runtime.run_logger, "run_id"):
        args["run_id"] = runtime.run_logger.run_id

    try:
        metrics = train_distributed(model_path, train_ds, output_path, args)
        stage_info["metrics"] = metrics
    except Exception as exc:
        print(f"[TTRL] Training failed: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        stage_info["metrics"] = None
    finally:
        stage_info["duration"] = time.time() - stage_info["start_time"]
        _safe_gpu_clear()

    has_weights = _directory_has_model_weights(output_path)
    if not has_weights:
        print(f"[TTRL] Output at {output_path} has no model weights; skipping TTRL inference re-run.", file=sys.stderr)
        return stage_info
    if not _ensure_hf_export_artifacts(output_path, model_path):
        print(
            f"[TTRL] Output at {output_path} is missing config/tokenizer; skipping TTRL inference re-run.",
            file=sys.stderr,
        )
        return stage_info
    stage_info["success"] = True
    return stage_info


def _maybe_rerun_inference_after_ttrl(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    ttrl_stage_info: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not ttrl_stage_info:
        return None
    if not bool(ttrl_stage_info.get("success", False)):
        return None
    base_model_path = ttrl_stage_info.get("model_path")
    output_path = ttrl_stage_info.get("output_path")
    if not (isinstance(base_model_path, str) and base_model_path) or not (isinstance(output_path, str) and output_path):
        return None
    if getattr(config, "USE_FLAX", False):
        return None
    ttrl_cfg = _get_ttrl_cfg_for_model(base_model_path)
    if not bool(ttrl_cfg.get("rerun_inference", True)):
        return None
    if not _directory_has_model_weights(output_path):
        return None
    if not _ensure_hf_export_artifacts(output_path, base_model_path):
        return None

    current_model_settings = config.MODEL_SETTINGS.get(base_model_path, {}) or {}

    # Ensure downstream prefix/tokenizer settings can resolve for the new model path.
    with suppress(Exception):
        if isinstance(getattr(config, "MODEL_SETTINGS", None), dict) and output_path not in config.MODEL_SETTINGS:
            config.MODEL_SETTINGS[output_path] = dict(current_model_settings)
    setting_getter = _model_getter(current_model_settings, base_model_path)
    prompt_general_prefix, prompt_refine_prefix = _get_prompt_prefixes_for_model(base_model_path)
    prompt_format = str(setting_getter("prompt_format", "general", "legacy") or "legacy").lower()
    airv_enabled = bool(setting_getter("airv_enabled", "general", True))

    mc = ModelContext(
        model_idx=-1,
        model_path=output_path,
        model_basename=clean_model_basename(output_path),
        settings=current_model_settings,
        get=setting_getter,
        is_causal=(setting_getter("model_type", "general", "seq2seq") == "causal_lm"),
        is_coda=bool(
            setting_getter("coda_enabled", "general", False)
            or str(setting_getter("generation_mode", "inference", "") or "").strip().lower() == "diffusion"
        ),
        ttt_enabled=False,
        airv_enabled=airv_enabled,
        self_ensemble_runs=1,
        task_group_size=None,
        group_itemized_test_items=False,
        model_averaging=False,
        ensemble=get_ensemble_settings(base_model_path),
        scaling_enabled_for_model=False,
        prompt_general_prefix=prompt_general_prefix,
        prompt_refine_prefix=prompt_refine_prefix,
        prompt_format=prompt_format,
        power_sampling_cfg=_normalize_power_sampling_config(current_model_settings),
    )

    active_task_keys = list(tasks.active_keys)
    if not active_task_keys:
        return None
    data_for_keys = {k: tasks.all_task_data[k] for k in active_task_keys if k in tasks.all_task_data}
    if not data_for_keys:
        return None

    target_inf = mc.get("target_total_inference_items", "inference", 0)
    max_in = mc.get("max_input_length", "general", 2048)
    max_tg = mc.get("max_target_length", "general", 512)
    enable_tf = mc.get("enable_token_filtering", "general", True)
    _, inf_data, _ds_stats = make_datasets(
        data_for_keys,
        list(data_for_keys.keys()),
        0,
        target_inf,
        max_in,
        max_tg,
        base_model_path,
        airv_enabled_for_model=airv_enabled,
        enable_token_filtering=enable_tf,
        power_sampling_cfg=mc.power_sampling_cfg,
    )
    inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get("tasks")}
    if not inf_payload:
        return None

    print(f"\n🔁 TTRL: re-running inference on {len(inf_payload)} active task(s) using {os.path.basename(output_path)}")
    start = time.time()
    raw_pred = _infer_for_payload(output_path, inf_payload, mc)
    if not raw_pred:
        return None

    # Postprocess into standalone results, then *replace* the candidate pools for active tasks.
    replacement_store = {k: [] for k in inf_payload.keys()}
    ctx = PostprocessContext(
        model_basename=mc.model_basename,
        model_settings=mc.settings,
        per_run_store={},
        per_model_store={},
        aggregated_store=replacement_store,
        task_postprocess_debug=state.task_postprocess_debug,
        model_idx=0,
        run_idx=0,
        enable_self_ensemble=True,
        enable_model_ensemble=True,
        averaged_mode=False,
    )
    run_delta, _, _ = postprocess_predictions(raw_pred, state.counters, ctx)
    replaced = 0
    for task_key in inf_payload.keys():
        new_grids = replacement_store.get(task_key) or []
        state.aggregated_predictions[task_key] = list(new_grids)
        replaced += 1

    make_submission(state.aggregated_predictions, tasks.submission_keys, config.SUBMISSION_PATH)
    return {
        "model_path": output_path,
        "active_tasks": len(inf_payload),
        "new_predictions": run_delta,
        "tasks_replaced": replaced,
        "duration_seconds": time.time() - start,
    }


def _summarize_scoring(scoring_result: dict[str, Any] | None) -> dict[str, Any] | None:
    if not scoring_result:
        return None
    overall = scoring_result.get("overall_stats", {}) if isinstance(scoring_result, dict) else {}
    task_results = scoring_result.get("task_results", []) if isinstance(scoring_result, dict) else []
    try:
        score = float(overall.get("overall_top2_score", 0.0) or 0.0)
    except Exception:
        score = None
    solved = None
    total = None
    if isinstance(task_results, list):
        try:
            solved = sum(1 for t in task_results if (t or {}).get("task_score", 0) > 0)
        except Exception:
            solved = None
    try:
        total = int(overall.get("total_tasks")) if overall.get("total_tasks") is not None else None
    except Exception:
        total = None
    out = {"score_top2": score, "solved": solved, "total": total}
    top1 = overall.get("overall_top1_score")
    if top1 is not None:
        out["score_top1"] = top1
    return out


def _score_snapshot(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    *,
    label: str,
    attempted_task_keys: list[str],
) -> dict[str, Any] | None:
    run_logger = runtime.run_logger
    scoring_keys = _attempted_task_keys_for_scoring(state.aggregated_predictions, attempted_task_keys)
    scoring_result = score_if_solutions_available(
        config.SUBMISSION_PATH,
        config.DATA_PATH,
        scoring_keys,
        {"stage": label},
        run_logger.run_data,
        state.aggregated_predictions,
        skip_visuals=True,
    )
    return _summarize_scoring(scoring_result)


def prepare_scaling(runtime: RuntimeContext) -> None:
    runtime.repo_state = collect_repo_state()
    runtime.device_summary = collect_device_summary(torch)
    runtime.scaling_collector = None
    try:
        runtime.run_logger.record_repo_state(runtime.repo_state)
    except Exception as exc:
        print(f"⚠️ Failed to snapshot git state: {exc}")
    print(f"🔍 Debug: SCALING_ENABLED={config.SCALING_ENABLED} (type: {type(config.SCALING_ENABLED)})")
    print(f"🔍 Debug: SCALING_ENABLED env var='{os.environ.get('SCALING_ENABLED', 'NOT_SET')}'")
    if config.SCALING_ENABLED:
        try:
            runtime.scaling_collector = ScalingMetricsCollector()
            print("✅ Scaling metrics collector initialized successfully")
        except Exception as exc:
            print(f"⚠️ Scaling metrics collector initialization failed: {exc}")
            runtime.scaling_collector = None
    else:
        print(f"⚠️ Scaling disabled: SCALING_ENABLED={config.SCALING_ENABLED}")
    world_size_env = os.environ.get("WORLD_SIZE")
    try:
        runtime.world_size = (
            int(world_size_env)
            if world_size_env
            else (torch.cuda.device_count() if torch and torch.cuda.is_available() else 1)
        )
    except Exception:
        runtime.world_size = 1


def process_models(runtime: RuntimeContext, tasks: TaskLoadResult, state: PipelineState) -> None:
    remaining_at_start = _remaining_runtime_seconds(runtime.start_time)
    total_models = len(config.MODEL_PATHS)
    print(
        f"Starting main loop with {total_models} model(s). "
        f"Total tasks loaded: {len(tasks.loaded_keys)}. Test mode: {config.TEST_MODE}."
    )
    print(
        "⏱️ Runtime budget: "
        f"total={float(config.TOTAL_TIME):.0f}s "
        f"buffer={_effective_buffer_seconds():.0f}s "
        f"remaining={remaining_at_start:.0f}s"
    )
    for model_idx, model_path_current in enumerate(config.MODEL_PATHS):
        model_budget = _resolve_model_runtime_budget(
            runtime.start_time,
            model_idx=model_idx,
            total_models=total_models,
        )
        runtime.current_model_deadline = model_budget.get("deadline")
        runtime.current_model_budget_info = model_budget
        if model_budget.get("enabled"):
            print(
                "⏱️ Model budget: "
                f"model={model_idx + 1}/{total_models} "
                f"effective={float(model_budget.get('effective_seconds', 0.0) or 0.0):.0f}s "
                f"explicit={float(model_budget.get('explicit_seconds', 0.0) or 0.0):.0f}s "
                f"proportional={float(model_budget.get('proportional_seconds', 0.0) or 0.0):.0f}s "
                f"remaining_global={float(model_budget.get('remaining_global_seconds', 0.0) or 0.0):.0f}s"
            )
        if _time_limit_reached(runtime.start_time, model_deadline=runtime.current_model_deadline):
            _persist_submission_snapshot(
                state,
                tasks.submission_keys,
                reason=f"before model {model_idx + 1} stop",
            )
            print(
                "Time limit approaching. Stopping. "
                f"(remaining={_remaining_runtime_seconds(runtime.start_time, model_deadline=runtime.current_model_deadline):.0f}s, "
                f"buffer={_effective_buffer_seconds():.0f}s, total={float(config.TOTAL_TIME):.0f}s)",
                file=sys.stderr,
            )
            break
        _process_single_model(runtime, tasks, state, model_idx, model_path_current)
        runtime.current_model_deadline = None
        runtime.current_model_budget_info = {}
        if runtime.pretraining_exit_requested:
            print("Stopping model loop after pretraining-only run.")
            break

# -----------------------------------------------------------------------------
# Helper data structures
# -----------------------------------------------------------------------------


@dataclass
class ModelContext:
    model_idx: int
    model_path: str
    model_basename: str
    settings: dict[str, Any]
    get: Any  # getter function _S(name, section=None, default=None)
    is_causal: bool
    is_coda: bool
    ttt_enabled: bool
    airv_enabled: bool
    self_ensemble_runs: int
    task_group_size: int | None
    group_itemized_test_items: bool
    model_averaging: bool
    ensemble: dict[str, Any]
    scaling_enabled_for_model: bool
    prompt_general_prefix: str
    prompt_refine_prefix: str
    prompt_format: str
    power_sampling_cfg: dict[str, Any] | None


@dataclass
class PostprocessContext:
    model_basename: str
    model_settings: dict[str, Any]
    per_run_store: dict[int, dict[int, dict[str, list[Any]]]]
    per_model_store: dict[int, dict[str, list[Any]]]
    aggregated_store: dict[str, list[Any]]
    task_postprocess_debug: dict[str, dict[str, Any]]
    model_idx: int
    run_idx: int
    enable_self_ensemble: bool
    enable_model_ensemble: bool
    averaged_mode: bool = False


@dataclass
class PostprocessState:
    run_delta: dict[str, int]
    empty_delta: dict[str, Any]
    run_contrib: dict[str, list[Any]]
    tgt_run: int
    use_mp: bool


def _get_phase_markers(mc: ModelContext) -> dict[str, str]:
    general_block = mc.settings.get("general") if isinstance(mc.settings, dict) else {}
    if not isinstance(general_block, dict):
        general_block = {}
    markers = general_block.get("phase_markers")
    return markers if isinstance(markers, dict) else {}


def _print_phase_marker(mc: ModelContext, phase: str) -> bool:
    markers = _get_phase_markers(mc)
    marker = markers.get(phase)
    if isinstance(marker, str) and marker.strip():
        print(marker)
        return True
    return False


def _format_collection(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value)
    return str(value)


def _format_coda_training_summary(mc: ModelContext) -> str | None:
    training_block = mc.settings.get("training") if isinstance(mc.settings, dict) else {}
    if not isinstance(training_block, dict):
        return None
    coda_cfg = training_block.get("coda")
    if not isinstance(coda_cfg, dict) or not coda_cfg:
        return None
    pieces: list[str] = []
    mode = coda_cfg.get("training_mode")
    if mode:
        pieces.append(f"mode={mode}")
    mask_cfg = coda_cfg.get("masking_schedule")
    if isinstance(mask_cfg, dict):
        mask_blocks = mask_cfg.get("mask_block_sizes")
        block_prob = mask_cfg.get("block_masking_probability")
        prefix_prob = mask_cfg.get("prefix_probability")
        truncate_prob = mask_cfg.get("truncate_probability")
        if mask_blocks:
            pieces.append(f"mask_blocks={_format_collection(mask_blocks)}")
        if block_prob is not None:
            pieces.append(f"block_prob={block_prob}")
        if prefix_prob is not None:
            pieces.append(f"prefix_prob={prefix_prob}")
        if truncate_prob is not None:
            pieces.append(f"truncate_prob={truncate_prob}")
    sampling_eps = coda_cfg.get("sampling_eps")
    if sampling_eps:
        pieces.append(f"sampling_eps={_format_collection(sampling_eps)}")
    return f"  • CoDA training: {'; '.join(pieces)}" if pieces else None


def _format_coda_inference_summary(settings: dict[str, Any]) -> str | None:
    if not isinstance(settings, dict):
        return None
    mode = settings.get("generation_mode")
    if not isinstance(mode, str) or mode.strip().lower() != "diffusion":
        return None
    pieces: list[str] = []
    profile = settings.get("coda_quality_profile")
    if profile:
        pieces.append(f"profile={profile}")
    steps = settings.get("diffusion_steps")
    if steps is not None:
        pieces.append(f"steps={steps}")
    diff_alg = settings.get("diffusion_alg")
    if diff_alg:
        pieces.append(f"alg={diff_alg}")
    diff_eps = settings.get("diffusion_eps")
    if diff_eps is not None:
        pieces.append(f"eps={diff_eps}")
    temp = settings.get("temperature")
    if temp is not None:
        pieces.append(f"temperature={temp}")
    top_p = settings.get("top_p")
    if top_p is not None:
        pieces.append(f"top_p={top_p}")
    num_returns = settings.get("num_return_sequences")
    if num_returns is not None:
        pieces.append(f"return_sequences={num_returns}")
    return f"  • CoDA inference: {'; '.join(pieces)}" if pieces else None


def _format_coda_quality_preset(settings: dict[str, Any]) -> str | None:
    if not isinstance(settings, dict):
        return None
    profile = settings.get("coda_quality_profile")
    presets = settings.get("coda_quality_presets")
    if not (profile and isinstance(presets, dict)):
        return None
    preset_cfg = presets.get(profile)
    if not isinstance(preset_cfg, dict):
        return None
    pieces: list[str] = []
    for key in ("diffusion_steps", "temperature", "top_p"):
        value = preset_cfg.get(key)
        if value is not None:
            pieces.append(f"{key}={value}")
    return f"  • Active quality preset '{profile}': {', '.join(pieces)}" if pieces else None


# -----------------------------------------------------------------------------
# Helper utilities (pure or side-effect light)
# -----------------------------------------------------------------------------

def _get_prompt_prefixes_for_model(model_path: str) -> tuple[str, str]:
    settings = getattr(config, "MODEL_SETTINGS", {}).get(model_path, {}) or {}
    general_block = settings.get("general", {}) or {}
    prompt_cfg = general_block.get("prompt_settings") or {}
    general_prefix = str(prompt_cfg.get("general_prefix") or "")
    refine_prefix = str(prompt_cfg.get("refine_prefix") or general_prefix)
    return general_prefix, refine_prefix


def _model_getter(current_model_settings: dict, model_path: str):
    """Return a closure to fetch nested settings consistently."""
    def _S(name: str, section: str | None = None, default=None):
        return _get_setting(current_model_settings, model_path, name, section, default)
    return _S


def _summarize_model_context(model_idx: int, total_models: int, mc: ModelContext) -> None:
    print(
        "\n"
        + "=" * 70
        + f"\n🚀 {config.RUN_TITLE}"
        + f"\n📍 Model {model_idx + 1}/{total_models}: {mc.model_basename}"
        + f"\n Type: {'CAUSAL' if mc.is_causal else 'SEQ2SEQ'}"
        + f"\n Architecture: {'CoDA diffusion LM' if mc.is_coda else 'Standard'}"
        + f"\n TTT: {mc.ttt_enabled}, AIRV: {mc.airv_enabled}, Self-Ensemble Runs: {mc.self_ensemble_runs}"
    )
    if mc.task_group_size is not None:
        print(f" Task Group Size: {mc.task_group_size}")
        if mc.group_itemized_test_items:
            print(" Group Itemized Test Items: parent-task siblings share one TTT scope")
    print(
        f" Model Averaging: {mc.model_averaging}\n"
        f" Ensemble: Self={mc.ensemble['enable_self_ensemble']}, "
        f"Model={mc.ensemble['enable_model_ensemble']}, RunTrack={mc.ensemble['enable_run_tracking']}"
    )
    if mc.ensemble.get("iterative_ensemble_mode", False):
        print(f" Iterative Ensemble Mode: ENABLED (fine-tuned reuse at {config.RELOAD_PATH})")
    if mc.task_group_size and mc.task_group_size > 0:
        reuse_ft = bool(mc.ensemble.get("reuse_finetuned_base_between_groups", True))
        print(f" Reuse Fine-Tuned Base Between Groups: {reuse_ft}")
    if mc.is_causal:
        print(f" Max Length: {mc.get('max_length', 'general', 4096)}")
    else:
        print(
            f" Max Input/Target: {mc.get('max_input_length', 'general', 2048)}, "
            f"{mc.get('max_target_length', 'general', 512)}"
        )
    general_notes = mc.settings.get("general", {}) if isinstance(mc.settings, dict) else {}
    notes = general_notes.get("notes") if isinstance(general_notes, dict) else None
    if notes:
        items = notes if isinstance(notes, (list, tuple)) else [notes]
        for note in items:
            if isinstance(note, str) and note.strip():
                print(f" Note: {note}")
    print("=" * 70)


def _task_parent_key(task_key: str) -> str:
    head, sep, tail = str(task_key).rpartition("_")
    return head if sep and tail.isdigit() else str(task_key)


def _prepare_task_groups(
    active_task_keys: list[str],
    task_group_size: int | None,
    *,
    group_itemized_test_items: bool = False,
) -> tuple[list[list[str]] | None, int | None]:
    if task_group_size and task_group_size > 0 and active_task_keys:
        if group_itemized_test_items:
            parent_units: list[list[str]] = []
            parent_index: dict[str, int] = {}
            for key in active_task_keys:
                parent = _task_parent_key(str(key))
                if parent not in parent_index:
                    parent_index[parent] = len(parent_units)
                    parent_units.append([])
                parent_units[parent_index[parent]].append(key)
            groups = [
                [key for unit in parent_units[i : i + task_group_size] for key in unit]
                for i in range(0, len(parent_units), task_group_size)
            ]
            print(
                f" Created {len(groups)} parent-task group(s) from "
                f"{len(active_task_keys)} active test item(s) across {len(parent_units)} parent task(s)"
            )
            return groups, len(active_task_keys)
        ks = list(active_task_keys)
        groups = [ks[i : i + task_group_size] for i in range(0, len(ks), task_group_size)]
        print(f" Created {len(groups)} group(s) from {len(ks)} tasks")
        return groups, len(ks)
    return None, None


def _prepare_task_group_schedule(
    model_task_groups: list[list[str]] | None,
    self_ensemble_runs: int,
    *,
    repeat_groups_per_self_ensemble: bool = False,
) -> list[int]:
    runs = max(0, int(self_ensemble_runs or 0))
    if model_task_groups:
        group_count = len(model_task_groups)
        if repeat_groups_per_self_ensemble:
            return [
                group_idx
                for _run_idx in range(max(1, runs))
                for group_idx in range(group_count)
            ]
        if runs > group_count:
            return list(range(group_count)) + [0] * (runs - group_count)
        return list(range(group_count))
    return list(range(runs))


def _build_train_args(
    mc: ModelContext,
    *,
    seed: int,
    enable_tf: bool,
    phase: str = "train",
) -> dict[str, Any]:
    configured_seed = mc.get("seed", "training")
    if configured_seed is not None:
        try:
            seed = int(configured_seed)
        except Exception:
            pass
    args = {
        k: mc.get(k, "training")
        for k in [
            "learning_rate", "weight_decay", "num_train_epochs", "gradient_accumulation_steps",
            "logging_steps", "dataloader_num_workers", "group_by_length", "trainable_layer_patterns", "label_smoothing",
            "loss_variant", "optimizer", "lr_scheduler_type", "focal_gamma", "focal_alpha",
            "focal_gamma_scaling_enabled", "focal_gamma_start", "focal_gamma_end", "focal_dice_weight",
            "tversky_alpha", "tversky_beta", "tversky_gamma", "ghm_bins", "ghm_momentum", "cb_beta",
            "poly_epsilon", "poly_degree", "eos_weight", "position_weight_scheme", "position_weight_max",
            "per_device_eval_batch_size", "pretraining_objective", "num_processes", "max_steps",
            "pretraining_objective_settings", "save_adapter_only", "save_optimizer",
            "force_single_char_targets", "skip_preprocess_token_filtering", "preprocessing_num_workers",
            "ttt_grouped_batching", "ttt_group_chunks_adjacent", "resume_from_checkpoint",
            "ttt_cohort_batching", "ttt_cohort_tasks", "ttt_examples_per_group_per_batch",
        ] if mc.get(k, "training") is not None
    }
    settings_blob = args.get("pretraining_objective_settings")
    if isinstance(settings_blob, dict):
        try:
            args["pretraining_objective_settings"] = json.dumps(settings_blob)
        except Exception:
            args.pop("pretraining_objective_settings", None)
    elif settings_blob is not None:
        args["pretraining_objective_settings"] = str(settings_blob)
    for key in ["max_input_length", "max_target_length", "max_length"]:
        value = mc.get(key, "general")
        if value is not None:
            args[key] = value
    prompt_style = str(mc.get("prompt_format", "general", "legacy") or "legacy").strip().lower()
    if prompt_style:
        args["prompt_style"] = prompt_style
    use_bf16 = mc.get("use_bf16", "training", False)
    use_fp16 = mc.get("use_fp16", "training", False)
    args.update({
        "use_mixed_precision": (use_bf16 or use_fp16),
        "use_bf16": use_bf16,
        "use_fp16": use_fp16,
        "use_gradient_checkpointing": mc.get("gradient_checkpointing", "training", False),
        "per_device_train_batch_size": mc.get("train_batch_size", "training", 1),
        "use_torch_compile": mc.get("use_torch_compile", "training", False),
        "seed": seed,
        "warmup_ratio": mc.get("warmup_ratio", "training", 0.1),
        "tokenizer_dropout_enabled": mc.get("tokenizer_dropout", "general", {}).get("train", {}).get("enabled", False),
        "tokenizer_dropout_rate": mc.get("tokenizer_dropout", "general", {}).get("train", {}).get("rate", 0.1),
        "tokenizer_dropout_apply_to_labels": mc.get("tokenizer_dropout", "general", {}).get("train", {}).get("apply_to_labels", False),
        "enable_token_filtering": enable_tf,
        "left_truncation": bool(mc.get("left_truncation", "general", False)),
        "is_coda_model": mc.is_coda,
    })

    args["use_swp"] = bool(mc.get("use_swp", "training", False))
    args["swp_apply_at_start"] = bool(mc.get("swp_apply_at_start", "training", False))
    swp_scale_raw = mc.get("swp_scale", "training", 0.0)
    try:
        args["swp_scale"] = float(swp_scale_raw if swp_scale_raw is not None else 0.0)
    except Exception:
        args["swp_scale"] = 0.0
    swp_interval_raw = mc.get("swp_step_interval", "training", 1)
    try:
        swp_interval = int(swp_interval_raw if swp_interval_raw is not None else 1)
    except Exception:
        swp_interval = 1
    args["swp_step_interval"] = max(swp_interval, 0)

    add_noise_flag = mc.get("add_gradient_noise", "training", False)
    args["add_gradient_noise"] = bool(add_noise_flag)
    noise_scale_raw = mc.get("gradient_noise_scale", "training", 0.0)
    try:
        args["gradient_noise_scale"] = float(noise_scale_raw if noise_scale_raw is not None else 0.0)
    except Exception:
        args["gradient_noise_scale"] = 0.0

    latent_mixup_cfg = mc.get("latent_mixup", "training")
    if isinstance(latent_mixup_cfg, dict):
        if _truthy(latent_mixup_cfg.get("enabled")):
            args["latent_mixup_enabled"] = True
        for src, dest in [
            ("alpha", "latent_mixup_alpha"),
            ("prob", "latent_mixup_prob"),
            ("min_lambda", "latent_mixup_min_lambda"),
            ("max_lambda", "latent_mixup_max_lambda"),
        ]:
            val = latent_mixup_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = float(val)
                except Exception:
                    raise ValueError(f"Latent mixup config value '{src}'={val!r} could not be cast to float.")
    elif _truthy(latent_mixup_cfg):
        args["latent_mixup_enabled"] = True

    nextlat_cfg = mc.get("nextlat", "training")
    if isinstance(nextlat_cfg, dict):
        if _truthy(nextlat_cfg.get("enabled")):
            args["nextlat_enabled"] = True
        bool_map = [
            ("use_kl", "nextlat_use_kl"),
        ]
        for src, dest in bool_map:
            if src in nextlat_cfg:
                args[dest] = _truthy(nextlat_cfg.get(src))
        int_map = [
            ("horizon", "nextlat_horizon"),
        ]
        for src, dest in int_map:
            val = nextlat_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = int(val)
                except Exception:
                    raise ValueError(f"NextLat config value '{src}'={val!r} could not be cast to int.")
        float_map = [
            ("lambda_h", "nextlat_lambda_h"),
            ("lambda_kl", "nextlat_lambda_kl"),
            ("kl_temperature", "nextlat_kl_temperature"),
            ("mlp_hidden_mult", "nextlat_mlp_hidden_mult"),
            ("dropout", "nextlat_dropout"),
        ]
        for src, dest in float_map:
            val = nextlat_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = float(val)
                except Exception:
                    raise ValueError(f"NextLat config value '{src}'={val!r} could not be cast to float.")
    elif _truthy(nextlat_cfg):
        args["nextlat_enabled"] = True

    difference_map_cfg = mc.get("difference_map", "training")
    if isinstance(difference_map_cfg, dict):
        if _truthy(difference_map_cfg.get("enabled")):
            args["difference_map_enabled"] = True
        for src, dest in [
            ("loss_weight", "difference_map_loss_weight"),
            ("positive_weight", "difference_map_positive_weight"),
            ("dropout", "difference_map_dropout"),
        ]:
            val = difference_map_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = float(val)
                except Exception:
                    raise ValueError(f"Difference-map config value '{src}'={val!r} could not be cast to float.")
        if difference_map_cfg.get("head_dim") is not None:
            try:
                args["difference_map_head_dim"] = int(difference_map_cfg["head_dim"])
            except Exception:
                raise ValueError(
                    f"Difference-map config value 'head_dim'={difference_map_cfg['head_dim']!r} could not be cast to int."
                )
        if _truthy(difference_map_cfg.get("weight_sharing")):
            raise ValueError("Difference-map weight sharing is unsupported and must remain disabled.")
    elif _truthy(difference_map_cfg):
        args["difference_map_enabled"] = True

    grid_features_cfg = mc.get("grid_features", "training")
    if isinstance(grid_features_cfg, dict):
        if _truthy(grid_features_cfg.get("enabled")):
            args["grid_features_enabled"] = True
        for src, dest in [
            ("loss_weight", "grid_features_loss_weight"),
            ("head_dim", "grid_features_head_dim"),
            ("dropout", "grid_features_dropout"),
        ]:
            val = grid_features_cfg.get(src)
            if val is None:
                continue
            try:
                args[dest] = int(val) if src == "head_dim" else float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Grid-feature config value '{src}'={val!r} could not be cast.") from exc
        if _truthy(grid_features_cfg.get("weight_sharing")):
            raise ValueError("Grid-feature head weight sharing is unsupported and must remain disabled.")
    elif _truthy(grid_features_cfg):
        args["grid_features_enabled"] = True

    lbr_cfg = mc.get("lbr", "training")
    if isinstance(lbr_cfg, dict):
        if _truthy(lbr_cfg.get("enabled")):
            args["lbr_enabled"] = True
        bool_map = [
            ("force_gold_root", "lbr_force_gold_root"),
            ("sample_with_replacement", "lbr_sample_with_replacement"),
        ]
        for src, dest in bool_map:
            if src in lbr_cfg:
                args[dest] = _truthy(lbr_cfg.get(src))
        int_map = [
            ("depth", "lbr_depth"),
            ("L", "lbr_depth"),
            ("width", "lbr_width"),
            ("K", "lbr_width"),
            ("router_dim", "lbr_router_dim"),
            ("router_heads", "lbr_router_heads"),
            ("top_k", "lbr_top_k"),
            ("training_positions", "lbr_training_positions"),
            ("seed", "lbr_seed"),
        ]
        for src, dest in int_map:
            val = lbr_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = int(val)
                except Exception:
                    raise ValueError(f"LBR config value '{src}'={val!r} could not be cast to int.")
        float_map = [
            ("router_temperature", "lbr_router_temperature"),
            ("sampling_temperature", "lbr_sampling_temperature"),
            ("top_p", "lbr_top_p"),
            ("router_loss_weight", "lbr_router_loss_weight"),
            ("router_lr", "lbr_router_lr"),
        ]
        for src, dest in float_map:
            val = lbr_cfg.get(src)
            if val is not None:
                try:
                    args[dest] = float(val)
                except Exception:
                    raise ValueError(f"LBR config value '{src}'={val!r} could not be cast to float.")
        for src, dest in [
            ("router_policy", "lbr_router_policy"),
            ("route_strategy", "lbr_route_strategy"),
        ]:
            val = lbr_cfg.get(src)
            if val is not None:
                args[dest] = str(val)
    elif _truthy(lbr_cfg):
        args["lbr_enabled"] = True

    trm_cfg = mc.get("trm", "training")
    if isinstance(trm_cfg, dict):
        trm_lr_mult = trm_cfg.get("lr_mult")
        if trm_lr_mult is not None:
            try:
                args["trm_lr_mult"] = float(trm_lr_mult)
            except Exception:
                raise ValueError(f"TRM config value 'lr_mult'={trm_lr_mult!r} could not be cast to float.")

    lr_reset_value = mc.get("lr_reset_examples", "training")
    if lr_reset_value is None:
        env_keys = ["LR_RESET_EXAMPLES"]
        if phase == "pretraining":
            env_keys.insert(0, "PRETRAINING_LR_RESET_EXAMPLES")
        for env_key in env_keys:
            env_val = _env_lookup(env_key)
            if env_val not in (None, ""):
                lr_reset_value = env_val
                break
    if lr_reset_value not in (None, ""):
        try:
            lr_reset_int = int(float(lr_reset_value))
        except Exception:
            lr_reset_int = 0
        if lr_reset_int and lr_reset_int > 0:
            args["lr_reset_examples"] = int(lr_reset_int)

    def _collect_str_list(value) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
            return parts or None
        if isinstance(value, (list, tuple, set)):
            out = [str(item).strip() for item in value if str(item).strip()]
            return out or None
        text = str(value).strip()
        return [text] if text else None

    def _collect_int_list(value) -> list[int] | None:
        if value is None:
            return None
        if isinstance(value, str):
            raw = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set)):
            raw = list(value)
        else:
            raw = [value]
        collected: list[int] = []
        for item in raw:
            if item is None:
                continue
            try:
                collected.append(int(item))
            except Exception:
                raise ValueError(f"LoRA layers_to_transform entry '{item}' could not be parsed as an integer.")
        return collected or None

    lora_cfg = mc.get("lora", "training")
    if isinstance(lora_cfg, dict) and lora_cfg.get("enabled"):
        args["use_lora"] = True
        for src, dest, caster in [
            ("r", "lora_r", int),
            ("alpha", "lora_alpha", float),
            ("dropout", "lora_dropout", float),
            ("bias", "lora_bias", str),
            ("task_type", "lora_task_type", str),
            ("init_lora_weights", "lora_init_lora_weights", None),
            ("scaling", "lora_scaling", float),
            ("layers_pattern", "lora_layers_pattern", str),
        ]:
            val = lora_cfg.get(src)
            if val is not None:
                if caster is None:
                    args[dest] = val
                else:
                    try:
                        args[dest] = caster(val)
                    except Exception:
                        raise ValueError(f"LoRA config value '{src}'={val!r} could not be cast with {caster.__name__}.")
        if lora_cfg.get("use_dora"):
            args["lora_use_dora"] = True
        if lora_cfg.get("ensure_weight_tying"):
            args["lora_ensure_weight_tying"] = True
        if lora_cfg.get("skip_kbit_prepare"):
            args["lora_skip_kbit_prepare"] = True
        for src, dest in [
            ("target_modules", "lora_target_modules"),
            ("modules_to_save", "lora_modules_to_save"),
        ]:
            values = _collect_str_list(lora_cfg.get(src))
            if values:
                args[dest] = values
        layers_to_transform = _collect_int_list(lora_cfg.get("layers_to_transform"))
        if layers_to_transform:
            args["lora_layers_to_transform"] = layers_to_transform
        rank_pattern = lora_cfg.get("rank_pattern")
        if isinstance(rank_pattern, dict) and rank_pattern:
            args["lora_rank_pattern"] = json.dumps(rank_pattern)

    # Allow external log dir wiring
    tr_log_dir = os.environ.get("ARC_TRAINING_LOG_DIR") or (
        os.environ.get("ARC_LOG_DIR") and os.path.join(os.environ.get("ARC_LOG_DIR"), "training_logs")
    )
    if tr_log_dir:
        args["log_dir"] = tr_log_dir
    return args


def _make_ttt_and_infer_datasets(
    mc: ModelContext,
    all_task_data: dict[str, Any],
    cur_run_keys: list[str],
    *,
    airv_enabled_for_run: bool,
) -> tuple[list, dict[str, Any], dict[str, Any]]:
    target_ttt, target_inf = _resolve_ttt_and_inference_targets(
        mc,
        cur_run_keys,
        airv_enabled_for_run=airv_enabled_for_run,
    )

    return _make_ttt_and_infer_datasets_with_targets(
        mc,
        all_task_data,
        cur_run_keys,
        target_ttt,
        target_inf,
        airv_enabled_for_run=airv_enabled_for_run,
    )


def _make_ttt_and_infer_datasets_with_targets(
    mc: ModelContext,
    all_task_data: dict[str, Any],
    cur_run_keys: list[str],
    target_ttt: int,
    target_inf: int,
    *,
    airv_enabled_for_run: bool,
) -> tuple[list, dict[str, Any], dict[str, Any]]:

    enable_tf = mc.get("enable_token_filtering", "general", True)
    max_in = mc.get("max_input_length", "general", 2048)
    max_tg = mc.get("max_target_length", "general", 512)
    data_for_keys = {k: all_task_data[k] for k in cur_run_keys if k in all_task_data}
    effective_airv = bool(airv_enabled_for_run) and int(target_inf) > 0
    ttt_items, inf_data, ds_stats = make_datasets(
        data_for_keys,
        list(data_for_keys.keys()),
        target_ttt,
        target_inf,
        max_in,
        max_tg,
        mc.model_path,
        airv_enabled_for_model=effective_airv,
        enable_token_filtering=enable_tf,
        power_sampling_cfg=mc.power_sampling_cfg,
    )
    return ttt_items, inf_data, ds_stats


def _resolve_ensemble_pool_overage(mc: ModelContext) -> float:
    raw_overage = mc.ensemble.get("ensemble_item_pool_overage", 2.0)
    try:
        overage = float(raw_overage)
    except Exception:
        return 2.0
    if not math.isfinite(overage):
        return 2.0
    return max(1.0, overage)


def _resolve_ttt_and_inference_targets(
    mc: ModelContext,
    cur_run_keys: list[str],
    *,
    airv_enabled_for_run: bool,
) -> tuple[int, int]:
    need_ttt = mc.ttt_enabled
    target_ttt = mc.get("target_total_ttt_items", "training", 0) if need_ttt else 0
    target_inf = mc.get("target_total_inference_items", "inference", 0)
    per_test_item_inf = _coerce_int_value(mc.get("target_inference_items_per_test_item", "inference", None))
    if per_test_item_inf is not None and per_test_item_inf >= 0:
        target_inf = int(per_test_item_inf) * len(cur_run_keys)
        print(
            "  Inference target from per-test-item setting: "
            f"{per_test_item_inf} × {len(cur_run_keys)} key(s) = {target_inf}"
        )
    if airv_enabled_for_run:
        training_cfg = mc.settings.get("training") if isinstance(mc.settings, dict) else {}
        ttrl_cfg = training_cfg.get("ttrl") if isinstance(training_cfg, dict) else None
        if (
            isinstance(ttrl_cfg, dict)
            and _truthy(ttrl_cfg.get("enabled"))
            and _truthy(ttrl_cfg.get("record_candidates", True))
        ):
            collect_total = _coerce_int(ttrl_cfg.get("collect_target_total_inference_items"))
            per_task_raw = ttrl_cfg.get("collect_inference_items_per_task")
            per_task = _coerce_float_value(per_task_raw)
            if collect_total is None and per_task is not None and per_task > 0 and cur_run_keys:
                collect_total = int(math.ceil(per_task * len(cur_run_keys)))
            if collect_total is not None and collect_total > 0 and collect_total != target_inf:
                if cur_run_keys:
                    collect_total = max(int(collect_total), len(cur_run_keys))
                target_inf = collect_total
    return target_ttt, target_inf


def _stable_fingerprint(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return repr(value)


def _dedupe_dict_items(items: list[Any]) -> list[Any]:
    seen: set[str] = set()
    unique_items: list[Any] = []
    for item in items:
        fingerprint = _stable_fingerprint(item)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique_items.append(item)
    return unique_items


def _flatten_inference_payload(
    inference_data: dict[str, Any],
) -> list[tuple[str, Any, Any]]:
    flat: list[tuple[str, Any, Any]] = []
    for task_key, payload in inference_data.items():
        tasks = payload.get("tasks", []) if isinstance(payload, dict) else []
        decs = payload.get("decs", []) if isinstance(payload, dict) else []
        for aug_task, dec in zip(tasks, decs, strict=False):
            flat.append((task_key, aug_task, dec))
    return flat


def _dedupe_inference_payload(
    entries: list[tuple[str, Any, Any]],
) -> list[tuple[str, Any, Any]]:
    seen: set[str] = set()
    unique_entries: list[tuple[str, Any, Any]] = []
    for task_key, aug_task, dec in entries:
        fingerprint = _stable_fingerprint((task_key, aug_task, dec))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique_entries.append((task_key, aug_task, dec))
    return unique_entries


def _split_without_replacement(
    items: list[Any],
    *,
    run_count: int,
    per_run_target: int,
    rng: random.Random,
) -> list[list[Any]]:
    if run_count <= 0:
        return []
    if per_run_target <= 0:
        return [[] for _ in range(run_count)]
    needed = run_count * per_run_target
    if not items:
        return [[] for _ in range(run_count)]

    indices = list(range(len(items)))
    rng.shuffle(indices)
    if needed > len(indices):
        needed = len(indices)
    selected_indices = indices[:needed]
    splits: list[list[Any]] = [[] for _ in range(run_count)]
    cursor = 0
    for run_idx in range(run_count):
        if cursor >= len(selected_indices):
            break
        take = min(per_run_target, len(selected_indices) - cursor)
        run_indices = selected_indices[cursor : cursor + take]
        cursor += take
        splits[run_idx] = [items[i] for i in run_indices]
    return splits


def _rebuild_inference_payload(
    all_task_data: dict[str, Any],
    entries: list[tuple[str, Any, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for task_key, aug_task, dec in entries:
        task_payload = payload.setdefault(task_key, {"tasks": [], "decs": [], "base_task": all_task_data.get(task_key)})
        task_payload["tasks"].append(aug_task)
        task_payload["decs"].append(dec)
    return payload


def _prepare_distinct_ensemble_run_payloads(
    mc: ModelContext,
    all_task_data: dict[str, Any],
    run_plans: list[tuple[list[str], bool]],
) -> list[tuple[list[Any], dict[str, Any], dict[str, Any]]]:
    planned_runs = len(run_plans)
    prepared: list[tuple[list[Any], dict[str, Any], dict[str, Any]]] = [([], {}, {}) for _ in range(planned_runs)]

    if planned_runs == 0:
        return prepared

    run_targets: list[tuple[int, int]] = []
    for cur_run_keys, airv_enabled_for_run in run_plans:
        target_ttt, target_inf = _resolve_ttt_and_inference_targets(
            mc,
            cur_run_keys,
            airv_enabled_for_run=airv_enabled_for_run,
        )
        run_targets.append((target_ttt, target_inf))

    group_map: dict[tuple[tuple[str, ...], bool], list[int]] = {}
    for run_idx, (cur_run_keys, airv_enabled_for_run) in enumerate(run_plans):
        key_signature = tuple(sorted({k for k in cur_run_keys if k in all_task_data}))
        group_map[(key_signature, bool(airv_enabled_for_run))] = group_map.get((key_signature, bool(airv_enabled_for_run)), []) + [
            run_idx
        ]

    base_seed = _coerce_int(mc.get("seed", "training"), allow_zero=True) or 0
    overage = _resolve_ensemble_pool_overage(mc)

    for (key_signature, airv_enabled_for_group), run_indices in group_map.items():
        run_count = len(run_indices)
        if run_count == 0:
            continue

        if not key_signature:
            for run_idx in run_indices:
                prepared[run_idx] = ([], {}, {})
            continue

        ttt_targets = [run_targets[i][0] for i in run_indices]
        inf_targets = [run_targets[i][1] for i in run_indices]
        if not ttt_targets or not inf_targets:
            for run_idx in run_indices:
                prepared[run_idx] = ([], {}, {})
            continue

        target_ttt_per_run = max(ttt_targets)
        target_inf_per_run = max(inf_targets)

        if not all(v == ttt_targets[0] for v in ttt_targets):
            print(
                "[Distinct Ensemble] Inconsistent TTT targets within grouped runs; "
                f"using max target {target_ttt_per_run}"
            )
        if not all(v == inf_targets[0] for v in inf_targets):
            print(
                "[Distinct Ensemble] Inconsistent inference targets within grouped runs; "
                f"using max target {target_inf_per_run}"
            )

        total_ttt_target = target_ttt_per_run * run_count
        total_inf_target = target_inf_per_run * run_count

        if total_ttt_target <= 0 and total_inf_target <= 0:
            for run_idx in run_indices:
                prepared[run_idx] = ([], {}, {})
            continue

        data_for_keys = {k: all_task_data[k] for k in key_signature if k in all_task_data}
        generation_ttt_target = int(math.ceil(total_ttt_target * overage)) if total_ttt_target > 0 else 0
        generation_inf_target = int(math.ceil(total_inf_target * overage)) if total_inf_target > 0 else 0
        if generation_ttt_target < total_ttt_target:
            generation_ttt_target = total_ttt_target
        if generation_inf_target < total_inf_target:
            generation_inf_target = total_inf_target

        signature_fingerprint = _stable_fingerprint(key_signature)
        seed_value = base_seed + run_indices[0] + len(signature_fingerprint)
        rng = random.Random(seed_value)

        ttt_pool, inf_pool_data, ds_stats = _make_ttt_and_infer_datasets_with_targets(
            mc,
            data_for_keys,
            list(key_signature),
            generation_ttt_target,
            generation_inf_target,
            airv_enabled_for_run=airv_enabled_for_group,
        )

        if target_ttt_per_run > 0 and total_ttt_target > 0 and len(ttt_pool) < total_ttt_target:
            print(
                f"[Distinct Ensemble] Run-group has only {len(ttt_pool)} TTT items after generation; "
                f"requested {total_ttt_target} (target per run={target_ttt_per_run})."
            )

        flat_inf_pool = _dedupe_inference_payload(_flatten_inference_payload(inf_pool_data))
        ttt_pool = _dedupe_dict_items(ttt_pool)

        if target_inf_per_run > 0 and total_inf_target > 0 and len(flat_inf_pool) < total_inf_target:
            print(
                f"[Distinct Ensemble] Run-group has only {len(flat_inf_pool)} inference payload entries after de-duplication; "
                f"requested {total_inf_target} (target per run={target_inf_per_run})."
            )

        ttt_splits = _split_without_replacement(
            ttt_pool,
            run_count=run_count,
            per_run_target=target_ttt_per_run,
            rng=rng,
        )
        inf_splits = _split_without_replacement(
            flat_inf_pool,
            run_count=run_count,
            per_run_target=target_inf_per_run,
            rng=random.Random(seed_value + 97),
        )

        for split_pos, run_idx in enumerate(run_indices):
            ttt_items = ttt_splits[split_pos] if split_pos < len(ttt_splits) else []
            inf_payload = _rebuild_inference_payload(
                all_task_data,
                inf_splits[split_pos] if split_pos < len(inf_splits) else [],
            )
            prepared[run_idx] = (ttt_items, inf_payload, ds_stats)

            if target_ttt_per_run > 0 and len(ttt_items) < target_ttt_per_run:
                print(
                    f"[Distinct Ensemble] Run {run_idx + 1} received only {len(ttt_items)} distinct TTT items "
                    f"(target {target_ttt_per_run})."
                )
            if target_inf_per_run > 0 and sum(len(v.get("tasks", [])) for v in inf_payload.values()) < target_inf_per_run:
                print(
                    f"[Distinct Ensemble] Run {run_idx + 1} received only "
                    f"{sum(len(v.get('tasks', [])) for v in inf_payload.values())} distinct inference items "
                    f"(target {target_inf_per_run})."
                )

    return prepared


def _grid_feature_targets_enabled(mc: ModelContext | None) -> bool:
    if mc is None:
        return False
    cfg = mc.get("grid_features", "training")
    return isinstance(cfg, dict) and _truthy(cfg.get("enabled"))


def _prep_ttt_dataset(ttt_items, *, include_grid_features: bool | None = None) -> Any | None:
    if not ttt_items:
        return None
    train_ds, _ = prep_ttt_dataset(
        ttt_items,
        config.TEST_SIZE,
        include_grid_features=include_grid_features,
    )
    return train_ds if len(train_ds) > 0 else None


def _paths_equivalent(path_a: str | None, path_b: str | None) -> bool:
    if not path_a or not path_b:
        return False
    try:
        return os.path.abspath(os.path.realpath(path_a)) == os.path.abspath(os.path.realpath(path_b))
    except Exception:
        return str(path_a) == str(path_b)


def _resolve_safe_training_output_path(
    source_model_path: str,
    desired_output_path: str,
    *,
    phase_tag: str,
) -> tuple[str, bool]:
    if not _paths_equivalent(source_model_path, desired_output_path):
        return desired_output_path, False
    return f"{desired_output_path}_{phase_tag}_tmp", True


def _finalize_training_output_path(output_path: str, desired_output_path: str) -> str:
    if _paths_equivalent(output_path, desired_output_path):
        return desired_output_path
    if os.path.exists(desired_output_path):
        cleanup_directories([desired_output_path])
    parent = os.path.dirname(desired_output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    shutil.move(output_path, desired_output_path)
    return desired_output_path


_NOTEBOOK_RUNNER_ALIASES = frozenset(
    {
        "nvarc",
        "nvarc_qwen",
        "architects",
        "architects_2025",
        "architects2025",
        "architects_llada",
        "llada",
    }
)


def _resolve_notebook_runner_settings(mc: ModelContext) -> tuple[bool, str]:
    configured = str(mc.get("notebook_runner", "general", "") or "").strip().lower()
    use = bool(mc.get("use_notebook_runner", "general", False))
    if use and not configured:
        configured = "nvarc"
    elif configured in _NOTEBOOK_RUNNER_ALIASES:
        use = True
    return use, configured


def _get_self_ttt_cfg(mc_or_settings: ModelContext | dict[str, Any]) -> dict[str, Any]:
    settings = mc_or_settings.settings if isinstance(mc_or_settings, ModelContext) else mc_or_settings
    if not isinstance(settings, dict):
        return {}
    training_cfg = settings.get("training")
    if not isinstance(training_cfg, dict):
        return {}
    for key in ("self_ttt", "pre_ttt"):
        cfg = training_cfg.get(key)
        if isinstance(cfg, dict):
            return cfg
    return {}


def _normalize_self_ttt_positions(raw_value: Any) -> set[str]:
    if raw_value is None:
        return set()
    if isinstance(raw_value, (list, tuple, set)):
        raw_tokens = [str(item).strip().lower() for item in raw_value if str(item).strip()]
    else:
        raw_tokens = re.split(r"[\s,|/+]+", str(raw_value).strip().lower())

    normalized: set[str] = set()
    for token in raw_tokens:
        if not token:
            continue
        if token in {"both", "all"}:
            normalized.update({"before", "after"})
            continue
        if token in {"pre", "before", "before_ttt", "before-ttt", "pre_ttt", "pre-ttt"}:
            normalized.add("before")
            continue
        if token in {"post", "after", "after_ttt", "after-ttt", "post_ttt", "post-ttt"}:
            normalized.add("after")
    return normalized


def _self_ttt_stage_enabled(self_ttt_cfg: dict[str, Any], stage: str) -> bool:
    if not isinstance(self_ttt_cfg, dict) or not _truthy(self_ttt_cfg.get("enabled")):
        return False
    positions = _normalize_self_ttt_positions(self_ttt_cfg.get("position", "after"))
    if not positions:
        positions = {"after"}
    return stage in positions


def _resolve_self_ttt_target_total(self_ttt_cfg: dict[str, Any], num_tasks: int) -> int:
    total_items = _coerce_int_value(self_ttt_cfg.get("target_total_items"))
    items_per_task = _coerce_int_value(self_ttt_cfg.get("items_per_task"))
    candidates: list[int] = []
    if total_items is not None and total_items > 0:
        candidates.append(int(total_items))
    if items_per_task is not None and items_per_task > 0 and num_tasks > 0:
        candidates.append(int(items_per_task) * int(num_tasks))
    if not candidates:
        return 0
    return max(0, min(candidates))


def _is_self_ttt_seed_item(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and isinstance(item.get("prompt"), str)
        and bool(item.get("prompt", "").strip())
        and isinstance(item.get("target"), str)
        and bool(item.get("target", "").strip())
        and isinstance(item.get("prompt_task"), dict)
    )


def _select_self_ttt_seed_items(
    items: list[dict[str, Any]],
    *,
    target_total: int,
    items_per_task: int | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if target_total <= 0 or not items:
        return []

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        if not _is_self_ttt_seed_item(item):
            continue
        task_key = str(item.get("task_key") or "")
        grouped.setdefault(task_key, []).append(item)

    if not grouped:
        return []

    ordered_keys = list(grouped.keys())
    rng.shuffle(ordered_keys)
    for key in ordered_keys:
        rng.shuffle(grouped[key])

    selected: list[dict[str, Any]] = []
    per_task_counts: dict[str, int] = {}
    per_task_limit = None if items_per_task is None or items_per_task <= 0 else int(items_per_task)

    while len(selected) < target_total:
        progressed = False
        for task_key in ordered_keys:
            if len(selected) >= target_total:
                break
            if per_task_limit is not None and per_task_counts.get(task_key, 0) >= per_task_limit:
                continue
            bucket = grouped.get(task_key) or []
            if not bucket:
                continue
            selected.append(bucket.pop())
            per_task_counts[task_key] = per_task_counts.get(task_key, 0) + 1
            progressed = True
        if not progressed:
            break
    return selected


def _prepare_self_ttt_seed_items(
    mc: ModelContext,
    all_task_data: dict[str, Any],
    cur_run_keys: list[str],
    existing_ttt_items: list[Any] | None,
    *,
    run_num: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    self_ttt_cfg = _get_self_ttt_cfg(mc)
    target_total = _resolve_self_ttt_target_total(self_ttt_cfg, len(cur_run_keys))
    items_per_task = _coerce_int_value(self_ttt_cfg.get("items_per_task"))
    if target_total <= 0:
        return [], {
            "requested_items": 0,
            "selected_items": 0,
            "available_seed_items": 0,
        }

    seed_override = _coerce_int(self_ttt_cfg.get("seed"), allow_zero=True)
    base_seed = _coerce_int(mc.get("seed", "training"), allow_zero=True) or 0
    rng_seed = int(seed_override if seed_override is not None else base_seed + (run_num + 1) * 1009)

    existing_pool = [
        item
        for item in _dedupe_dict_items(list(existing_ttt_items or []))
        if _is_self_ttt_seed_item(item)
    ]
    selected = _select_self_ttt_seed_items(
        existing_pool,
        target_total=target_total,
        items_per_task=items_per_task,
        rng=random.Random(rng_seed),
    )
    if len(selected) >= target_total or not cur_run_keys:
        return selected, {
            "requested_items": target_total,
            "selected_items": len(selected),
            "available_seed_items": len(existing_pool),
            "seed_items_source": "existing_ttt_items",
        }

    dedicated_target = target_total
    if items_per_task is not None and items_per_task > 0 and cur_run_keys:
        dedicated_target = max(dedicated_target, int(items_per_task) * len(cur_run_keys))

    generated_pool, _unused_inf_data, generated_stats = _make_ttt_and_infer_datasets_with_targets(
        mc,
        all_task_data,
        cur_run_keys,
        dedicated_target,
        0,
        airv_enabled_for_run=False,
    )
    combined_pool = [
        item
        for item in _dedupe_dict_items(existing_pool + list(generated_pool or []))
        if _is_self_ttt_seed_item(item)
    ]
    selected = _select_self_ttt_seed_items(
        combined_pool,
        target_total=target_total,
        items_per_task=items_per_task,
        rng=random.Random(rng_seed + 17),
    )
    return selected, {
        "requested_items": target_total,
        "selected_items": len(selected),
        "available_seed_items": len(combined_pool),
        "available_existing_seed_items": len(existing_pool),
        "seed_items_source": "existing_plus_generated_ttt_items",
        "generated_seed_stats": generated_stats,
    }


def _build_self_ttt_inference_payload(
    seed_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    infer_payload: dict[str, Any] = {}
    seed_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(seed_items):
        prompt_task = item.get("prompt_task")
        if not isinstance(prompt_task, dict):
            continue
        pseudo_key = f"__self_ttt__{idx}"
        infer_payload[pseudo_key] = {
            "tasks": [prompt_task],
            "decs": [{}],
            "base_task": prompt_task,
        }
        seed_map[pseudo_key] = item
    return infer_payload, seed_map


def _candidate_text_matches_target(candidate_text: str, target_text: str) -> bool:
    candidate_grid = output_to_grid(candidate_text)
    target_grid = output_to_grid(target_text)
    if candidate_grid is not None and target_grid is not None:
        return candidate_grid == target_grid
    return str(candidate_text).strip() == str(target_text).strip()


def _select_self_ttt_label_from_candidates(
    texts: list[str],
    target_text: str,
    *,
    allow_incorrect_answers: bool,
) -> tuple[str | None, bool]:
    first_parseable: str | None = None
    for text in texts or []:
        candidate = "" if text is None else str(text)
        if not candidate.strip():
            continue
        if _candidate_text_matches_target(candidate, target_text):
            return candidate, True
        if first_parseable is None and output_to_grid(candidate) is not None:
            first_parseable = candidate
    if allow_incorrect_answers and first_parseable is not None:
        return first_parseable, False
    return None, False


def _normalize_self_ttt_label_source(raw_value: Any) -> str:
    value = str(raw_value or "generated").strip().lower()
    if value in {"target", "targets", "true", "truth", "ground_truth", "ground-truth", "gold", "oracle"}:
        return "target"
    return "generated"


def _build_self_ttt_target_training_items(
    seed_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_items: list[dict[str, Any]] = []
    stats = {
        "requested_items": len(seed_items),
        "items_with_predictions": 0,
        "kept_items": 0,
        "correct_items": 0,
        "incorrect_items": 0,
        "skipped_no_predictions": 0,
        "skipped_unusable_predictions": 0,
        "label_source": "target",
    }

    for item in seed_items:
        prompt = str(item.get("prompt") or "")
        target_text = str(item.get("target") or "")
        if not prompt.strip() or not target_text.strip():
            stats["skipped_unusable_predictions"] += 1
            continue
        stats["kept_items"] += 1
        stats["correct_items"] += 1
        train_item = {
            "prompt": prompt,
            "target": target_text,
            "correct_answer": target_text,
            "task_key": str(item.get("task_key") or ""),
            "augmentation": item.get("augmentation"),
            "self_ttt_label_correct": True,
            "self_ttt_label_source": "target",
        }
        if item.get("target_grid") is not None:
            train_item["prompt_task"] = copy.deepcopy(item.get("prompt_task"))
            train_item["target_grid"] = output_to_grid(target_text)
        train_items.append(train_item)

    return train_items, stats


def _build_self_ttt_training_items(
    seed_map: dict[str, dict[str, Any]],
    raw_pred: dict[str, Any],
    *,
    allow_incorrect_answers: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_items: list[dict[str, Any]] = []
    stats = {
        "requested_items": len(seed_map),
        "items_with_predictions": 0,
        "kept_items": 0,
        "correct_items": 0,
        "incorrect_items": 0,
        "skipped_no_predictions": 0,
        "skipped_unusable_predictions": 0,
        "label_source": "generated",
    }

    for pseudo_key, item in seed_map.items():
        preds_for_item = raw_pred.get(pseudo_key) or []
        if not preds_for_item or not isinstance(preds_for_item, list):
            stats["skipped_no_predictions"] += 1
            continue
        aug_res = preds_for_item[0] if isinstance(preds_for_item[0], dict) else {}
        texts = aug_res.get("texts") or []
        if texts:
            stats["items_with_predictions"] += 1
        label_text, is_correct = _select_self_ttt_label_from_candidates(
            texts,
            str(item.get("target") or ""),
            allow_incorrect_answers=allow_incorrect_answers,
        )
        if not label_text:
            stats["skipped_unusable_predictions"] += 1
            continue
        stats["kept_items"] += 1
        if is_correct:
            stats["correct_items"] += 1
        else:
            stats["incorrect_items"] += 1
        train_item = {
            "prompt": str(item.get("prompt") or ""),
            "target": label_text,
            "correct_answer": label_text,
            "task_key": str(item.get("task_key") or ""),
            "augmentation": item.get("augmentation"),
            "self_ttt_label_correct": bool(is_correct),
            "self_ttt_label_source": "generated",
        }
        if item.get("target_grid") is not None:
            train_item["prompt_task"] = copy.deepcopy(item.get("prompt_task"))
            train_item["target_grid"] = output_to_grid(label_text)
        train_items.append(train_item)

    return train_items, stats


def _apply_self_ttt_train_overrides(args: dict[str, Any], self_ttt_cfg: dict[str, Any]) -> None:
    override_pairs: list[tuple[str, str, Any]] = [
        ("learning_rate", "learning_rate", _coerce_float_value),
        ("weight_decay", "weight_decay", _coerce_float_value),
        ("warmup_ratio", "warmup_ratio", _coerce_float_value),
        ("num_train_epochs", "num_train_epochs", _coerce_int_value),
        ("gradient_accumulation_steps", "gradient_accumulation_steps", _coerce_int_value),
        ("train_batch_size", "per_device_train_batch_size", _coerce_int_value),
        ("max_steps", "max_steps", _coerce_int_value),
        ("logging_steps", "logging_steps", _coerce_int_value),
    ]
    for src_key, dest_key, coerce_fn in override_pairs:
        raw_value = self_ttt_cfg.get(src_key)
        if raw_value is None:
            continue
        resolved = coerce_fn(raw_value)
        if resolved is None:
            continue
        args[dest_key] = resolved


def _record_self_ttt_run_stats(run_stats: dict[str, Any], stage: str, info: dict[str, Any] | None) -> None:
    if not isinstance(run_stats, dict) or not isinstance(info, dict):
        return
    prefix = f"self_ttt_{stage}_"
    run_stats[prefix + "seed_items"] = int(info.get("selected_items") or 0)
    run_stats[prefix + "requested_items"] = int(info.get("requested_items") or 0)
    label_stats = info.get("label_stats") or {}
    if isinstance(label_stats, dict):
        run_stats[prefix + "train_items"] = int(label_stats.get("kept_items") or 0)
        run_stats[prefix + "correct_items"] = int(label_stats.get("correct_items") or 0)
        run_stats[prefix + "incorrect_items"] = int(label_stats.get("incorrect_items") or 0)
        run_stats[prefix + "label_source"] = str(label_stats.get("label_source") or info.get("label_source") or "")
    run_stats[prefix + "success"] = bool(info.get("success", False))


def _run_self_ttt_stage(
    mc: ModelContext,
    runtime: RuntimeContext,
    run_logger: RunLogger,
    run_num: int,
    *,
    stage: str,
    source_model_path: str,
    desired_output_path: str,
    all_task_data: dict[str, Any],
    cur_run_keys: list[str],
    existing_ttt_items: list[Any] | None,
) -> tuple[bool, str, dict[str, Any]]:
    self_ttt_cfg = _get_self_ttt_cfg(mc)
    info: dict[str, Any] = {
        "enabled": bool(_truthy(self_ttt_cfg.get("enabled"))),
        "stage": stage,
        "success": False,
        "requested_items": 0,
        "selected_items": 0,
    }
    if not _self_ttt_stage_enabled(self_ttt_cfg, stage):
        return False, source_model_path, info

    seed_items, seed_info = _prepare_self_ttt_seed_items(
        mc,
        all_task_data,
        cur_run_keys,
        existing_ttt_items,
        run_num=run_num,
    )
    info.update(seed_info)
    if not seed_items:
        print(f"Self-TTT ({stage}) skipped: no eligible seed items.")
        return False, source_model_path, info

    allow_incorrect_answers = bool(self_ttt_cfg.get("allow_incorrect_answers", False))
    label_source = _normalize_self_ttt_label_source(self_ttt_cfg.get("label_source", "generated"))
    info["label_source"] = label_source
    if label_source == "target":
        print(
            f"Running Self-TTT ({stage}) target-label control on {len(seed_items)} random item(s) "
            f"(allow_incorrect_answers ignored)."
        )
        train_items, label_stats = _build_self_ttt_target_training_items(seed_items)
    else:
        infer_payload, seed_map = _build_self_ttt_inference_payload(seed_items)
        if not infer_payload:
            print(f"Self-TTT ({stage}) skipped: could not build inference payload.")
            return False, source_model_path, info

        print(
            f"Running Self-TTT ({stage}) generation on {len(infer_payload)} item(s) "
            f"(allow_incorrect_answers={allow_incorrect_answers})..."
        )
        raw_pred = _infer_for_payload(
            source_model_path,
            infer_payload,
            mc,
            runtime_budget_seconds=_runtime_budget_seconds(
                runtime.start_time,
                model_deadline=getattr(runtime, "current_model_deadline", None),
            ),
        )

        train_items, label_stats = _build_self_ttt_training_items(
            seed_map,
            raw_pred,
            allow_incorrect_answers=allow_incorrect_answers,
        )
    info["label_stats"] = label_stats
    if not train_items:
        print(f"Self-TTT ({stage}) skipped: {label_source} label source produced no usable items.")
        return False, source_model_path, info

    train_ds = _prep_ttt_dataset(
        train_items,
        include_grid_features=_grid_feature_targets_enabled(mc),
    )
    if not train_ds:
        print(f"Self-TTT ({stage}) skipped: pseudo-labeled dataset is empty.")
        return False, source_model_path, info

    args = _build_train_args(
        mc,
        seed=int(time.time() * 1000) % 100000 + run_num + (0 if stage == "before" else 50_000),
        enable_tf=mc.get("enable_token_filtering", "general", True),
        phase="self_ttt",
    )
    _apply_self_ttt_train_overrides(args, self_ttt_cfg)
    runtime_budget_seconds = _runtime_budget_seconds(
        runtime.start_time,
        model_deadline=getattr(runtime, "current_model_deadline", None),
    )
    if runtime_budget_seconds is not None:
        args["runtime_budget_seconds"] = runtime_budget_seconds
    self_ttt_save_steps = self_ttt_cfg.get("save_steps")
    _configure_ttt_checkpoint_args(
        args,
        len(train_ds),
        mc,
        context=f"Self-TTT ({stage})",
        explicit_save_steps=self_ttt_save_steps,
        fallback_save_steps=(
            self_ttt_save_steps if self_ttt_save_steps is not None else mc.get("save_steps", "training", None)
        ),
    )
    if hasattr(run_logger, "run_id"):
        args["run_id"] = run_logger.run_id

    allowed_columns = {"prompt", "correct_answer", *DIFFERENCE_MAP_COLUMNS, *GRID_FEATURE_COLUMNS}
    if bool(mc.get("ttt_grouped_batching", "training", False)):
        allowed_columns.add("ttt_group_key")
    extra_columns = [col for col in getattr(train_ds, "column_names", []) if col not in allowed_columns]
    train_ds_core = train_ds.remove_columns(extra_columns) if extra_columns else train_ds
    output_path, needs_promote = _resolve_safe_training_output_path(
        source_model_path,
        desired_output_path,
        phase_tag=f"self_ttt_{stage}_run_{run_num + 1}",
    )

    try:
        metrics = train_distributed(source_model_path, train_ds_core, output_path, args)
        if not _directory_has_model_weights(output_path):
            contents = os.listdir(output_path) if os.path.exists(output_path) else []
            print(
                f"Self-TTT ({stage}) completed without model weights at {output_path}. "
                f"Files: {contents}"
            )
            if os.path.exists(output_path) and not _paths_equivalent(output_path, source_model_path):
                cleanup_directories([output_path])
            return False, source_model_path, info
        final_output_path = (
            _finalize_training_output_path(output_path, desired_output_path)
            if needs_promote
            else desired_output_path
        )
        info["success"] = True
        info["metrics"] = metrics
        info["output_path"] = final_output_path
        print(
            f"Self-TTT ({stage}) kept {label_stats.get('kept_items', 0)}/{label_stats.get('requested_items', 0)} "
            f"{label_source} labels and wrote {final_output_path}"
        )
        return True, final_output_path, info
    except Exception as exc:
        print(f"Self-TTT ({stage}) failed for {mc.model_basename}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        if os.path.exists(output_path) and not _paths_equivalent(output_path, source_model_path):
            cleanup_directories([output_path])
        return False, source_model_path, info
    finally:
        _safe_gpu_clear()


def _maybe_apply_refine_training_to_ttt(ttt_items: list, model_path_for_config: str):
    if DISABLE_REFINEMENT:
        return ttt_items
    return apply_refine_training(ttt_items, model_path_for_config)


def _sanitize_task_dirname(task_key: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(task_key or "task"))
    return sanitized[:120] or "task"


def _build_giotto_reload_path(task_key: str, run_num: int) -> str:
    root = f"{config.RELOAD_PATH}_giotto"
    return os.path.join(root, f"run_{run_num + 1}", _sanitize_task_dirname(task_key))


def _giotto_reload_root_path() -> Path:
    """Return the private root used for task-local Giotto training artifacts."""
    return Path(f"{config.RELOAD_PATH}_giotto").expanduser().resolve()


def _giotto_storage_size_bytes(path: Path) -> int:
    """Measure a Giotto artifact without following symlinks outside its root."""
    try:
        if path.is_symlink():
            return 0
        if path.is_file():
            return int(path.stat().st_size)
        if not path.is_dir():
            return 0
        total = 0
        for root, _dirs, files in os.walk(path, followlinks=False):
            for name in files:
                child = Path(root) / name
                with suppress(OSError):
                    if not child.is_symlink():
                        total += int(child.stat().st_size)
        return total
    except OSError:
        return 0


def _giotto_storage_cleanup_enabled() -> bool:
    """Resolve the explicit deployment cleanup policy."""
    if bool(getattr(config, "PRESERVE_FINETUNED_MODEL", False)):
        return False
    # The Giotto cascade sets this explicitly.  When absent, retain the
    # historical local worker cleanup and leave failed paths available for
    # research recovery.
    return _env_truthy("GIOTTO_CLEANUP_AFTER_PERSIST", False)


def _giotto_storage_paths(
    task_key: str,
    run_num: int,
    *,
    model_path: str | None = None,
) -> list[Path]:
    """Resolve only task checkpoints and their sibling prepared-data spill dirs.

    The guard is deliberately stricter than ``cleanup_directories``: a custom
    model path is accepted only when it is a descendant of the Giotto root,
    and symlinks are never removed.  Diagnostics live below ``artifacts/`` and
    are therefore outside this set and remain available for later inspection.
    """
    root = _giotto_reload_root_path()
    expected = Path(_build_giotto_reload_path(task_key, run_num)).expanduser()
    candidates = [expected]
    if model_path:
        candidates.append(Path(str(model_path)).expanduser())

    resolved: list[Path] = []

    def add_if_safe(candidate: Path) -> None:
        if candidate.is_symlink():
            return
        try:
            candidate_resolved = candidate.resolve()
            candidate_resolved.relative_to(root)
        except (OSError, ValueError):
            return
        if not candidate_resolved.exists():
            return
        if candidate_resolved == root or candidate_resolved in resolved:
            return
        resolved.append(candidate_resolved)

    for candidate in candidates:
        add_if_safe(candidate)

    # ``Dataset.save_to_disk`` creates this sibling before spawning the
    # training worker.  The executor normally removes it in its own finally,
    # but the bounded sweep catches a process killed during that handoff.
    parent = expected.parent
    temp_prefix = f"{expected.name}__train_dataset_prepared__pid"
    try:
        for candidate in parent.glob(f"{temp_prefix}*"):
            add_if_safe(candidate)
    except OSError:
        pass
    return resolved


def _cleanup_giotto_storage_after_persist(
    task_key: str,
    run_num: int,
    *,
    predictions_persisted: bool,
    cleanup_allowed: bool = True,
    terminal_stage: bool = False,
    model_path: str | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Remove task-local Giotto artifacts after a durable submission snapshot.

    A failed or interrupted persistence call leaves artifacts in place until a
    durable snapshot exists.  At a completed task boundary, the deployment
    cleanup policy may then remove even failed task-local artifacts.  The
    ``PRESERVE_FINETUNED_MODEL`` setting and explicit Giotto cleanup opt-out
    are honored before any filesystem change.
    """
    paths = _giotto_storage_paths(task_key, run_num, model_path=model_path)
    retained_before = sum(_giotto_storage_size_bytes(path) for path in paths)
    result: dict[str, Any] = {
        "task_key": str(task_key),
        "run_num": int(run_num),
        "reason": str(reason or ""),
        "paths": [str(path) for path in paths],
        "removed_bytes": 0,
        "retained_bytes": retained_before,
    }
    if not predictions_persisted:
        result["status"] = "deferred"
        return result
    if not cleanup_allowed and not terminal_stage:
        # A committed snapshot can still represent an earlier partial run.  A
        # task with no new prediction keeps its failed checkpoint for recovery.
        result["status"] = "retained_failed"
        return result
    if not _giotto_storage_cleanup_enabled():
        result["status"] = "preserved" if bool(getattr(config, "PRESERVE_FINETUNED_MODEL", False)) else "disabled"
        return result
    if not paths:
        result["status"] = "nothing_to_clean"
        result["retained_bytes"] = 0
        return result

    try:
        cleanup_directories([str(path) for path in paths])
    except Exception as exc:  # pragma: no cover - cleanup helper is defensive
        result["error"] = f"{type(exc).__name__}: {exc}"

    retained_after = sum(_giotto_storage_size_bytes(path) for path in paths)
    result["removed_bytes"] = max(0, retained_before - retained_after)
    result["retained_bytes"] = retained_after
    result["status"] = "cleaned" if retained_after == 0 else "partial_error"
    if result["status"] == "partial_error":
        result.setdefault("error", "one or more Giotto artifacts remain after cleanup")
    print(
        "[Giotto] Storage cleanup: "
        + json.dumps(
            {
                "task_key": str(task_key),
                "run_num": int(run_num),
                "status": result["status"],
                "removed_bytes": result["removed_bytes"],
                "retained_bytes": result["retained_bytes"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


def _cleanup_giotto_run_storage_after_persist(
    work_units: list[dict[str, Any]],
    run_num: int,
    *,
    predictions_persisted: bool,
    eligible_task_keys: set[str] | None = None,
    terminal_stage: bool = False,
    reason: str = "",
) -> dict[str, Any]:
    """Sweep every unit in a completed Giotto run for crash leftovers."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for unit in work_units or []:
        if not isinstance(unit, dict):
            continue
        task_key = str(unit.get("base_key") or "")
        if not task_key:
            keys = [str(key) for key in (unit.get("task_keys") or []) if str(key)]
            task_key = keys[0] if keys else ""
        if not task_key or task_key in seen:
            continue
        seen.add(task_key)
        cleanup_allowed = eligible_task_keys is None or task_key in eligible_task_keys
        records.append(
            _cleanup_giotto_storage_after_persist(
                task_key,
                run_num,
                predictions_persisted=predictions_persisted,
                cleanup_allowed=cleanup_allowed,
                terminal_stage=terminal_stage,
                reason=reason,
            )
        )
    statuses = [str(record.get("status")) for record in records]
    if not records:
        status = "nothing_to_clean"
    elif any(status == "partial_error" for status in statuses):
        status = "partial_error"
    elif any(status == "deferred" for status in statuses):
        status = "deferred"
    elif any(status == "retained_failed" for status in statuses):
        status = "retained_failed"
    elif any(status == "cleaned" for status in statuses):
        status = "cleaned"
    elif any(status == "preserved" for status in statuses):
        status = "preserved"
    elif any(status == "disabled" for status in statuses):
        status = "disabled"
    else:
        status = "nothing_to_clean"
    return {
        "status": status,
        "run_num": int(run_num),
        "records": records,
        "removed_bytes": sum(int(record.get("removed_bytes", 0) or 0) for record in records),
        "retained_bytes": sum(int(record.get("retained_bytes", 0) or 0) for record in records),
    }


def _build_giotto_diagnostics_dir(run_id: str | None, run_num: int) -> str | None:
    if not run_id:
        return None
    return os.path.join(
        "artifacts",
        "giotto_diagnostics",
        _sanitize_task_dirname(str(run_id)),
        f"run_{run_num + 1}",
    )


def _estimate_giotto_optimizer_steps(num_items: int, epochs: int, mc: ModelContext) -> int:
    try:
        batch_size = max(1, int(mc.get("train_batch_size", "training", 1) or 1))
    except Exception:
        batch_size = 1
    try:
        grad_accum = max(1, int(mc.get("gradient_accumulation_steps", "training", 1) or 1))
    except Exception:
        grad_accum = 1
    return int(math.ceil(max(0, num_items) / max(1, batch_size * grad_accum)) * max(1, epochs))


def _task_seed(task_key: str, run_num: int, extra: int = 0) -> int:
    base = sum((idx + 1) * ord(ch) for idx, ch in enumerate(str(task_key or "")))
    return int((run_num + 1) * 100_003 + base + extra)


def _run_giotto_task_ttt(
    mc: ModelContext,
    giotto_settings: GiottoSettings,
    task_key: str,
    run_num: int,
    train_ds,
    *,
    runtime_budget_seconds: int | None = None,
    log_prefix: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    allowed_columns = {"prompt", "correct_answer", *DIFFERENCE_MAP_COLUMNS, *GRID_FEATURE_COLUMNS}
    if bool(mc.get("ttt_grouped_batching", "training", False)):
        allowed_columns.add("ttt_group_key")
    extra_columns = [col for col in getattr(train_ds, "column_names", []) if col not in allowed_columns]
    train_ds_core = train_ds.remove_columns(extra_columns) if extra_columns else train_ds
    args = _build_train_args(
        mc,
        seed=_task_seed(task_key, run_num, extra=17),
        enable_tf=False,
        phase="ttt",
    )
    reload_path = _build_giotto_reload_path(task_key, run_num)
    os.makedirs(os.path.dirname(reload_path), exist_ok=True)
    batch_size = int(args.get("per_device_train_batch_size", 1) or 1)
    grad_accum = int(args.get("gradient_accumulation_steps", 1) or 1)
    max_input_length = int(args.get("max_input_length", giotto_settings.max_input_length) or giotto_settings.max_input_length)
    max_target_length = int(
        args.get("max_target_length", giotto_settings.max_target_length) or giotto_settings.max_target_length
    )
    args["num_train_epochs"] = int(max(1, giotto_settings.ttt_train_epochs))
    args["save_adapter_only"] = bool(args.get("use_lora", False))
    if log_prefix:
        args["stdout_prefix"] = str(log_prefix)
    if runtime_budget_seconds is not None:
        args["runtime_budget_seconds"] = int(max(5, runtime_budget_seconds))
    use_mixed_precision = bool(args.get("use_mixed_precision", False))
    use_bf16 = bool(args.get("use_bf16", False))
    use_fp16 = bool(args.get("use_fp16", False))
    attempts = max(1, giotto_settings.oom_retries + 1)
    last_error: Exception | None = None
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for attempt_idx in range(attempts):
        args["per_device_train_batch_size"] = batch_size
        args["gradient_accumulation_steps"] = grad_accum
        args["max_input_length"] = max_input_length
        args["max_target_length"] = max_target_length
        args["use_mixed_precision"] = use_mixed_precision
        args["use_bf16"] = use_bf16
        args["use_fp16"] = use_fp16
        if os.path.exists(reload_path):
            cleanup_directories([reload_path])
        try:
            metrics = train_distributed(mc.model_path, train_ds_core, reload_path, args)
            if _directory_has_model_weights(reload_path):
                return reload_path, metrics
            return mc.model_path, metrics
        except Exception as exc:
            last_error = exc
            lowered = str(exc).lower()
            if any(token in lowered for token in ("non-finite", "nonfinite", "nan")):
                if attempt_idx >= attempts - 1:
                    raise
                if use_mixed_precision or use_bf16 or use_fp16:
                    use_mixed_precision = False
                    use_bf16 = False
                    use_fp16 = False
                    print(
                        f"[Giotto] Non-finite loss during task-local TTT for {task_key}; "
                        "retrying with full precision."
                    )
                    _safe_gpu_clear()
                    continue
                raise
            if "out of memory" not in lowered and "oom" not in lowered:
                raise
            if attempt_idx >= attempts - 1:
                raise
            if batch_size > 1:
                next_batch = max(1, batch_size // 2)
                grad_accum = max(1, grad_accum * 2)
                print(
                    f"[Giotto] OOM during task-local TTT for {task_key}; "
                    f"retrying with batch_size={next_batch}, grad_accum={grad_accum}"
                )
                batch_size = next_batch
            else:
                next_input = max(1024, max_input_length // 2)
                next_target = max(256, max_target_length // 2)
                if next_input == max_input_length and next_target == max_target_length:
                    raise
                max_input_length = next_input
                max_target_length = next_target
                print(
                    f"[Giotto] OOM during task-local TTT for {task_key}; "
                    f"retrying with max_input_length={max_input_length}, "
                    f"max_target_length={max_target_length}"
                )
            _safe_gpu_clear()
    if last_error is not None:
        raise last_error
    return mc.model_path, None


def _giotto_device_for_rank(rank: int) -> str:
    raw_devices = os.getenv("GIOTTO_CUDA_DEVICE_IDS") or os.getenv("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in str(raw_devices).split(",") if item.strip()]
    if rank < len(devices):
        return devices[rank]
    return str(rank)


def _resolve_giotto_worker_processes(settings: GiottoSettings, active_task_count: int) -> int:
    if active_task_count <= 1 or settings.force_single_worker:
        return 1
    if not (torch and torch.cuda.is_available()):
        return 1
    try:
        visible_gpu_count = int(torch.cuda.device_count())
    except Exception:
        visible_gpu_count = 0
    if visible_gpu_count <= 1:
        return 1

    requested = int(settings.worker_processes or 0)
    for env_name in ("GIOTTO_NUM_PROCS", "GIOTTO_WORKER_PROCESSES", "GIOTTO_NUM_WORKERS"):
        raw = os.getenv(env_name)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            requested = int(raw)
            break
        except Exception:
            continue
    if requested <= 0:
        requested = visible_gpu_count
    return max(1, min(requested, visible_gpu_count, active_task_count))


def _giotto_base_task_id(task_key: str) -> str:
    head, sep, tail = str(task_key).rpartition("_")
    if sep and tail.isdigit() and head != "task":
        return head
    return str(task_key)


def _build_giotto_work_units(
    active_task_keys: list[str],
    *,
    group_all_tasks: bool = False,
    task_group_size: int | None = 1,
    group_itemized_test_items: bool = False,
) -> list[dict[str, Any]]:
    if group_all_tasks:
        return [
            {
                "base_key": f"group_all_{len(active_task_keys)}",
                "task_keys": list(active_task_keys),
                "group_all_tasks": True,
            }
        ] if active_task_keys else []

    should_group = group_itemized_test_items or (task_group_size is not None and task_group_size > 1)

    if not should_group:
        return [
            {"base_key": str(task_key), "task_keys": [str(task_key)], "group_all_tasks": False}
            for task_key in active_task_keys
        ]
    grouped: dict[str, list[str]] = {}
    for task_key in active_task_keys:
        base_key = _giotto_base_task_id(task_key)
        grouped.setdefault(base_key, []).append(task_key)
    return [
        {"base_key": base_key, "task_keys": task_keys, "group_all_tasks": False}
        for base_key, task_keys in grouped.items()
    ]



def _build_giotto_group_training_task(all_task_data: dict[str, Any], item_keys: list[str]) -> dict[str, Any] | None:
    for item_key in item_keys:
        item_task = all_task_data.get(item_key)
        if isinstance(item_task, dict):
            return {"train": copy.deepcopy(item_task.get("train", []) or []), "test": []}
    return None


def _build_giotto_unit_training_tasks(
    all_task_data: dict[str, Any],
    item_keys: list[str],
    *,
    group_all_tasks: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    tasks: list[tuple[str, dict[str, Any]]] = []
    seen_base_keys: set[str] = set()
    for item_key in item_keys:
        item_task = all_task_data.get(item_key)
        if not isinstance(item_task, dict):
            continue
        base_key = _giotto_base_task_id(item_key)
        if base_key in seen_base_keys:
            continue
        seen_base_keys.add(base_key)
        tasks.append((base_key, {"train": copy.deepcopy(item_task.get("train", []) or []), "test": []}))
        if not group_all_tasks:
            break
    return tasks


def _build_giotto_worker_model_context(payload: dict[str, Any]) -> ModelContext:
    settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
    model_path = str(payload.get("model_path") or "")
    setting_getter = _model_getter(settings, model_path)
    return ModelContext(
        model_idx=int(payload.get("model_idx", -1)),
        model_path=model_path,
        model_basename=str(payload.get("model_basename") or clean_model_basename(model_path)),
        settings=settings,
        get=setting_getter,
        is_causal=bool(payload.get("is_causal", False)),
        is_coda=bool(payload.get("is_coda", False)),
        ttt_enabled=bool(payload.get("ttt_enabled", True)),
        airv_enabled=bool(payload.get("airv_enabled", True)),
        self_ensemble_runs=int(payload.get("self_ensemble_runs", 1) or 1),
        task_group_size=payload.get("task_group_size"),
        group_itemized_test_items=bool(payload.get("group_itemized_test_items", False)),
        model_averaging=bool(payload.get("model_averaging", False)),
        ensemble=payload.get("ensemble") if isinstance(payload.get("ensemble"), dict) else {},
        scaling_enabled_for_model=bool(payload.get("scaling_enabled_for_model", False)),
        prompt_general_prefix=str(payload.get("prompt_general_prefix") or ""),
        prompt_refine_prefix=str(payload.get("prompt_refine_prefix") or ""),
        prompt_format=str(payload.get("prompt_format") or "legacy"),
        power_sampling_cfg=payload.get("power_sampling_cfg")
        if isinstance(payload.get("power_sampling_cfg"), dict)
        else None,
    )


def _giotto_task_wave_worker(rank: int, payload: dict[str, Any], shared_dict, work_queue: Any | None = None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _giotto_device_for_rank(rank)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch is not None:
        with suppress(Exception):
            torch.set_default_device("cpu")
        with suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.set_device(0)

    work_units_by_rank = payload.get("work_units_by_rank") or {}
    work_units = list(work_units_by_rank.get(rank, []))
    queue_mode = work_queue is not None
    if not work_units and not queue_mode:
        task_keys_by_rank = payload.get("task_keys_by_rank") or {}
        work_units = [
            {"base_key": _giotto_base_task_id(task_key), "task_keys": [task_key]}
            for task_key in list(task_keys_by_rank.get(rank, []))
        ]
    mc = _build_giotto_worker_model_context(payload.get("model_context") or {})
    giotto_settings = GiottoSettings.from_model_settings(mc.settings)
    all_task_data = payload.get("all_task_data") if isinstance(payload.get("all_task_data"), dict) else {}
    run_num = int(payload.get("run_num", 0) or 0)
    run_id = str(payload.get("run_id") or "")
    start_time = float(payload.get("start_time") or time.time())
    model_deadline_raw = payload.get("model_deadline")
    model_deadline = float(model_deadline_raw) if model_deadline_raw is not None else None
    active_task_count = int(payload.get("active_task_count", len(work_units)) or len(work_units) or 1)
    worker_count = int(payload.get("worker_count", 1) or 1)
    gpu_memory_gb = _detect_total_gpu_memory_gb()

    rank_stats = {
        "ttt_items": 0,
        "inference_items": 0,
        "raw_outputs": 0,
        "parsed_outputs": 0,
        "valid_outputs": 0,
    }
    raw_predictions: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    completed_keys: list[str] = []
    completed_artifacts: list[dict[str, Any]] = []
    stop_requested = False
    active_unit: dict[str, Any] | None = None

    def _publish_rank_state() -> None:
        with suppress(Exception):
            shared_dict[rank] = {
                "raw_predictions": dict(raw_predictions),
                "stats": dict(rank_stats),
                "errors": list(errors),
                "completed_keys": list(completed_keys),
                "completed_artifacts": list(completed_artifacts),
                "stop_requested": stop_requested,
                "active_unit": dict(active_unit) if isinstance(active_unit, dict) else None,
                "last_heartbeat": time.time(),
            }

    print(
        f"[Giotto Rank {rank}] device={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        + (
            "using shared task queue"
            if queue_mode
            else f"assigned={[(unit.get('base_key'), unit.get('task_keys')) for unit in work_units]}"
        ),
        flush=True,
    )

    local_pos = 0
    while True:
        if queue_mode:
            if not _giotto_has_runway(start_time, model_deadline=model_deadline):
                print(
                    f"[Giotto Rank {rank}] Deadline guard reached before next queued task; "
                    f"remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s "
                    f"guard={_giotto_deadline_guard_seconds():.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                stop_requested = True
                break
            try:
                unit = work_queue.get_nowait()
            except queue.Empty:
                break
            except Exception as exc:
                if exc.__class__.__name__ == "Empty":
                    break
                raise
            local_pos += 1
        else:
            if local_pos >= len(work_units):
                break
            unit = work_units[local_pos]
            local_pos += 1

        base_key = str(unit.get("base_key") or "")
        item_keys = [str(key) for key in (unit.get("task_keys") or []) if str(key)]
        if not item_keys:
            continue
        active_unit = dict(unit)
        _publish_rank_state()
        if not _giotto_has_runway(start_time, model_deadline=model_deadline):
            print(
                f"[Giotto Rank {rank}] Deadline guard reached before {base_key}; "
                f"remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s "
                f"guard={_giotto_deadline_guard_seconds():.0f}s",
                file=sys.stderr,
                flush=True,
            )
            stop_requested = True
            break
        unit_training_tasks = _build_giotto_unit_training_tasks(
            all_task_data,
            item_keys,
            group_all_tasks=bool(unit.get("group_all_tasks")),
        )
        if not unit_training_tasks:
            continue

        remaining_time_seconds = _remaining_runtime_seconds(start_time, model_deadline=model_deadline)
        if queue_mode:
            parallel_task_slots_remaining = max(1, math.ceil(max(1, active_task_count) / max(1, worker_count)))
        else:
            parallel_task_slots_remaining = max(
                1,
                math.ceil(max(1, active_task_count - ((local_pos - 1) * worker_count)) / max(1, worker_count)),
            )
        task_settings, budget_info = _resolve_giotto_runtime_settings(
            giotto_settings,
            model_settings=mc.settings,
            total_time_seconds=float(config.TOTAL_TIME),
            remaining_time_seconds=remaining_time_seconds,
            active_task_count=active_task_count,
            tasks_remaining=parallel_task_slots_remaining,
            gpu_memory_gb=gpu_memory_gb,
        )
        task_seed = _task_seed(base_key or item_keys[0], run_num)
        task_budget_seconds = max(
            5.0,
            min(
                remaining_time_seconds,
                remaining_time_seconds
                if queue_mode
                else float(budget_info.get("seconds_per_task", remaining_time_seconds) or remaining_time_seconds),
            ),
        )
        task_deadline = None if queue_mode else time.time() + task_budget_seconds
        inference_reserve_seconds = _estimate_giotto_inference_reserve_seconds(
            task_settings,
            task_budget_seconds=task_budget_seconds,
        )
        ttt_budget_seconds = max(0.0, task_budget_seconds - inference_reserve_seconds)
        task_stage = "ttt"
        model_for_run = mc.model_path
        try:
            print(
                f"[Giotto Rank {rank}] Task {local_pos}/"
                f"{payload.get('active_task_count') if queue_mode else len(work_units)}: {base_key} "
                f"({len(item_keys)} test item(s): {', '.join(item_keys)}) | "
                f"budget={task_budget_seconds:.0f}s ttt={ttt_budget_seconds:.0f}s "
                f"profile={budget_info.get('profile', 'base')}",
                flush=True,
            )
            ttt_items: list[dict[str, Any]] = []
            train_ds = None
            if task_settings.skip_task_ttt:
                print(
                    f"[Giotto Rank {rank}] Decode-only mode for {base_key}; "
                    f"skipping task-local TTT and using {mc.model_path}",
                    flush=True,
                )
            else:
                for train_task_key, train_task in unit_training_tasks:
                    ttt_items.extend(
                        build_giotto_ttt_items(
                            train_task,
                            task_settings,
                            task_key=train_task_key,
                            seed=_task_seed(train_task_key, run_num),
                        )
                    )
                limited_ttt_items = _limit_giotto_ttt_items(
                    ttt_items,
                    max_items=int(task_settings.ttt_max_items),
                    seed=task_seed + 7919,
                )
                if len(limited_ttt_items) != len(ttt_items):
                    print(
                        f"[Giotto Rank {rank}] Capped TTT items for {base_key}: "
                        f"{len(ttt_items)} -> {len(limited_ttt_items)}",
                        file=sys.stderr,
                        flush=True,
                    )
                ttt_items = limited_ttt_items
                print(
                    f"[Giotto Rank {rank}] Built {len(ttt_items)} TTT examples for {base_key}; "
                    f"training_tasks={len(unit_training_tasks)} "
                    f"epochs={int(max(1, task_settings.ttt_train_epochs))} "
                    f"estimated_optimizer_steps~{_estimate_giotto_optimizer_steps(len(ttt_items), int(max(1, task_settings.ttt_train_epochs)), mc)}",
                    flush=True,
                )
                rank_stats["ttt_items"] += len(ttt_items)
                train_ds = _prep_ttt_dataset(
                    ttt_items,
                    include_grid_features=_grid_feature_targets_enabled(mc),
                )
            if mc.model_basename.startswith("local-dummy"):
                raw_pred = {
                    item_key: [
                        {
                            "texts": ["5 2 2 01 01 10", "5 2 2 01 10 01"],
                            "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}},
                        }
                    ]
                    for item_key in item_keys
                }
            else:
                if train_ds is not None and len(train_ds) > 0 and ttt_budget_seconds >= 10.0:
                    ttt_deadline = time.time() + ttt_budget_seconds
                    ttt_runtime_budget = _giotto_runtime_budget_seconds(
                        start_time,
                        model_deadline=model_deadline,
                        stage_deadline=ttt_deadline,
                    )
                    if ttt_runtime_budget is None:
                        print(
                            f"[Giotto Rank {rank}] Skipping task-local TTT for {base_key}; "
                            "not enough guarded runtime remains.",
                            file=sys.stderr,
                            flush=True,
                        )
                        model_for_run = mc.model_path
                    else:
                        try:
                            model_for_run, _task_metrics = _run_giotto_task_ttt(
                                mc,
                                task_settings,
                                base_key or item_keys[0],
                                run_num,
                                train_ds,
                                runtime_budget_seconds=ttt_runtime_budget,
                                log_prefix=f"[Giotto Rank {rank}][Train] ",
                            )
                        except BaseException as exc:
                            if not _is_timeout_like_error(exc):
                                raise
                            errors.append(
                                {
                                    "bucket": "training_errors",
                                    "task_key": base_key or ",".join(item_keys),
                                    "stage": "giotto_ttt_timeout_fallback",
                                    "error": str(exc),
                                    "traceback": traceback.format_exc(),
                                }
                            )
                            print(
                                f"[Giotto Rank {rank}] Task-local TTT timed out for {base_key}; "
                                "falling back to base-model inference.",
                                file=sys.stderr,
                                flush=True,
                            )
                            model_for_run = mc.model_path
                            _safe_gpu_clear()
                elif train_ds is not None and len(train_ds) > 0:
                    print(
                        f"[Giotto Rank {rank}] Skipping task-local TTT for {base_key}; "
                        f"budget reserved for inference ({task_budget_seconds:.0f}s total, "
                        f"{inference_reserve_seconds:.0f}s inference reserve).",
                        file=sys.stderr,
                        flush=True,
                    )
                task_stage = "inference"
                if not _giotto_has_runway(start_time, model_deadline=model_deadline, stage_deadline=task_deadline):
                    raise TimeoutError(f"[Giotto] Task budget exhausted before inference for {base_key}")
                inference_runtime_budget = _giotto_runtime_budget_seconds(
                    start_time,
                    model_deadline=model_deadline,
                    stage_deadline=task_deadline,
                )
                if inference_runtime_budget is None:
                    raise TimeoutError(f"[Giotto] Insufficient guarded runtime for inference on {base_key}")
                inf_payload: dict[str, Any] = {}
                for item_key in item_keys:
                    item_task = all_task_data.get(item_key)
                    if not isinstance(item_task, dict):
                        continue
                    inf_payload[item_key] = build_giotto_inference_payload(
                        item_task,
                        task_settings,
                        seed=_task_seed(item_key, run_num, extra=1_000_003),
                    )
                for payload_item in inf_payload.values():
                    if isinstance(payload_item, dict):
                        rank_stats["inference_items"] += len(payload_item.get("tasks", []))
                inference_overrides = _build_giotto_inference_overrides(task_settings)
                if run_id:
                    inference_overrides["giotto_run_id"] = run_id
                    if int(payload.get("self_ensemble_runs", 1) or 1) > 1:
                        diagnostics_dir = _build_giotto_diagnostics_dir(run_id, run_num)
                        if diagnostics_dir:
                            inference_overrides["giotto_diagnostics_dir"] = diagnostics_dir
                inference_overrides["giotto_log_prefix"] = f"[Giotto Rank {rank}][Infer] "
                raw_pred = _infer_for_payload(
                    model_for_run,
                    inf_payload,
                    mc,
                    settings_override=inference_overrides,
                    runtime_budget_seconds=inference_runtime_budget,
                )
            raw_predictions.update(raw_pred or {})
            completed_keys.extend(item_keys)
            active_unit = None
            _publish_rank_state()
        except BaseException as exc:
            bucket = "training_errors" if task_stage == "ttt" else "inference_errors"
            errors.append(
                {
                    "bucket": bucket,
                    "task_key": base_key or ",".join(item_keys),
                    "stage": f"giotto_{task_stage}",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "stop": bool(_should_stop_gracefully(exc)),
                }
            )
            print(
                f"[Giotto Rank {rank}] Task {base_key or item_keys} failed during {task_stage}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if _should_stop_gracefully(exc):
                stop_requested = True
            active_unit = None
            _publish_rank_state()
            if stop_requested:
                break
        finally:
            if _giotto_storage_cleanup_enabled():
                # The parent process owns submission persistence.  Publish the
                # deterministic candidate path here and let the parent remove
                # it only after its atomic snapshot succeeds.  This also
                # records a partially written TTT directory when training
                # raised before it returned a model path.
                artifact_task_key = base_key or (item_keys[0] if item_keys else "")
                artifact_model_path = model_for_run if model_for_run != mc.model_path else None
                expected_artifact_path = _build_giotto_reload_path(
                    artifact_task_key,
                    run_num,
                ) if artifact_task_key else ""
                prediction_keys = [key for key in item_keys if key in raw_predictions]
                if artifact_task_key and (
                    artifact_model_path is not None or os.path.exists(expected_artifact_path)
                ):
                    completed_artifacts.append(
                        {
                            "task_key": artifact_task_key,
                            "run_num": run_num,
                            "model_path": artifact_model_path,
                            "cleanup_allowed": bool(prediction_keys),
                            "prediction_keys": prediction_keys,
                        }
                    )
                _publish_rank_state()
            else:
                # Preserve the historical local behavior unless the copied
                # Kaggle runtime explicitly opts into the durable boundary.
                if model_for_run != mc.model_path and os.path.exists(model_for_run):
                    if not config.PRESERVE_FINETUNED_MODEL:
                        cleanup_directories([model_for_run])
                _publish_rank_state()
            _safe_gpu_clear()

    _publish_rank_state()


def _child_pids(parent_pid: int) -> list[int]:
    children: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.exists():
        return children
    for stat_path in proc_root.glob("[0-9]*/stat"):
        try:
            text = stat_path.read_text()
            rparen = text.rfind(")")
            fields = text[rparen + 2 :].split()
            ppid = int(fields[1])
            if ppid == parent_pid:
                children.append(int(stat_path.parent.name))
        except Exception:
            continue
    return children


def _descendant_pids(parent_pid: int) -> list[int]:
    descendants: list[int] = []
    stack = _child_pids(parent_pid)
    while stack:
        child = stack.pop()
        descendants.append(child)
        stack.extend(_child_pids(child))
    return descendants


def _signal_pids(pids: list[int], sig: int) -> None:
    for pid in pids:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, sig)


def _terminate_process_context(context: Any, *, grace_seconds: float = 10.0) -> None:
    processes = list(getattr(context, "processes", []) or [])
    descendant_pids: list[int] = []
    for proc in processes:
        with suppress(Exception):
            descendant_pids.extend(_descendant_pids(int(proc.pid)))
    if descendant_pids:
        _signal_pids(descendant_pids, signal.SIGTERM)
    for proc in processes:
        with suppress(Exception):
            if proc.is_alive():
                proc.terminate()
    deadline = time.time() + max(0.0, grace_seconds)
    for proc in processes:
        with suppress(Exception):
            remaining = max(0.0, deadline - time.time())
            proc.join(timeout=remaining)
    if descendant_pids:
        _signal_pids(descendant_pids, signal.SIGKILL)
    for proc in processes:
        with suppress(Exception):
            if proc.is_alive():
                proc.kill()
    for proc in processes:
        with suppress(Exception):
            proc.join(timeout=1.0)


@dataclass
class _GiottoProcessContext:
    processes: list[Any]


def _start_giotto_queue_worker(
    mp_module: Any,
    rank: int,
    payload: dict[str, Any],
    shared_dict: Any,
    work_queue: Any,
) -> Any:
    ctx = mp_module.get_context("spawn") if hasattr(mp_module, "get_context") else mp_module
    proc = ctx.Process(
        target=_giotto_task_wave_worker,
        args=(rank, payload, shared_dict, work_queue),
        daemon=False,
    )
    proc.start()
    return proc


def _start_giotto_queue_workers(
    mp_module: Any,
    payload: dict[str, Any],
    shared_dict: Any,
    work_queue: Any,
    *,
    nprocs: int,
) -> _GiottoProcessContext:
    processes: list[Any] = []
    for rank in range(nprocs):
        processes.append(_start_giotto_queue_worker(mp_module, rank, payload, shared_dict, work_queue))
    return _GiottoProcessContext(processes=processes)


def _run_giotto_mode_multiprocess(
    runtime,
    tasks,
    state,
    mc: ModelContext,
    *,
    model_idx: int,
    logged_model_idx: int,
    current_model_settings: dict[str, Any],
    active_task_keys: list[str],
    worker_count: int,
) -> list[str]:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    all_task_data = tasks.all_task_data
    all_task_keys_for_submission = tasks.submission_keys
    start_time = runtime.start_time
    model_deadline = getattr(runtime, "current_model_deadline", None)
    giotto_settings = GiottoSettings.from_model_settings(mc.settings)
    stop_after_run = False

    if torch is None:
        print("[Giotto] torch unavailable; falling back to single-process mode.", file=sys.stderr)
        return active_task_keys

    try:
        import torch.multiprocessing as mp  # type: ignore
    except Exception as exc:
        print(f"[Giotto] multiprocessing unavailable ({exc}); falling back to single-process mode.", file=sys.stderr)
        return active_task_keys

    print(
        f"[Giotto] Launching task-local multiprocess mode with {worker_count} GPU worker(s) "
        f"for {len(active_task_keys)} active test item(s).",
        flush=True,
    )

    model_payload = {
        "model_idx": mc.model_idx,
        "model_path": mc.model_path,
        "model_basename": mc.model_basename,
        "settings": mc.settings,
        "is_causal": mc.is_causal,
        "is_coda": mc.is_coda,
        "ttt_enabled": mc.ttt_enabled,
        "airv_enabled": mc.airv_enabled,
        "self_ensemble_runs": mc.self_ensemble_runs,
        "task_group_size": mc.task_group_size,
        "model_averaging": mc.model_averaging,
        "ensemble": mc.ensemble,
        "scaling_enabled_for_model": mc.scaling_enabled_for_model,
        "prompt_general_prefix": mc.prompt_general_prefix,
        "prompt_refine_prefix": mc.prompt_refine_prefix,
        "prompt_format": mc.prompt_format,
        "power_sampling_cfg": mc.power_sampling_cfg,
    }

    for run_num in range(mc.self_ensemble_runs):
        if not _giotto_has_runway(start_time, model_deadline=model_deadline):
            _persist_submission_snapshot(
                state,
                all_task_keys_for_submission,
                reason=f"before Giotto x4 run {run_num + 1} stop",
                verify_durable=True,
            )
            print(
                f"Giotto deadline guard reached before x4 run {run_num + 1}. Stopping. "
                f"(remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s, "
                f"guard={_giotto_deadline_guard_seconds():.0f}s)",
                file=sys.stderr,
            )
            break

        state.per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
        run_start = time.time()
        run_stats = {
            "start_time": run_start,
            "ttt_items": 0,
            "inference_items": 0,
            "active_tasks_before": len(active_task_keys),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
        }

        work_units_for_run = _build_giotto_work_units(
            list(active_task_keys),
            group_all_tasks=bool(giotto_settings.group_all_tasks),
            task_group_size=mc.task_group_size,
            group_itemized_test_items=bool(mc.group_itemized_test_items),
        )
        print(
            f"[Giotto] Grouped {len(active_task_keys)} active test item(s) into "
            f"{len(work_units_for_run)} "
            f"{'whole-set' if giotto_settings.group_all_tasks else 'challenge-level'} TTT unit(s).",
            flush=True,
        )
        if not work_units_for_run:
            stop_after_run = True
        else:
            nprocs = min(worker_count, len(work_units_for_run))
            all_queue_keys = [
                str(task_key)
                for unit in work_units_for_run
                for task_key in (unit.get("task_keys") or [])
            ]
            payload = {
                "model_context": model_payload,
                "all_task_data": {key: all_task_data[key] for key in all_queue_keys if key in all_task_data},
                "run_num": run_num,
                "run_id": getattr(run_logger, "run_id", None),
                "start_time": start_time,
                "model_deadline": model_deadline,
                "active_task_count": len(work_units_for_run),
                "worker_count": worker_count,
            }
            processed_prediction_keys: set[str] = set()
            seen_artifact_keys: dict[tuple[str, int], bool] = {}
            eligible_artifact_keys: set[str] = set()
            seen_error_keys: set[tuple[int, str, str, str]] = set()
            last_stats_by_rank: dict[int, dict[str, int]] = {}
            handled_worker_exits: set[tuple[int, int]] = set()
            worker_restart_counts: dict[int, int] = {rank: 0 for rank in range(nprocs)}
            unit_requeue_counts: dict[tuple[str, ...], int] = {}
            max_worker_restarts = max(0, int(_env_float_value("GIOTTO_QUEUE_MAX_WORKER_RESTARTS", 1.0)))
            max_unit_requeues = max(0, int(_env_float_value("GIOTTO_QUEUE_MAX_UNIT_REQUEUES", 1.0)))

            def _queue_unit_key(unit: dict[str, Any]) -> tuple[str, ...]:
                keys = tuple(str(key) for key in (unit.get("task_keys") or []) if str(key))
                if keys:
                    return keys
                base_key = str(unit.get("base_key") or "")
                return (base_key,) if base_key else ()

            def _process_identity(rank: int, proc: Any) -> tuple[int, int]:
                pid = getattr(proc, "pid", None)
                return rank, int(pid) if pid is not None else id(proc)

            def _collect_queue_outputs(reason: str) -> None:
                merged_raw_pred: dict[str, Any] = {}
                completed_now: list[str] = []
                artifacts_now: list[dict[str, Any]] = []
                for rank in range(nprocs):
                    out = shared_dict.get(rank)
                    if not isinstance(out, dict):
                        continue

                    stats = out.get("stats") if isinstance(out.get("stats"), dict) else {}
                    previous_stats = last_stats_by_rank.setdefault(rank, {})
                    for key in ("ttt_items", "inference_items"):
                        cur = int(stats.get(key, 0) or 0)
                        prev = int(previous_stats.get(key, 0) or 0)
                        if cur > prev:
                            run_stats[key] += cur - prev
                        previous_stats[key] = max(prev, cur)

                    for err in out.get("errors") or []:
                        if not isinstance(err, dict):
                            continue
                        err_key = (
                            rank,
                            str(err.get("task_key") or ""),
                            str(err.get("stage") or "giotto_queue_worker"),
                            str(err.get("error") or "Giotto worker error"),
                        )
                        if err_key in seen_error_keys:
                            continue
                        seen_error_keys.add(err_key)
                        exc = RuntimeError(err_key[3])
                        _record_runtime_error(
                            state,
                            bucket=str(err.get("bucket") or "inference_errors"),
                            model_name=mc.model_basename,
                            run_num=run_num,
                            task_key=err_key[1],
                            stage=err_key[2],
                            exc=exc,
                        )
                        tb = err.get("traceback")
                        if tb:
                            print(tb, file=sys.stderr)

                    raw_pred = out.get("raw_predictions")
                    if isinstance(raw_pred, dict):
                        for task_key, predictions in raw_pred.items():
                            task_key = str(task_key)
                            if task_key in processed_prediction_keys:
                                continue
                            processed_prediction_keys.add(task_key)
                            merged_raw_pred[task_key] = predictions
                            completed_now.append(task_key)

                    for artifact in out.get("completed_artifacts") or []:
                        if not isinstance(artifact, dict):
                            continue
                        task_key = str(artifact.get("task_key") or "")
                        if not task_key:
                            continue
                        try:
                            artifact_run_num = int(artifact.get("run_num", run_num))
                        except (TypeError, ValueError):
                            artifact_run_num = run_num
                        if artifact_run_num != run_num:
                            continue
                        artifact_key = (task_key, artifact_run_num)
                        cleanup_allowed = bool(artifact.get("cleanup_allowed", False))
                        prior_cleanup_allowed = seen_artifact_keys.get(artifact_key)
                        if prior_cleanup_allowed is True or (
                            prior_cleanup_allowed is False and not cleanup_allowed
                        ):
                            continue
                        seen_artifact_keys[artifact_key] = cleanup_allowed
                        # Publication occurs only after this task's child
                        # training process has stopped, including failures.
                        eligible_artifact_keys.add(task_key)
                        artifacts_now.append(
                            {
                                "task_key": task_key,
                                "run_num": artifact_run_num,
                                "model_path": artifact.get("model_path"),
                                "cleanup_allowed": cleanup_allowed,
                                "prediction_keys": [
                                    str(key)
                                    for key in (artifact.get("prediction_keys") or [])
                                    if str(key)
                                ],
                            }
                        )

                if not merged_raw_pred and not artifacts_now:
                    return
                if merged_raw_pred:
                    _accumulate_ttrl_candidates_for_raw_pred(state, model_path=mc.model_path, raw_pred=merged_raw_pred)
                    delta = _postprocess_and_aggregate(merged_raw_pred, mc, state, model_idx, run_num)
                    for key in ("raw_outputs", "parsed_outputs", "valid_outputs"):
                        run_stats[key] += int(delta.get(key, 0))
                suffix_parts: list[str] = []
                if completed_now:
                    suffix_parts.append(f"{len(completed_now)} task(s): {', '.join(completed_now)}")
                if artifacts_now:
                    suffix_parts.append(f"{len(artifacts_now)} artifact(s) ready for cleanup")
                suffix = f" ({'; '.join(suffix_parts)})" if suffix_parts else ""
                snapshot_persisted = _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"{reason}{suffix}",
                    verify_durable=True,
                )
                for artifact in artifacts_now:
                    _cleanup_giotto_storage_after_persist(
                        str(artifact["task_key"]),
                        int(artifact["run_num"]),
                        predictions_persisted=bool(snapshot_persisted),
                        cleanup_allowed=bool(artifact.get("cleanup_allowed", False)),
                        # The worker has completed this task and the durable
                        # snapshot above is the handoff boundary.  Once the
                        # distributed executor has joined its child writers,
                        # failed TTT artifacts are disposable too; retaining
                        # them until the run-wide sweep can exhaust Kaggle's
                        # disk when many tasks fail.
                        terminal_stage=True,
                        model_path=artifact.get("model_path"),
                        reason=f"{reason} durable snapshot",
                    )

            def _handle_failed_queue_workers(context: _GiottoProcessContext, shared_dict: Any, work_queue: Any) -> None:
                for rank, proc in enumerate(list(context.processes)):
                    with suppress(Exception):
                        if proc.is_alive():
                            continue
                    exitcode = getattr(proc, "exitcode", None)
                    if exitcode in (0, None):
                        continue
                    proc_id = _process_identity(rank, proc)
                    if proc_id in handled_worker_exits:
                        continue
                    handled_worker_exits.add(proc_id)
                    _record_runtime_error(
                        state,
                        bucket="inference_errors",
                        model_name=mc.model_basename,
                        run_num=run_num,
                        task_key=f"rank_{rank}",
                        stage="giotto_queue_worker_exit",
                        exc=RuntimeError(f"Giotto worker rank {rank} exited with code {exitcode}"),
                    )

                    out = shared_dict.get(rank)
                    active_unit = out.get("active_unit") if isinstance(out, dict) else None
                    if isinstance(active_unit, dict):
                        unit_key = _queue_unit_key(active_unit)
                        has_unprocessed_output = bool(unit_key) and any(
                            task_key not in processed_prediction_keys for task_key in unit_key
                        )
                        attempts = unit_requeue_counts.get(unit_key, 0)
                        if (
                            has_unprocessed_output
                            and attempts < max_unit_requeues
                            and _giotto_has_runway(start_time, model_deadline=model_deadline)
                        ):
                            work_queue.put(dict(active_unit))
                            unit_requeue_counts[unit_key] = attempts + 1
                            print(
                                f"[Giotto] Requeued active unit from failed rank {rank}: "
                                f"{', '.join(unit_key)} (attempt {attempts + 1}/{max_unit_requeues})",
                                file=sys.stderr,
                                flush=True,
                            )
                        elif has_unprocessed_output:
                            print(
                                f"[Giotto] Failed rank {rank} had active unit {', '.join(unit_key)}; "
                                "not requeued because retry budget or runtime guard was exhausted.",
                                file=sys.stderr,
                                flush=True,
                            )

                    restart_count = worker_restart_counts.get(rank, 0)
                    if restart_count >= max_worker_restarts:
                        continue
                    if not _giotto_has_runway(start_time, model_deadline=model_deadline):
                        continue
                    worker_restart_counts[rank] = restart_count + 1
                    context.processes[rank] = _start_giotto_queue_worker(
                        mp,
                        rank,
                        payload,
                        shared_dict,
                        work_queue,
                    )
                    print(
                        f"[Giotto] Restarted queue worker rank {rank} "
                        f"({restart_count + 1}/{max_worker_restarts}).",
                        file=sys.stderr,
                        flush=True,
                    )

            with mp.Manager() as manager:
                shared_dict = manager.dict()
                work_queue = manager.Queue()
                for unit in work_units_for_run:
                    work_queue.put(unit)
                context = _start_giotto_queue_workers(
                    mp,
                    payload,
                    shared_dict,
                    work_queue,
                    nprocs=nprocs,
                )
                poll_seconds = max(1.0, _env_float_value("GIOTTO_QUEUE_POLL_SECONDS", 10.0))
                print(
                    f"[Giotto] Queue scheduler launched {nprocs} worker(s) for "
                    f"{len(work_units_for_run)} unit(s).",
                    flush=True,
                )
                try:
                    while True:
                        _collect_queue_outputs("Giotto queue progress")
                        _handle_failed_queue_workers(context, shared_dict, work_queue)
                        alive = [proc for proc in context.processes if proc.is_alive()]
                        if not alive:
                            break
                        if not _giotto_has_runway(start_time, model_deadline=model_deadline):
                            _persist_submission_snapshot(
                                state,
                                all_task_keys_for_submission,
                                reason="before Giotto queue global deadline stop",
                                verify_durable=True,
                            )
                            print(
                                "Giotto queue deadline guard reached. "
                                f"remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s "
                                f"guard={_giotto_deadline_guard_seconds():.0f}s",
                                file=sys.stderr,
                                flush=True,
                            )
                            stop_after_run = True
                            _terminate_process_context(context)
                            break
                        time.sleep(poll_seconds)
                finally:
                    for proc in context.processes:
                        with suppress(Exception):
                            proc.join(timeout=1.0)
                    workers_still_alive = False
                    for proc in context.processes:
                        with suppress(Exception):
                            if proc.is_alive():
                                workers_still_alive = True
                                break
                    if workers_still_alive:
                        # A deadline/exception can leave a worker in its
                        # training subprocess after the short join above.
                        # Finish the process boundary before any final
                        # filesystem sweep touches its checkpoint or spill
                        # directory.
                        _terminate_process_context(context)
                    _collect_queue_outputs("Giotto queue final collect")

                for rank, proc in enumerate(context.processes):
                    exitcode = getattr(proc, "exitcode", None)
                    if exitcode not in (0, None):
                        if _process_identity(rank, proc) in handled_worker_exits:
                            continue
                        _record_runtime_error(
                            state,
                            bucket="inference_errors",
                            model_name=mc.model_basename,
                            run_num=run_num,
                            task_key=f"rank_{rank}",
                            stage="giotto_queue_worker_exit",
                            exc=RuntimeError(f"Giotto worker rank {rank} exited with code {exitcode}"),
                        )

        snapshot_persisted = _persist_submission_snapshot(
            state,
            all_task_keys_for_submission,
            reason=f"Giotto run {run_num + 1} complete",
            verify_durable=True,
        )
        _cleanup_giotto_run_storage_after_persist(
            work_units_for_run,
            run_num,
            predictions_persisted=bool(snapshot_persisted),
            eligible_task_keys=eligible_artifact_keys,
            # A dead worker can leave an unreported training child alive.
            # Sweep only tasks whose completion was actually published.
            terminal_stage=False,
            reason=f"Giotto run {run_num + 1} final sweep",
        )
        _score_and_log(
            runtime,
            mc,
            tasks,
            state,
            run_logger,
            run_num,
            run_stats,
            skip_visuals=False,
        )
        if active_task_keys:
            active_task_keys, filt = _filter_active_tasks(state, active_task_keys, current_model_settings)
            if filt:
                state.global_filter_stats["total_filtering_calls"] += 1
                state.global_filter_stats["total_tasks_filtered"] = filt.get("filtered_total", 0)
                state.global_filter_stats["total_correct_filtered"] = filt.get("filtered_correct", 0)
                state.global_filter_stats["total_remaining_tasks"] = filt.get("remaining_total", 0)
                state.global_filter_stats["total_correct_remaining"] = filt.get("remaining_correct", 0)
                state.global_filter_stats["filtering_history"].append(
                    {
                        "model": mc.model_basename,
                        "run": run_num + 1,
                        "stage": "giotto_post_scoring",
                        "filtered_correct": filt.get("filtered_correct", 0),
                        "filtered_total": filt.get("filtered_total", 0),
                        "remaining_correct": filt.get("remaining_correct", 0),
                        "remaining_total": filt.get("remaining_total", 0),
                        "current_threshold": filt.get("current_threshold"),
                        "optimal_threshold": filt.get("optimal_threshold"),
                    }
                )
        run_dur = time.time() - run_start
        run_stats["duration"] = run_dur
        run_stats["active_tasks_after"] = len(active_task_keys)
        run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
        session_logger.log_run_completion(
            run_stats.get("score", 0),
            {
                "model": mc.model_basename,
                "run_number": run_num + 1,
                "duration": run_dur,
                "solved_tasks": run_stats.get("solved_tasks", 0),
                "total_tasks": run_stats.get("total_tasks", 0),
                "active_tasks_remaining": len(active_task_keys),
            },
        )
        print(
            f"Run {run_num + 1} complete in {run_dur:.1f}s | "
            f"elapsed {time.time() - start_time:.1f}s | active remaining {len(active_task_keys)}"
        )
        if stop_after_run:
            break

    run_logger.log_model_end(logged_model_idx)
    return active_task_keys


def _run_giotto_mode(
    runtime,
    tasks,
    state,
    mc: ModelContext,
    *,
    model_idx: int,
    logged_model_idx: int,
    current_model_settings: dict[str, Any],
    active_task_keys: list[str],
) -> list[str]:
    giotto_settings = GiottoSettings.from_model_settings(mc.settings)
    print(
        f"\n🎯 Giotto Mode: {len(active_task_keys)} task(s), "
        f"{giotto_settings.generation_num_views} augmented views, "
        f"beam={giotto_settings.generation_beam_size}"
    )
    giotto_group_count = len(
        _build_giotto_work_units(
            list(active_task_keys),
            group_all_tasks=bool(giotto_settings.group_all_tasks),
            task_group_size=mc.task_group_size,
            group_itemized_test_items=bool(mc.group_itemized_test_items),
        )
    )
    worker_count = _resolve_giotto_worker_processes(giotto_settings, giotto_group_count)
    if worker_count > 1:
        return _run_giotto_mode_multiprocess(
            runtime,
            tasks,
            state,
            mc,
            model_idx=model_idx,
            logged_model_idx=logged_model_idx,
            current_model_settings=current_model_settings,
            active_task_keys=active_task_keys,
            worker_count=worker_count,
        )
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    all_task_data = tasks.all_task_data
    all_task_keys_for_submission = tasks.submission_keys
    start_time = runtime.start_time
    model_deadline = getattr(runtime, "current_model_deadline", None)
    gpu_memory_gb = _detect_total_gpu_memory_gb()
    last_budget_signature: tuple[str, int, int, tuple[str, ...], tuple[str, ...]] | None = None
    dynamic_token_budget_override: int | None = None
    dynamic_max_batch_override: int | None = None
    stop_after_run = False

    for run_num in range(mc.self_ensemble_runs):
        if not _giotto_has_runway(start_time, model_deadline=model_deadline):
            _persist_submission_snapshot(
                state,
                all_task_keys_for_submission,
                reason=f"before Giotto run {run_num + 1} stop",
                verify_durable=True,
            )
            print(
                f"Giotto deadline guard reached before run {run_num + 1}. Stopping. "
                f"(remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s, "
                f"guard={_giotto_deadline_guard_seconds():.0f}s)",
                file=sys.stderr,
            )
            break

        state.per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
        run_start = time.time()
        run_stats = {
            "start_time": run_start,
            "ttt_items": 0,
            "inference_items": 0,
            "active_tasks_before": len(active_task_keys),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
        }

        work_units_for_run = _build_giotto_work_units(
            list(active_task_keys),
            group_all_tasks=bool(giotto_settings.group_all_tasks),
            task_group_size=mc.task_group_size,
            group_itemized_test_items=bool(mc.group_itemized_test_items),
        )
        print(
            f"[Giotto] Grouped {len(active_task_keys)} active test item(s) into "
            f"{len(work_units_for_run)} "
            f"{'whole-set' if giotto_settings.group_all_tasks else 'challenge-level'} TTT unit(s).",
            flush=True,
        )
        eligible_task_keys: set[str] = set()
        for task_pos, unit in enumerate(work_units_for_run, start=1):
            base_key = str(unit.get("base_key") or "")
            item_keys = [str(key) for key in (unit.get("task_keys") or []) if str(key)]
            if not item_keys:
                continue
            if not _giotto_has_runway(start_time, model_deadline=model_deadline):
                _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"before Giotto task {base_key or ','.join(item_keys)} stop",
                    verify_durable=True,
                )
                print(
                    f"Giotto deadline guard reached before task {base_key or item_keys}. Stopping. "
                    f"(remaining={_giotto_remaining_runtime_seconds(start_time, model_deadline=model_deadline):.0f}s, "
                    f"guard={_giotto_deadline_guard_seconds():.0f}s)",
                    file=sys.stderr,
                )
                stop_after_run = True
                break
            unit_training_tasks = _build_giotto_unit_training_tasks(
                all_task_data,
                item_keys,
                group_all_tasks=bool(unit.get("group_all_tasks")),
            )
            if not unit_training_tasks:
                continue
            remaining_time_seconds = _remaining_runtime_seconds(start_time, model_deadline=model_deadline)
            tasks_remaining = max(1, len(work_units_for_run) - task_pos + 1)
            task_settings, budget_info = _resolve_giotto_runtime_settings(
                giotto_settings,
                model_settings=mc.settings,
                total_time_seconds=float(config.TOTAL_TIME),
                remaining_time_seconds=remaining_time_seconds,
                active_task_count=len(work_units_for_run),
                tasks_remaining=tasks_remaining,
                gpu_memory_gb=gpu_memory_gb,
            )
            if task_settings.use_dynamic_batching:
                adjusted_tokens = task_settings.max_tokens_per_batch
                adjusted_max_batch = task_settings.dynamic_max_batch_size
                if dynamic_token_budget_override is not None and dynamic_token_budget_override > 0:
                    adjusted_tokens = (
                        min(adjusted_tokens, dynamic_token_budget_override)
                        if adjusted_tokens > 0
                        else dynamic_token_budget_override
                    )
                if dynamic_max_batch_override is not None and dynamic_max_batch_override > 0:
                    adjusted_max_batch = (
                        min(adjusted_max_batch, dynamic_max_batch_override)
                        if adjusted_max_batch > 0
                        else dynamic_max_batch_override
                    )
                if (
                    adjusted_tokens != task_settings.max_tokens_per_batch
                    or adjusted_max_batch != task_settings.dynamic_max_batch_size
                ):
                    task_settings = replace(
                        task_settings,
                        max_tokens_per_batch=adjusted_tokens,
                        dynamic_max_batch_size=adjusted_max_batch,
                    )
            budget_signature = (
                str(budget_info.get("profile", "base")),
                int(task_settings.ttt_train_epochs),
                int(task_settings.generation_num_views),
                int(task_settings.generation_beam_size),
                int(task_settings.max_tokens_per_batch),
                int(task_settings.dynamic_max_batch_size),
                int(task_settings.ttt_max_items),
                bool(task_settings.ttt_match_generation_views),
                int(task_settings.ttt_views_per_support),
                int(task_settings.scoring_candidate_limit),
                bool(task_settings.scoring_use_d4),
                bool(task_settings.ttt_use_all_d4),
                bool(task_settings.skip_task_ttt),
                tuple(task_settings.scoring_traversals),
                tuple(task_settings.ttt_traversals),
            )
            if budget_signature != last_budget_signature:
                last_budget_signature = budget_signature
                remaining_h = float(budget_info.get("remaining_time_seconds", 0.0) or 0.0) / 3600.0
                sec_per_task = float(budget_info.get("seconds_per_task", 0.0) or 0.0)
                print(
                    f"[Giotto] Runtime profile={budget_info.get('profile', 'base')} | "
                    f"remaining={remaining_h:.2f}h | sec/task={sec_per_task:.0f} | "
                    f"ttt epochs={task_settings.ttt_train_epochs} d4={task_settings.ttt_use_all_d4} "
                    f"colors={task_settings.ttt_color_permutations} reorders={task_settings.ttt_demo_reorders} "
                    f"max_items={task_settings.ttt_max_items or 'all'} "
                    f"match_views={task_settings.ttt_match_generation_views} "
                    f"views_per_support={task_settings.ttt_views_per_support or task_settings.generation_num_views} "
                    f"skip_ttt={task_settings.skip_task_ttt} | "
                    f"views={task_settings.generation_num_views} | beam={task_settings.generation_beam_size} | "
                    f"dynamic_batching={task_settings.use_dynamic_batching} "
                    f"tokens={task_settings.max_tokens_per_batch or 'off'} "
                    f"max_batch={task_settings.dynamic_max_batch_size or 'off'} | "
                    f"score d4={task_settings.scoring_use_d4} limit={task_settings.scoring_candidate_limit or 'all'} "
                    f"traversals={','.join(task_settings.scoring_traversals)}"
                )
            print(
                f"[Giotto] Task {task_pos}/{len(work_units_for_run)}: {base_key} "
                f"({len(item_keys)} test item(s): {', '.join(item_keys)})"
            )
            task_seed = _task_seed(base_key or item_keys[0], run_num)
            task_budget_seconds = max(
                5.0,
                min(
                    remaining_time_seconds,
                    float(budget_info.get("seconds_per_task", remaining_time_seconds) or remaining_time_seconds),
                ),
            )
            task_deadline = time.time() + task_budget_seconds
            inference_reserve_seconds = _estimate_giotto_inference_reserve_seconds(
                task_settings,
                task_budget_seconds=task_budget_seconds,
            )
            ttt_budget_seconds = max(0.0, task_budget_seconds - inference_reserve_seconds)
            task_stage = "ttt"
            model_for_run = mc.model_path
            snapshot_persisted = False
            task_predictions_persisted = False
            try:
                ttt_items: list[dict[str, Any]] = []
                train_ds = None
                if task_settings.skip_task_ttt:
                    print(
                        f"[Giotto] Decode-only mode for {base_key}; "
                        f"skipping task-local TTT and using {mc.model_path}"
                    )
                else:
                    for train_task_key, train_task in unit_training_tasks:
                        ttt_items.extend(
                            build_giotto_ttt_items(
                                train_task,
                                task_settings,
                                task_key=train_task_key,
                                seed=_task_seed(train_task_key, run_num),
                            )
                        )
                    limited_ttt_items = _limit_giotto_ttt_items(
                        ttt_items,
                        max_items=int(task_settings.ttt_max_items),
                        seed=task_seed + 7919,
                    )
                    if len(limited_ttt_items) != len(ttt_items):
                        print(
                            f"[Giotto] Capped TTT items for {base_key}: {len(ttt_items)} -> {len(limited_ttt_items)}",
                            file=sys.stderr,
                        )
                    ttt_items = limited_ttt_items
                    print(
                        f"[Giotto] Built {len(ttt_items)} TTT examples for {base_key}; "
                        f"training_tasks={len(unit_training_tasks)} "
                        f"epochs={int(max(1, task_settings.ttt_train_epochs))} "
                        f"estimated_optimizer_steps~{_estimate_giotto_optimizer_steps(len(ttt_items), int(max(1, task_settings.ttt_train_epochs)), mc)}"
                    )
                    run_stats["ttt_items"] += len(ttt_items)
                    train_ds = _prep_ttt_dataset(
                        ttt_items,
                        include_grid_features=_grid_feature_targets_enabled(mc),
                    )
                if mc.model_basename.startswith("local-dummy"):
                    raw_pred = {
                        item_key: [
                            {
                                "texts": ["5 2 2 01 01 10", "5 2 2 01 10 01"],
                                "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}},
                            }
                        ]
                        for item_key in item_keys
                    }
                else:
                    if train_ds is not None and len(train_ds) > 0 and ttt_budget_seconds >= 10.0:
                        ttt_deadline = time.time() + ttt_budget_seconds
                        ttt_runtime_budget = _giotto_runtime_budget_seconds(
                            start_time,
                            model_deadline=model_deadline,
                            stage_deadline=ttt_deadline,
                        )
                        if ttt_runtime_budget is None:
                            print(
                                f"[Giotto] Skipping task-local TTT for {base_key}; "
                                "not enough guarded runtime remains.",
                                file=sys.stderr,
                            )
                            model_for_run = mc.model_path
                        else:
                            try:
                                model_for_run, _task_metrics = _run_giotto_task_ttt(
                                    mc,
                                    task_settings,
                                    base_key or item_keys[0],
                                    run_num,
                                    train_ds,
                                    runtime_budget_seconds=ttt_runtime_budget,
                                )
                            except BaseException as exc:
                                if not _is_timeout_like_error(exc):
                                    raise
                                _record_runtime_error(
                                    state,
                                    bucket="training_errors",
                                    model_name=mc.model_basename,
                                    run_num=run_num,
                                    task_key=base_key or ",".join(item_keys),
                                    stage="giotto_ttt_timeout_fallback",
                                    exc=exc,
                                )
                                print(
                                    f"[Giotto] Task-local TTT timed out for {base_key}; "
                                    "falling back to base-model inference.",
                                    file=sys.stderr,
                                )
                                model_for_run = mc.model_path
                                _safe_gpu_clear()
                    elif train_ds is not None and len(train_ds) > 0:
                        print(
                            f"[Giotto] Skipping task-local TTT for {base_key}; "
                            f"budget reserved for inference ({task_budget_seconds:.0f}s total, "
                            f"{inference_reserve_seconds:.0f}s inference reserve).",
                            file=sys.stderr,
                        )
                    task_stage = "inference"
                    if not _giotto_has_runway(start_time, model_deadline=model_deadline, stage_deadline=task_deadline):
                        raise TimeoutError(f"[Giotto] Task budget exhausted before inference for {base_key}")
                    inference_runtime_budget = _giotto_runtime_budget_seconds(
                        start_time,
                        model_deadline=model_deadline,
                        stage_deadline=task_deadline,
                    )
                    if inference_runtime_budget is None:
                        raise TimeoutError(f"[Giotto] Insufficient guarded runtime for inference on {base_key}")
                    inf_payload = {}
                    for item_key in item_keys:
                        item_task = all_task_data.get(item_key)
                        if not isinstance(item_task, dict):
                            continue
                        inf_payload[item_key] = build_giotto_inference_payload(
                            item_task,
                            task_settings,
                            seed=_task_seed(item_key, run_num, extra=1_000_003),
                        )
                    run_stats["inference_items"] += sum(
                        len(payload_item.get("tasks", []))
                        for payload_item in inf_payload.values()
                        if isinstance(payload_item, dict)
                    )
                    inference_overrides = _build_giotto_inference_overrides(task_settings)
                    if hasattr(run_logger, "run_id"):
                        inference_overrides["giotto_run_id"] = run_logger.run_id
                        if mc.self_ensemble_runs > 1:
                            diagnostics_dir = _build_giotto_diagnostics_dir(run_logger.run_id, run_num)
                            if diagnostics_dir:
                                inference_overrides["giotto_diagnostics_dir"] = diagnostics_dir
                    raw_pred = _infer_for_payload(
                        model_for_run,
                        inf_payload,
                        mc,
                        settings_override=inference_overrides,
                        runtime_budget_seconds=inference_runtime_budget,
                    )
                    dynamic_adjustment = _extract_giotto_dynamic_batching_adjustment(raw_pred)
                    if (
                        task_settings.use_dynamic_batching
                        and dynamic_adjustment
                        and int(dynamic_adjustment.get("oom_count", 0) or 0) > 0
                    ):
                        adjusted = False
                        new_token_budget = dynamic_adjustment.get("max_tokens_per_batch")
                        if new_token_budget and (
                            dynamic_token_budget_override is None or new_token_budget < dynamic_token_budget_override
                        ):
                            dynamic_token_budget_override = int(new_token_budget)
                            adjusted = True
                        new_max_batch = dynamic_adjustment.get("max_batch_size")
                        if new_max_batch and (
                            dynamic_max_batch_override is None or new_max_batch < dynamic_max_batch_override
                        ):
                            dynamic_max_batch_override = int(new_max_batch)
                            adjusted = True
                        if adjusted:
                            print(
                                "[Giotto] Dynamic batching carry-forward after OOM: "
                                f"max_tokens_per_batch={dynamic_token_budget_override or 'unset'}, "
                                f"max_batch_size={dynamic_max_batch_override or 'unset'}",
                                flush=True,
                            )
                _accumulate_ttrl_candidates_for_raw_pred(state, model_path=mc.model_path, raw_pred=raw_pred)
                delta = _postprocess_and_aggregate(raw_pred, mc, state, model_idx, run_num)
                for key in ("raw_outputs", "parsed_outputs", "valid_outputs"):
                    run_stats[key] += int(delta.get(key, 0))
                task_predictions_persisted = bool(raw_pred)
                snapshot_persisted = _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"Giotto task {base_key} complete",
                    verify_durable=True,
                )
            except BaseException as exc:
                bucket = "training_errors" if task_stage == "ttt" else "inference_errors"
                _record_runtime_error(
                    state,
                    bucket=bucket,
                    model_name=mc.model_basename,
                    run_num=run_num,
                    task_key=base_key or ",".join(item_keys),
                    stage=f"giotto_{task_stage}",
                    exc=exc,
                )
                snapshot_persisted = _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"Giotto task {base_key} {task_stage} error",
                    verify_durable=True,
                )
                if task_stage == "ttt" and _is_timeout_like_error(exc):
                    print(
                        f"[Giotto] TTT budget exhausted for {base_key}; keeping current answers and continuing.",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
                    continue
                if _should_stop_gracefully(exc):
                    print(
                        f"[Giotto] Graceful stop during {task_stage} for {base_key or item_keys}: {exc}",
                        file=sys.stderr,
                    )
                    stop_after_run = True
                    break
                print(
                    f"[Giotto] Task {base_key or item_keys} failed during {task_stage}: {exc}. "
                    "Keeping current answers and continuing.",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
            finally:
                eligible_task_keys.add(base_key or item_keys[0])
                if _giotto_storage_cleanup_enabled():
                    _cleanup_giotto_storage_after_persist(
                        base_key or item_keys[0],
                        run_num,
                        predictions_persisted=snapshot_persisted,
                        cleanup_allowed=task_predictions_persisted,
                        # This task's training/inference call has returned or
                        # raised, so its child writers are gone.  Clean the
                        # task-local failed artifact immediately after the
                        # verified per-task snapshot.
                        terminal_stage=True,
                        model_path=model_for_run,
                        reason=f"Giotto task {base_key or item_keys[0]} snapshot",
                    )
                elif model_for_run != mc.model_path and os.path.exists(model_for_run):
                    # Preserve historical local behavior unless the copied
                    # Kaggle runtime opts into the durable cleanup boundary.
                    if not config.PRESERVE_FINETUNED_MODEL:
                        cleanup_directories([model_for_run])
                _safe_gpu_clear()

        final_snapshot_persisted = _persist_submission_snapshot(
            state,
            all_task_keys_for_submission,
            reason=f"Giotto run {run_num + 1} complete",
            verify_durable=True,
        )
        _cleanup_giotto_run_storage_after_persist(
            work_units_for_run,
            run_num,
            predictions_persisted=bool(final_snapshot_persisted),
            eligible_task_keys=eligible_task_keys,
            terminal_stage=False,
            reason=f"Giotto run {run_num + 1} final sweep",
        )
        _score_and_log(
            runtime,
            mc,
            tasks,
            state,
            run_logger,
            run_num,
            run_stats,
            skip_visuals=False,
        )
        if active_task_keys:
            active_task_keys, filt = _filter_active_tasks(state, active_task_keys, current_model_settings)
            if filt:
                state.global_filter_stats["total_filtering_calls"] += 1
                state.global_filter_stats["total_tasks_filtered"] = filt.get("filtered_total", 0)
                state.global_filter_stats["total_correct_filtered"] = filt.get("filtered_correct", 0)
                state.global_filter_stats["total_remaining_tasks"] = filt.get("remaining_total", 0)
                state.global_filter_stats["total_correct_remaining"] = filt.get("remaining_correct", 0)
                state.global_filter_stats["filtering_history"].append(
                    {
                        "model": mc.model_basename,
                        "run": run_num + 1,
                        "stage": "giotto_post_scoring",
                        "filtered_correct": filt.get("filtered_correct", 0),
                        "filtered_total": filt.get("filtered_total", 0),
                        "remaining_correct": filt.get("remaining_correct", 0),
                        "remaining_total": filt.get("remaining_total", 0),
                        "current_threshold": filt.get("current_threshold"),
                        "optimal_threshold": filt.get("optimal_threshold"),
                    }
                )
        run_dur = time.time() - run_start
        run_stats["duration"] = run_dur
        run_stats["active_tasks_after"] = len(active_task_keys)
        run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
        session_logger.log_run_completion(
            run_stats.get("score", 0),
            {
                "model": mc.model_basename,
                "run_number": run_num + 1,
                "duration": run_dur,
                "solved_tasks": run_stats.get("solved_tasks", 0),
                "total_tasks": run_stats.get("total_tasks", 0),
                "active_tasks_remaining": len(active_task_keys),
            },
        )
        print(
            f"Run {run_num + 1} complete in {run_dur:.1f}s | "
            f"elapsed {time.time() - start_time:.1f}s | active remaining {len(active_task_keys)}"
        )
        if stop_after_run:
            break

    run_logger.log_model_end(logged_model_idx)
    return active_task_keys


def _resolve_mini_lr_grid_config(mc: ModelContext) -> dict[str, Any] | None:
    training_cfg = mc.settings.get("training") if isinstance(mc.settings, dict) else {}
    if not isinstance(training_cfg, dict):
        return None
    raw_cfg = training_cfg.get("mini_lr_grid")
    if raw_cfg is None:
        return None
    if isinstance(raw_cfg, dict):
        cfg = dict(raw_cfg)
        enabled = cfg.pop("enabled", True)
        if not _truthy(enabled):
            return None
        cfg["enabled"] = True
        test_override = None
        for key in ("max_steps_test_mode", "test_mode_max_steps", "max_steps_when_test_mode"):
            if key in cfg and cfg[key] is not None:
                test_override = cfg[key]
                break
        if config.TEST_MODE and test_override is not None:
            override_val = _coerce_int_value(test_override)
            if override_val is not None:
                cfg["max_steps"] = override_val
        return cfg
    if isinstance(raw_cfg, (list, tuple)):
        values = [val for val in raw_cfg if val is not None]
        if not values:
            return None
        return {"enabled": True, "values": list(values)}
    if _truthy(raw_cfg):
        return {"enabled": True}
    return None


def _coerce_float_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        if text in {"none", "nan", "null"}:
            return None
        if text in {"inf", "infinity"}:
            return float("inf")
        try:
            return float(text)
        except Exception:
            return None
    return None


def _coerce_int_value(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        try:
            return int(value)
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        lowered = text.lower()
        if lowered in {"none", "nan", "null"}:
            return None
        try:
            return int(float(text))
        except Exception:
            return None
    return None


def _limit_lr_grid_dataset(train_ds, limit: int | None):
    if limit is None or limit <= 0:
        return train_ds
    try:
        length = len(train_ds)  # type: ignore[arg-type]
    except Exception:
        length = None
    if length is not None and length <= limit:
        return train_ds
    try:
        from datasets import Dataset, DatasetDict  # type: ignore
    except Exception:  # pragma: no cover - datasets optional
        Dataset = DatasetDict = None  # type: ignore
    try:
        if Dataset is not None and isinstance(train_ds, Dataset):
            return train_ds.select(range(limit))
        if DatasetDict is not None and isinstance(train_ds, DatasetDict):
            return train_ds.select(range(limit))
    except Exception:
        pass
    if isinstance(train_ds, list):
        return train_ds[:limit]
    if isinstance(train_ds, tuple):
        return train_ds[:limit]
    if hasattr(train_ds, 'select'):
        try:
            return train_ds.select(range(limit))
        except Exception:
            return train_ds
    return train_ds



def _normalize_learning_rate_candidate(raw: Any, base_lr: float) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip().lower()
        if not text:
            return None
        if text in {"base", "default"}:
            return base_lr
        if text.endswith("x"):
            try:
                multiplier = float(text[:-1])
            except Exception:
                multiplier = None
            if multiplier is not None and multiplier > 0:
                return base_lr * multiplier
    value = _coerce_float_value(raw)
    if value is not None and value > 0:
        return float(value)
    return None


def _resolve_lr_grid_candidates(base_lr: float, grid_cfg: dict[str, Any]) -> list[float]:
    include_base = grid_cfg.get("include_base", True)
    max_trials = _coerce_int_value(grid_cfg.get("max_trials") or grid_cfg.get("limit"))
    candidates: list[float] = []

    values = grid_cfg.get("values")
    if isinstance(values, (list, tuple)):
        for raw in values:
            candidate = _normalize_learning_rate_candidate(raw, base_lr)
            if candidate is not None:
                candidates.append(candidate)

    multipliers = grid_cfg.get("multipliers")
    if isinstance(multipliers, (list, tuple)):
        for raw in multipliers:
            mult = _coerce_float_value(raw)
            if mult is not None and mult > 0:
                candidates.append(base_lr * mult)

    if not candidates:
        num_trials = _coerce_int_value(
            grid_cfg.get("num_trials")
            or grid_cfg.get("num_steps")
            or grid_cfg.get("steps")
            or grid_cfg.get("k")
        )
        if num_trials and num_trials > 0:
            min_lr = _normalize_learning_rate_candidate(
                grid_cfg.get("min_lr") or grid_cfg.get("min"), base_lr
            )
            max_lr = _normalize_learning_rate_candidate(
                grid_cfg.get("max_lr") or grid_cfg.get("max"), base_lr
            )
            spacing = str(grid_cfg.get("spacing") or grid_cfg.get("mode") or "log").strip().lower()
            if min_lr is None and max_lr is None:
                spread = _coerce_float_value(
                    grid_cfg.get("spread")
                    or grid_cfg.get("ratio")
                    or grid_cfg.get("step_factor")
                    or grid_cfg.get("range_multiplier")
                )
                if spread is None or spread <= 1.0:
                    spread = 3.0
                min_lr = base_lr / spread
                max_lr = base_lr * spread
            if min_lr is None:
                min_lr = max(base_lr * 0.5, 1e-7)
            if max_lr is None:
                max_lr = max(base_lr * 1.5, min_lr * 1.1)
            if num_trials == 1:
                candidates = [base_lr if include_base else float(max(min_lr, min(max_lr, base_lr)))]
            else:
                min_lr = max(min_lr, 1e-9)
                max_lr = max(max_lr, min_lr * 1.01)
                if spacing == "linear":
                    candidates = [float(v) for v in np.linspace(min_lr, max_lr, num_trials)]
                else:
                    candidates = [float(v) for v in np.geomspace(min_lr, max_lr, num_trials)]

    if include_base and base_lr > 0:
        candidates.append(base_lr)

    normalized: list[float] = []
    seen: set[str] = set()
    for value in candidates:
        if not value or value <= 0:
            continue
        key = f"{value:.12g}"
        if key in seen:
            continue
        seen.add(key)
        normalized.append(float(value))

    if max_trials and max_trials > 0:
        normalized = normalized[: max_trials]

    return normalized


def _resolve_lr_grid_metric_keys(grid_cfg: dict[str, Any]) -> list[str]:
    metric_raw = grid_cfg.get("metric") or grid_cfg.get("metrics")
    if isinstance(metric_raw, str):
        keys = [metric_raw]
    elif isinstance(metric_raw, (list, tuple)):
        keys = [str(m) for m in metric_raw if m is not None]
    else:
        keys = []
    default_keys = [
        "loss_train_min",
        "loss_eval_min",
        "loss_train_final",
        "train_loss",
    ]
    for key in default_keys:
        if key not in keys:
            keys.append(key)
    return keys


def _resolve_lr_grid_metric_mode(grid_cfg: dict[str, Any]) -> str:
    mode_raw = (
        grid_cfg.get("metric_mode")
        or grid_cfg.get("metric_direction")
        or grid_cfg.get("metric_goal")
        or grid_cfg.get("metric_preference")
    )
    if isinstance(mode_raw, str):
        mode = mode_raw.strip().lower()
        if mode in {"max", "maximize", "higher", "desc", "decreasing"}:
            return "max"
        if mode in {"min", "minimize", "lower", "asc", "ascending"}:
            return "min"
    maximize_flag = grid_cfg.get("maximize_metric") or grid_cfg.get("metric_maximize") or grid_cfg.get("prefer_higher")
    try:
        if maximize_flag is not None and bool(maximize_flag):
            return "max"
    except Exception:
        pass
    return "min"


def _resolve_metric_candidate(metrics: dict[str, Any], key: str) -> float | None:
    if not isinstance(metrics, dict):
        return None

    def _get_nested_value(blob: dict[str, Any], dotted_key: str) -> Any:
        current: Any = blob
        for part in dotted_key.split("."):
            if not isinstance(current, dict):
                return None
            if part not in current:
                return None
            current = current[part]
        return current

    candidate = metrics.get(key) if "." not in key else _get_nested_value(metrics, key)
    if candidate is None:
        return None
    if isinstance(candidate, (int, float)):
        return float(candidate)
    if isinstance(candidate, str):
        stripped = candidate.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except Exception:
            return None
    return None


def _extract_metric_value(metrics: dict[str, Any] | None, metric_keys: list[str]) -> float | None:
    if not metrics or not isinstance(metrics, dict):
        return None
    for key in metric_keys:
        candidate = _resolve_metric_candidate(metrics, key)
        if candidate is not None:
            return candidate
    return None


def _copy_best_reload_path(src: Path, dest: Path) -> None:
    if dest.exists():
        cleanup_directories([str(dest)])
    shutil.copytree(src, dest, dirs_exist_ok=True)


def _run_ttt_mini_lr_grid(
    mc: ModelContext,
    train_ds,
    base_args: dict[str, Any],
    base_lr: float,
    grid_cfg: dict[str, Any],
    candidates: list[float],
    *,
    source_model_path: str | None = None,
    desired_output_path: str | None = None,
) -> tuple[bool, dict[str, Any] | None] | None:
    total = len(candidates)
    if total == 0:
        return None
    source_model_path = source_model_path or mc.model_path
    desired_output_path = desired_output_path or config.RELOAD_PATH
    max_steps_raw = grid_cfg.get("max_steps") or grid_cfg.get("train_steps") or grid_cfg.get("steps")
    max_steps_override = _coerce_int_value(max_steps_raw) if max_steps_raw is not None else None
    # Skip grid search if only the base learning rate is present
    if total == 1 and abs(candidates[0] - base_lr) <= max(1e-9, base_lr * 1e-6):
        return None

    metric_keys = _resolve_lr_grid_metric_keys(grid_cfg)
    metric_mode = _resolve_lr_grid_metric_mode(grid_cfg)
    def _score_for_metric(value: Any) -> float:
        if value is None:
            return float("inf")
        try:
            numeric = float(value)
        except Exception:
            return float("inf")
        if math.isnan(numeric):
            return float("inf")
        return -numeric if metric_mode == "max" else numeric
    mode_label = "maximize" if metric_mode == "max" else "minimize"
    print(f"⚙️  Mini LR grid will {mode_label} metric '{metric_keys[0]}' (fallback order preserved).")
    if max_steps_override is not None and max_steps_override > 0:
        print(f"⚙️  Mini LR grid limiting each trial to {max_steps_override} training step(s)")
    base_reload_path = Path(desired_output_path)
    trial_records: list[dict[str, Any]] = []
    best_info: dict[str, Any] | None = None
    interpolation_summary: dict[str, Any] | None = None
    loess_summary: dict[str, Any] | None = None

    def _run_single_trial(lr_candidate: float, dir_suffix: str, origin: str) -> dict[str, Any]:
        nonlocal best_info
        trial_dir = base_reload_path.parent / dir_suffix
        if trial_dir.exists():
            cleanup_directories([str(trial_dir)])
        trial_args = dict(base_args)
        trial_args["learning_rate"] = lr_candidate
        if max_steps_override is not None and max_steps_override > 0:
            trial_args["max_steps"] = max_steps_override
        trial_args["save_strategy"] = "no"
        trial_args["save_total_limit"] = 1
        trial_args["save_optimizer"] = False

        metrics = None
        metric_value = None
        metric_source: str | None = None
        metric_details: dict[str, float] = {}
        available_metric_keys: list[str] = []
        status = "success"
        error_text = None
        try:
            metrics = train_distributed(source_model_path, train_ds, str(trial_dir), trial_args)
            if isinstance(metrics, dict):
                try:
                    available_metric_keys = sorted(str(k) for k in metrics.keys())
                except Exception:
                    available_metric_keys = [str(k) for k in metrics.keys()]
                for key in metric_keys:
                    candidate_val = _resolve_metric_candidate(metrics, key)
                    if candidate_val is None:
                        continue
                    metric_details[key] = candidate_val
                    if metric_value is None:
                        metric_value = candidate_val
                        metric_source = key
            if metric_value is not None:
                source_name = metric_source or metric_keys[0]
                print(f"     ↳ metric[{source_name}]={metric_value:.6g}")
            else:
                message = "     ↳ metric unavailable; using fallback ordering"
                if available_metric_keys:
                    preview = ", ".join(available_metric_keys[:8])
                    if len(available_metric_keys) > 8:
                        preview += ", …"
                    message += f" (available keys: {preview})"
                print(message)
        except Exception as exc:  # noqa: PERF203 - propagate detailed failure
            status = "failed"
            error_text = str(exc)
            print(f"     ↳ Trial failed: {error_text}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
        finally:
            _safe_gpu_clear()

        record = {
            "learning_rate": lr_candidate,
            "metric": metric_value,
            "status": status,
            "path": str(trial_dir),
            "origin": origin,
        }
        if error_text:
            record["error"] = error_text
        if metric_source:
            record["metric_source"] = metric_source
        if metric_details:
            record["metric_details"] = dict(metric_details)
        if available_metric_keys:
            record["metric_keys_available"] = available_metric_keys[:12]
        record["sequence"] = len(trial_records) + 1
        trial_records.append(record)

        keep_dir = False
        if status == "success":
            score = _score_for_metric(metric_value)
            if best_info is None or score < best_info["score"]:
                previous_best_path = Path(best_info["path"]) if best_info else None
                best_info = {
                    "score": score,
                    "learning_rate": lr_candidate,
                    "metric_value": metric_value,
                    "metrics": metrics,
                    "path": str(trial_dir),
                    "origin": origin,
                    "metric_mode": metric_mode,
                }
                keep_dir = True
                if previous_best_path and previous_best_path.exists():
                    cleanup_directories([str(previous_best_path)])
        if not keep_dir and trial_dir.exists():
            cleanup_directories([str(trial_dir)])
        return record

    print(f"⚙️  Mini LR grid search evaluating {total} learning rate(s)...")
    for idx, lr_candidate in enumerate(candidates, start=1):
        lr_display = f"{lr_candidate:.6g}"
        print(f"   • Trial {idx}/{total}: learning_rate={lr_display}")
        _run_single_trial(lr_candidate, f"{base_reload_path.name}__mini_lr_trial{idx}", "grid")

    successful_trials = [
        entry
        for entry in trial_records
        if entry["status"] == "success" and isinstance(entry.get("metric"), (int, float))
    ]

    interpolation_mode = str(grid_cfg.get("interpolation") or "none").strip().lower()
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess  # type: ignore
    except Exception:
        lowess = None  # type: ignore[assignment]
    if lowess and len(successful_trials) >= 3:
        xs_lowess = np.log10([float(entry["learning_rate"]) for entry in successful_trials])
        ys_lowess = np.array([float(entry["metric"]) for entry in successful_trials], dtype=float)
        frac = 0.6 if len(successful_trials) >= 5 else 0.75
        try:
            smoothed = lowess(ys_lowess, xs_lowess, frac=frac, return_sorted=True)
        except Exception as exc:
            print(f"⚠️  Mini LR LOWESS smoothing failed ({exc}).", file=sys.stderr)
        else:
            if smoothed is not None and len(smoothed):
                smooth_x = np.array(smoothed[:, 0], dtype=float)
                smooth_y = np.array(smoothed[:, 1], dtype=float)
                if metric_mode == "max":
                    best_idx = int(np.argmax(smooth_y))
                else:
                    best_idx = int(np.argmin(smooth_y))
                loess_summary = {
                    "mode": "lowess",
                    "frac": float(frac),
                    "log10_lrs": smooth_x.tolist(),
                    "metrics": smooth_y.tolist(),
                    "predicted_log10_learning_rate": float(smooth_x[best_idx]),
                    "predicted_learning_rate": float(10 ** smooth_x[best_idx]),
                    "predicted_metric": float(smooth_y[best_idx]),
                }
    if interpolation_mode == "quadratic":
        if len(successful_trials) < 3:
            print("⚠️  Mini LR interpolation skipped (need ≥ 3 successful trials).", file=sys.stderr)
        else:
            try:
                xs = np.log10([float(entry["learning_rate"]) for entry in successful_trials])
                ys = [float(entry["metric"]) for entry in successful_trials]
                try:
                    coeffs, cov = np.polyfit(xs, ys, deg=2, cov=True)  # type: ignore[misc]
                except TypeError:
                    coeffs = np.polyfit(xs, ys, deg=2)
                    cov = None
            except Exception as exc:
                print(f"⚠️  Mini LR interpolation failed (polyfit error: {exc})", file=sys.stderr)
            else:
                a, b, c = coeffs
                if (metric_mode == "min" and a <= 0) or (metric_mode == "max" and a >= 0):
                    shape_desc = "non-convex" if metric_mode == "min" else "non-concave"
                    print(f"⚠️  Mini LR interpolation skipped ({shape_desc} fit).", file=sys.stderr)
                else:
                    x_star = -b / (2 * a)
                    metric_star = float(a * x_star**2 + b * x_star + c)
                    raw_lr_star = float(10 ** x_star)
                    min_lr = min(entry["learning_rate"] for entry in successful_trials)
                    max_lr = max(entry["learning_rate"] for entry in successful_trials)
                    lr_star = max(min_lr, min(max_lr, raw_lr_star))
                    nearest = min(successful_trials, key=lambda entry: abs(entry["learning_rate"] - lr_star))
                    rel_diff = abs(lr_star - nearest["learning_rate"]) / max(lr_star, 1e-12)
                    min_rel = grid_cfg.get("interpolation_min_rel_distance")
                    if min_rel is None:
                        min_rel = grid_cfg.get("interpolation_min_rel_dist")
                    if min_rel is None:
                        min_rel = grid_cfg.get("interpolation_min_rel")
                    min_rel = float(min_rel) if min_rel is not None else 0.05
                    interpolation_summary = {
                        "mode": "quadratic",
                        "coefficients": [float(a), float(b), float(c)],
                        "predicted_learning_rate": lr_star,
                        "predicted_raw_learning_rate": raw_lr_star,
                        "predicted_log10_learning_rate": float(x_star),
                        "predicted_metric": metric_star,
                        "nearest_sample_learning_rate": nearest["learning_rate"],
                        "nearest_sample_metric": nearest.get("metric"),
                        "relative_distance_to_nearest": rel_diff,
                        "min_relative_distance_required": min_rel,
                    }
                    if cov is not None:
                        interpolation_summary["coefficient_covariance"] = np.asarray(cov, dtype=float).tolist()
                    verify_flag = grid_cfg.get("interpolation_verify")
                    verify_interp = True if verify_flag is None else _truthy(verify_flag)
                    interpolation_summary["verification_enabled"] = bool(verify_interp)
                    if rel_diff < min_rel:
                        interpolation_summary["status"] = "skipped_near_sample"
                        print(
                            "ℹ️  Mini LR interpolation suggestion is within the configured proximity of an observed trial; "
                            "skipping verification run."
                        )
                    elif not verify_interp:
                        interpolation_summary["status"] = "predicted"
                        print(
                            f"ℹ️  Mini LR interpolation suggests learning_rate={lr_star:.6g} "
                            "(verification disabled)."
                        )
                    else:
                        print(
                            f"   • Interpolation trial: learning_rate={lr_star:.6g} "
                            f"(raw prediction {raw_lr_star:.6g})"
                        )
                        interp_record = _run_single_trial(
                            lr_star, f"{base_reload_path.name}__mini_lr_interp", "interpolation"
                        )
                        interp_status = "verification_success" if interp_record["status"] == "success" else "verification_failed"
                        interpolation_summary.update(
                            {
                                "status": interp_status,
                                "verification_status": interp_record["status"],
                                "verification_metric": interp_record.get("metric"),
                                "verification_learning_rate": interp_record["learning_rate"],
                            }
                        )

    if best_info is None:
        print("⚠️  Mini LR grid search failed for all trials; falling back to standard training.", file=sys.stderr)
        return None

    summary = f"✅ Mini LR grid best learning_rate={best_info['learning_rate']:.6g}"
    if best_info["metric_value"] is not None:
        trend_label = "max" if metric_mode == "max" else "min"
        summary += f" (metric={best_info['metric_value']:.6g}, mode={trend_label})"
    else:
        summary += " (metric unavailable)"
    print(summary)
    _print_mini_lr_trial_table(trial_records, metric_keys)
    chart_path = _maybe_generate_mini_lr_chart(
        trial_records,
        best_info,
        interpolation_summary,
        loess_summary,
        metric_keys,
    )
    if chart_path:
        print(f"📈 Mini LR chart saved to: {chart_path}")

    best_path = Path(best_info["path"])
    _copy_best_reload_path(best_path, Path(config.RELOAD_PATH))
    best_metrics = dict(best_info.get("metrics") or {})
    trials_for_report: list[dict[str, Any]] = []
    for entry in trial_records:
        report_entry = {
            "learning_rate": entry["learning_rate"],
            "status": entry["status"],
            "origin": entry.get("origin"),
        }
        if entry.get("metric") is not None:
            report_entry["metric"] = entry["metric"]
        if entry.get("metric_source"):
            report_entry["metric_source"] = entry["metric_source"]
        if entry.get("metric_details"):
            report_entry["metric_details"] = entry["metric_details"]
        if entry.get("metric_keys_available"):
            report_entry["metric_keys_available"] = entry["metric_keys_available"]
        if entry.get("error"):
            report_entry["error"] = entry["error"]
        trials_for_report.append(report_entry)

    best_metrics["mini_lr_grid"] = {
        "metric_keys": metric_keys,
        "best_learning_rate": best_info["learning_rate"],
        "best_metric": best_info["metric_value"],
        "metric_mode": metric_mode,
        "trials": trials_for_report,
    }
    if interpolation_summary:
        best_metrics["mini_lr_grid"]["interpolation"] = interpolation_summary
    if loess_summary:
        best_metrics["mini_lr_grid"]["loess"] = loess_summary
    return True, best_metrics, best_info, trial_records


def _should_use_persistent_lora_ttt(mc: ModelContext) -> tuple[bool, str]:
    """Return whether grouped TTT can use the base-model-resident LoRA worker."""
    if _truthy(os.environ.get("ARC_DISABLE_PERSISTENT_LORA_TTT")):
        return False, "disabled by ARC_DISABLE_PERSISTENT_LORA_TTT"
    requested = mc.get(
        "persistent_lora_ttt",
        "training",
        os.environ.get("ARC_PERSISTENT_LORA_TTT", "1"),
    )
    if not _truthy(requested):
        return False, "persistent_lora_ttt disabled"
    if config.USE_FLAX:
        return False, "Flax training path"
    if torch is None or not torch.cuda.is_available():
        return False, "CUDA unavailable"
    try:
        visible_gpu_count = int(torch.cuda.device_count())
    except Exception:
        visible_gpu_count = 0
    reserve_inference_gpu = _truthy(os.environ.get("ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE", "1"))
    if visible_gpu_count <= 1 and reserve_inference_gpu:
        return False, "persistent LoRA TTT needs at least 2 visible GPUs when reserving an inference GPU"
    if not (mc.task_group_size and mc.task_group_size > 0):
        return False, "not grouped TTT"
    if mc.model_averaging:
        return False, "model averaging path"
    if mc.is_coda:
        return False, "CoDA path"
    if bool(mc.get("use_notebook_runner", "general", False)):
        return False, "notebook runner path"
    if str(mc.get("fast_backend", "general", "transformers") or "").strip().lower() == "unsloth":
        return False, "Unsloth-backed training"
    if _resolve_mini_lr_grid_config(mc):
        return False, "mini LR grid enabled"
    self_ttt_cfg = _get_self_ttt_cfg(mc)
    if _self_ttt_stage_enabled(self_ttt_cfg, "before") or _self_ttt_stage_enabled(self_ttt_cfg, "after"):
        return False, "self-TTT stage enabled"
    lora_cfg = mc.get("lora", "training")
    if not (isinstance(lora_cfg, dict) and _truthy(lora_cfg.get("enabled"))):
        return False, "LoRA training disabled"
    if not _truthy(mc.get("save_adapter_only", "training", True)):
        return False, "adapter-only save disabled"
    try:
        num_processes = int(mc.get("num_processes", "training", 1) or 1)
    except Exception:
        num_processes = 1
    if num_processes != 1:
        return False, f"num_processes={num_processes}"
    return True, "compatible grouped adapter-only LoRA TTT"


@dataclass
class _ParallelLoraGroupUnit:
    run_num: int
    cur_run_keys: list[str]
    ttt_items: list[Any]
    inf_data: dict[str, Any]
    run_stats: dict[str, Any]


@dataclass
class _ParallelLoraGroupResult:
    run_num: int
    cur_run_keys: list[str]
    raw_pred: dict[str, Any]
    run_stats: dict[str, Any]
    ttft_train_metrics: dict[str, Any] | None = None
    error: str | None = None
    traceback_text: str | None = None
    worker_idx: int | None = None
    cuda_visible_devices: str | None = None
    duration: float = 0.0


def _visible_cuda_device_ids() -> list[str]:
    raw = str(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if raw:
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if parts:
            return parts
    if torch is None or not torch.cuda.is_available():
        return []
    try:
        count = int(torch.cuda.device_count())
    except Exception:
        count = 0
    return [str(idx) for idx in range(max(0, count))]


def _should_use_parallel_persistent_lora_ttt(
    mc: ModelContext,
    *,
    model_task_groups: list[list[str]] | None,
    run_plans: list[tuple[list[str], bool]],
    persistent_lora_ok: bool,
    persistent_lora_reason: str,
    use_distinct_runs: bool,
) -> tuple[bool, str, list[str]]:
    """Return whether independent grouped TTT can run as one resident worker per GPU."""
    if _truthy(os.environ.get("ARC_DISABLE_PARALLEL_PERSISTENT_LORA_TTT")):
        return False, "disabled by ARC_DISABLE_PARALLEL_PERSISTENT_LORA_TTT", []
    requested = mc.get(
        "parallel_persistent_lora_ttt",
        "training",
        os.environ.get("ARC_PARALLEL_PERSISTENT_LORA_TTT", "1"),
    )
    if requested is not None and not _truthy(requested):
        return False, "parallel persistent LoRA TTT disabled", []
    if not persistent_lora_ok:
        return False, f"persistent LoRA unavailable: {persistent_lora_reason}", []
    if not model_task_groups or len(run_plans) <= 1:
        return False, "not enough grouped work", []
    if not mc.ttt_enabled:
        return False, "TTT disabled", []
    if not mc.airv_enabled:
        return False, "AIRV disabled", []
    if use_distinct_runs:
        return False, "distinct ensemble item runs require serial handling", []
    if mc.scaling_enabled_for_model:
        return False, "scaling phases require serial handling", []
    if mc.ensemble.get("iterative_ensemble_mode", False):
        return False, "iterative ensemble mode requires serial state reuse", []
    if bool(mc.ensemble.get("reuse_finetuned_base_between_groups", True)):
        return False, "reuse_finetuned_base_between_groups is enabled", []

    devices = _visible_cuda_device_ids()
    if len(devices) <= 1:
        return False, "parallel grouped TTT needs at least 2 visible GPUs", []
    workers_per_gpu_raw = os.environ.get("ARC_PERSISTENT_LORA_WORKERS_PER_GPU", "1")
    try:
        workers_per_gpu = int(workers_per_gpu_raw or 1)
    except Exception:
        workers_per_gpu = 1
    if workers_per_gpu != 1:
        print(
            "⚠️ ARC_PERSISTENT_LORA_WORKERS_PER_GPU is currently capped to 1 "
            f"(requested {workers_per_gpu}).",
            file=sys.stderr,
        )
    requested_workers_raw = mc.get(
        "parallel_persistent_lora_workers",
        "training",
        os.environ.get("ARC_PARALLEL_PERSISTENT_LORA_WORKERS"),
    )
    requested_workers = 0
    if requested_workers_raw not in (None, ""):
        try:
            requested_workers = int(requested_workers_raw)
        except Exception:
            requested_workers = 0
    if requested_workers > 0:
        devices = devices[:requested_workers]
    devices = devices[: min(len(devices), len(run_plans))]
    if len(devices) <= 1:
        return False, "parallel worker limit leaves fewer than 2 workers", []
    return True, f"{len(devices)} one-GPU persistent LoRA worker(s)", devices


def _parallel_lora_reload_path(run_num: int, cur_run_keys: list[str], worker_idx: int) -> str:
    root = f"{config.RELOAD_PATH}_parallel_lora"
    key_label = "_".join(_sanitize_task_dirname(k) for k in cur_run_keys[:3])
    if len(cur_run_keys) > 3:
        key_label += f"_plus{len(cur_run_keys) - 3}"
    key_label = key_label or f"run_{run_num + 1}"
    return os.path.join(root, f"worker_{worker_idx}", f"run_{run_num + 1}_{key_label}")


def _run_parallel_lora_group_unit(
    *,
    unit: _ParallelLoraGroupUnit,
    session: PersistentLoraTrainingSession,
    worker_idx: int,
    cuda_visible_devices: str,
    mc: ModelContext,
    runtime,
    run_logger,
    start_time: float,
    model_deadline: float | None,
) -> _ParallelLoraGroupResult:
    unit_start = time.time()
    model_for_run = mc.model_path
    reload_path = _parallel_lora_reload_path(unit.run_num, unit.cur_run_keys, worker_idx)
    raw_pred: dict[str, Any] = {}
    ttft_train_metrics: dict[str, Any] | None = None
    run_stats = dict(unit.run_stats)
    try:
        train_ds = _prep_ttt_dataset(
            unit.ttt_items,
            include_grid_features=_grid_feature_targets_enabled(mc),
        )
        if mc.ttt_enabled and train_ds is not None and len(train_ds) > 0:
            ok, ttft_train_metrics = _run_ttt(
                mc,
                runtime,
                run_logger,
                unit.run_num,
                train_ds,
                source_model_path=mc.model_path,
                desired_output_path=reload_path,
                training_session=session,
            )
            if ok:
                model_for_run = reload_path
        inf_payload = {
            k: v
            for k, v in unit.inf_data.items()
            if k in unit.cur_run_keys and isinstance(v, dict) and v.get("tasks")
        }
        if inf_payload:
            if model_for_run == reload_path:
                raw_pred = _infer_for_payload(
                    model_for_run,
                    inf_payload,
                    mc,
                    runtime_budget_seconds=_runtime_budget_seconds(
                        start_time,
                        model_deadline=model_deadline,
                    ),
                    inference_session=session,
                )
            else:
                raw_pred = _infer_for_payload(
                    model_for_run,
                    inf_payload,
                    mc,
                    runtime_budget_seconds=_runtime_budget_seconds(
                        start_time,
                        model_deadline=model_deadline,
                    ),
                    cuda_visible_devices=cuda_visible_devices,
                )
        return _ParallelLoraGroupResult(
            run_num=unit.run_num,
            cur_run_keys=list(unit.cur_run_keys),
            raw_pred=raw_pred,
            run_stats=run_stats,
            ttft_train_metrics=ttft_train_metrics,
            worker_idx=worker_idx,
            cuda_visible_devices=cuda_visible_devices,
            duration=time.time() - unit_start,
        )
    except BaseException as exc:
        return _ParallelLoraGroupResult(
            run_num=unit.run_num,
            cur_run_keys=list(unit.cur_run_keys),
            raw_pred=raw_pred,
            run_stats=run_stats,
            ttft_train_metrics=ttft_train_metrics,
            error=str(exc),
            traceback_text=traceback.format_exc(),
            worker_idx=worker_idx,
            cuda_visible_devices=cuda_visible_devices,
            duration=time.time() - unit_start,
        )
    finally:
        if reload_path != mc.model_path and os.path.exists(reload_path) and not config.PRESERVE_FINETUNED_MODEL:
            cleanup_directories([reload_path])
        _safe_gpu_clear()


def _run_parallel_persistent_lora_grouped_runs(
    runtime,
    tasks,
    state,
    mc: ModelContext,
    *,
    model_idx: int,
    logged_model_idx: int,
    current_model_settings: dict[str, Any],
    active_task_keys: list[str],
    run_plans: list[tuple[list[str], bool]],
    worker_devices: list[str],
) -> tuple[list[str], dict[str, Any] | None, list[Any] | None]:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    start_time = runtime.start_time
    model_deadline = getattr(runtime, "current_model_deadline", None)
    all_task_data = tasks.all_task_data
    all_task_keys_for_submission = tasks.submission_keys
    work_units: list[_ParallelLoraGroupUnit] = []
    global_aug_stats = state.global_aug_stats

    print(
        "🧩 Parallel persistent LoRA TTT enabled: "
        f"{len(worker_devices)} worker(s) for {len(run_plans)} independent group(s).",
        flush=True,
    )
    for run_num, (cur_run_keys, airv_enabled_run) in enumerate(run_plans):
        if not cur_run_keys:
            continue
        ttt_items, inf_data, ds_stats = _make_ttt_and_infer_datasets(
            mc,
            all_task_data,
            cur_run_keys,
            airv_enabled_for_run=airv_enabled_run,
        )
        update_augmentation_stats(global_aug_stats, ds_stats)
        ttt_items = _maybe_apply_refine_training_to_ttt(ttt_items, mc.model_path)
        run_start = time.time()
        run_stats = {
            "start_time": run_start,
            "ttt_items": len(ttt_items or []),
            "inference_items": sum(len(v.get("tasks", [])) for v in inf_data.values()),
            "active_tasks_before": len(cur_run_keys),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
            "parallel_persistent_lora": True,
        }
        state.per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
        work_units.append(
            _ParallelLoraGroupUnit(
                run_num=run_num,
                cur_run_keys=list(cur_run_keys),
                ttt_items=list(ttt_items or []),
                inf_data=inf_data,
                run_stats=run_stats,
            )
        )

    if not work_units:
        print("Parallel persistent LoRA TTT found no grouped work units.")
        return active_task_keys, None, None

    work_queue: queue.Queue[_ParallelLoraGroupUnit] = queue.Queue()
    for unit in work_units:
        work_queue.put(unit)

    sessions = [
        PersistentLoraTrainingSession(
            cuda_visible_devices=device_id,
            reserve_inference_gpu=False,
            stdout_prefix=f"[LoRA GPU {idx}:{device_id}] ",
        )
        for idx, device_id in enumerate(worker_devices)
    ]

    def _worker_loop(worker_idx: int, session: PersistentLoraTrainingSession, device_id: str):
        worker_results: list[_ParallelLoraGroupResult] = []
        while True:
            try:
                unit = work_queue.get_nowait()
            except queue.Empty:
                break
            if _time_limit_reached(start_time, model_deadline=model_deadline):
                worker_results.append(
                    _ParallelLoraGroupResult(
                        run_num=unit.run_num,
                        cur_run_keys=list(unit.cur_run_keys),
                        raw_pred={},
                        run_stats=dict(unit.run_stats),
                        error="time limit reached before worker started group",
                        worker_idx=worker_idx,
                        cuda_visible_devices=device_id,
                    )
                )
                continue
            print(
                f"[LoRA GPU {worker_idx}:{device_id}] Group run {unit.run_num + 1}: "
                f"{', '.join(unit.cur_run_keys)}",
                flush=True,
            )
            worker_results.append(
                _run_parallel_lora_group_unit(
                    unit=unit,
                    session=session,
                    worker_idx=worker_idx,
                    cuda_visible_devices=device_id,
                    mc=mc,
                    runtime=runtime,
                    run_logger=run_logger,
                    start_time=start_time,
                    model_deadline=model_deadline,
                )
            )
        return worker_results

    results: list[_ParallelLoraGroupResult] = []
    try:
        with ThreadPoolExecutor(max_workers=len(sessions), thread_name_prefix="parallel-lora") as executor:
            futures = [
                executor.submit(_worker_loop, idx, session, worker_devices[idx])
                for idx, session in enumerate(sessions)
            ]
            for fut in as_completed(futures):
                results.extend(fut.result())
    finally:
        for session in sessions:
            session.close()

    last_ttft_train_metrics: dict[str, Any] | None = None
    last_ttt_items_for_scaling: list[Any] | None = None
    for result in sorted(results, key=lambda item: item.run_num):
        run_num = result.run_num
        run_stats = result.run_stats
        if result.error:
            _record_runtime_error(
                state,
                bucket="training_errors",
                model_name=mc.model_basename,
                run_num=run_num,
                task_key=",".join(result.cur_run_keys),
                stage="parallel_persistent_lora",
                exc=RuntimeError(result.error),
            )
            print(
                f"Parallel persistent LoRA group {run_num + 1} failed on "
                f"worker {result.worker_idx}: {result.error}",
                file=sys.stderr,
            )
            if result.traceback_text:
                print(result.traceback_text, file=sys.stderr)
        if result.ttft_train_metrics:
            last_ttft_train_metrics = result.ttft_train_metrics
        _accumulate_ttrl_candidates_for_raw_pred(state, model_path=mc.model_path, raw_pred=result.raw_pred)
        run_delta = _postprocess_and_aggregate(result.raw_pred, mc, state, model_idx, run_num)
        run_stats.update(run_delta)
        _persist_submission_snapshot(
            state,
            all_task_keys_for_submission,
            reason=f"{mc.model_basename} parallel group {run_num + 1} complete",
        )
        _score_and_log(
            runtime,
            mc,
            tasks,
            state,
            run_logger,
            run_num,
            run_stats,
            skip_visuals=mc.scaling_enabled_for_model,
        )
        if active_task_keys:
            active_task_keys, filt = _filter_active_tasks(state, active_task_keys, current_model_settings)
            if filt:
                state.global_filter_stats["total_filtering_calls"] += 1
                state.global_filter_stats["total_tasks_filtered"] = filt.get("filtered_total", 0)
                state.global_filter_stats["total_correct_filtered"] = filt.get("filtered_correct", 0)
                state.global_filter_stats["total_remaining_tasks"] = filt.get("remaining_total", 0)
                state.global_filter_stats["total_correct_remaining"] = filt.get("remaining_correct", 0)
                state.global_filter_stats["filtering_history"].append(
                    {
                        "model": mc.model_basename,
                        "run": run_num + 1,
                        "stage": "post_scoring_parallel_persistent_lora",
                        "filtered_correct": filt.get("filtered_correct", 0),
                        "filtered_total": filt.get("filtered_total", 0),
                        "remaining_correct": filt.get("remaining_correct", 0),
                        "remaining_total": filt.get("remaining_total", 0),
                        "current_threshold": filt.get("current_threshold"),
                        "optimal_threshold": filt.get("optimal_threshold"),
                    }
                )
        run_stats["duration"] = result.duration
        run_stats["active_tasks_after"] = len(active_task_keys)
        run_stats["parallel_worker_idx"] = result.worker_idx
        run_stats["parallel_cuda_visible_devices"] = result.cuda_visible_devices
        run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
        session_logger.log_run_completion(
            run_stats.get("score", 0),
            {
                "model": mc.model_basename,
                "run_number": run_num + 1,
                "duration": result.duration,
                "solved_tasks": run_stats.get("solved_tasks", 0),
                "total_tasks": run_stats.get("total_tasks", 0),
                "active_tasks_remaining": len(active_task_keys),
            },
        )
    return active_task_keys, last_ttft_train_metrics, last_ttt_items_for_scaling


def _run_ttt(
    mc: ModelContext,
    runtime,
    run_logger,
    run_num: int,
    train_ds,
    *,
    source_model_path: str | None = None,
    desired_output_path: str | None = None,
    training_session: PersistentLoraTrainingSession | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    if not train_ds:
        print("TTT dataset empty. Skipping fine-tuning.", file=sys.stderr)
        return False, None
    source_model_path = source_model_path or mc.model_path
    desired_output_path = desired_output_path or config.RELOAD_PATH
    print(f"Starting TTT with {len(train_ds)} examples…")
    if mc.is_coda:
        _print_phase_marker(mc, "ttt")
        summary = _format_coda_training_summary(mc)
        if summary:
            print(summary)
    args = _build_train_args(
        mc,
        seed=int(time.time() * 1000) % 100000 + run_num,
        enable_tf=mc.get("enable_token_filtering", "general", True),
        phase="ttt",
    )
    runtime_budget_seconds = _runtime_budget_seconds(
        runtime.start_time,
        model_deadline=getattr(runtime, "current_model_deadline", None),
    )
    if runtime_budget_seconds is not None:
        args["runtime_budget_seconds"] = runtime_budget_seconds
    _apply_train_until_early_stop_budget(args, len(train_ds), mc)
    _configure_ttt_checkpoint_args(
        args,
        len(train_ds),
        mc,
        context="TTT",
        fallback_save_steps=mc.get("save_steps", "training", None),
    )
    # Add tracking
    if hasattr(run_logger, "run_id"):
        args["run_id"] = run_logger.run_id

    raw_grid_cfg = mc.settings.get("training", {}).get("mini_lr_grid") if isinstance(mc.settings, dict) else None
    grid_cfg = _resolve_mini_lr_grid_config(mc)
    base_lr_value = _coerce_float_value(args.get("learning_rate"))

    allowed_columns = {"prompt", "correct_answer", *DIFFERENCE_MAP_COLUMNS, *GRID_FEATURE_COLUMNS}
    if bool(mc.get("ttt_grouped_batching", "training", False)):
        allowed_columns.add("ttt_group_key")
    extra_columns = [col for col in getattr(train_ds, "column_names", []) if col not in allowed_columns]
    train_ds_core = train_ds.remove_columns(extra_columns) if extra_columns else train_ds
    if grid_cfg:
        if base_lr_value is None:
            print("⚠️  Mini LR grid requested but base learning rate is missing; skipping sweep.", file=sys.stderr)
        else:
            candidates = _resolve_lr_grid_candidates(base_lr_value, grid_cfg)
            if not candidates:
                print(
                    "⚠️  Mini LR grid produced no candidate learning rates; falling back to standard TTFT.",
                    file=sys.stderr,
                )
            else:
                subset_limit = _coerce_int_value(
                    grid_cfg.get("ttt_items")
                    or grid_cfg.get("limit_examples")
                    or grid_cfg.get("max_examples")
                    or grid_cfg.get("sample_size")
                )
                grid_train_ds = _limit_lr_grid_dataset(train_ds_core, subset_limit)
                if subset_limit and subset_limit > 0:
                    try:
                        actual_len = len(grid_train_ds)  # type: ignore[arg-type]
                    except Exception:
                        actual_len = None
                    msg_subset = f"⚙️  Mini LR grid limiting TTFT dataset to {subset_limit} example(s)"
                    if actual_len is not None and actual_len != subset_limit:
                        msg_subset += f" (actual: {actual_len})"
                    print(msg_subset)

                grid_result = _run_ttt_mini_lr_grid(
                    mc,
                    grid_train_ds,
                    args,
                    base_lr_value,
                    grid_cfg,
                    candidates,
                    source_model_path=source_model_path,
                    desired_output_path=desired_output_path,
                )
                if grid_result is not None:
                    success, metrics, best_info, trial_records = grid_result
                    best_lr = None
                    mini_metrics = metrics.get("mini_lr_grid") if isinstance(metrics, dict) else None
                    if isinstance(mini_metrics, dict):
                        best_lr = mini_metrics.get("best_learning_rate")
                    finalize_setting = grid_cfg.get("finalize_full_run")
                    finalize_full_run = True if finalize_setting is None else _truthy(finalize_setting)
                    best_path = Path(best_info["path"])
                    if success and finalize_full_run and best_lr:
                        print(
                            f"🔁 Re-running TTFT on full dataset with best learning rate {best_lr:.6g} "
                            "(mini LR grid finalize)."
                        )
                        final_args = dict(args)
                        final_args["learning_rate"] = best_lr
                        final_args["save_strategy"] = args.get("save_strategy", "steps")
                        final_args["save_optimizer"] = args.get("save_optimizer", True)
                        if "save_total_limit" in args:
                            final_args["save_total_limit"] = args["save_total_limit"]
                        if args.get("max_steps") and args["max_steps"] > 0:
                            final_args["max_steps"] = args["max_steps"]
                        else:
                            final_args["max_steps"] = -1
                        safe_output_path, needs_promote = _resolve_safe_training_output_path(
                            source_model_path,
                            desired_output_path,
                            phase_tag=f"ttt_mini_grid_finalize_run_{run_num + 1}",
                        )
                        final_metrics = None
                        try:
                            final_metrics = train_distributed(
                                source_model_path,
                                train_ds_core,
                                safe_output_path,
                                final_args,
                            )
                            if needs_promote:
                                _finalize_training_output_path(safe_output_path, desired_output_path)
                            print("TTT (final) successful. Using:", desired_output_path)
                            if isinstance(mini_metrics, dict):
                                mini_metrics["finalize_full_run"] = {
                                    "learning_rate": best_lr,
                                    "metrics": final_metrics,
                                }
                            if isinstance(metrics, dict):
                                if final_metrics:
                                    metrics["final_ttt_metrics"] = final_metrics
                            elif final_metrics:
                                metrics = final_metrics
                        except Exception as exc:
                            print(
                                f"⚠️  Final TTFT run with best learning rate failed: {exc}. "
                                "Continuing with best mini-grid weights.",
                                file=sys.stderr,
                            )
                            traceback.print_exc(file=sys.stderr)
                        finally:
                            if best_path.exists():
                                cleanup_directories([str(best_path)])
                    else:
                        if best_path.exists():
                            cleanup_directories([str(best_path)])
                    if success:
                        print("TTT successful. Using:", desired_output_path)
                    else:
                        print("TTT mini grid search failed to produce a model.", file=sys.stderr)
                    _safe_gpu_clear()
                    return success, metrics
    elif raw_grid_cfg:
        print("⚠️  Mini LR grid configured but disabled; skipping sweep.", file=sys.stderr)

    safe_output_path, needs_promote = _resolve_safe_training_output_path(
        source_model_path,
        desired_output_path,
        phase_tag=f"ttt_run_{run_num + 1}",
    )
    def _is_nonfinite_ttt_error(exc: Exception) -> bool:
        return is_nonfinite_ttt_error(exc)

    def _uses_reduced_precision(train_args: dict[str, Any]) -> bool:
        return bool(
            train_args.get("use_mixed_precision")
            or train_args.get("use_bf16")
            or train_args.get("use_fp16")
        )

    def _clear_ttt_output(path: str) -> None:
        if os.path.exists(path) and not _paths_equivalent(path, source_model_path):
            cleanup_directories([path])

    try:
        train_runner = training_session.train if training_session is not None else train_distributed
        metrics = train_runner(source_model_path, train_ds_core, safe_output_path, args)
        if needs_promote:
            _finalize_training_output_path(safe_output_path, desired_output_path)
        print("TTT successful. Using:", desired_output_path)
        return True, metrics
    except Exception as e:
        retry_args = _build_ttt_oom_batch_backoff_args(args, e, mc, context="TTT")
        if retry_args is not None:
            traceback.print_exc(file=sys.stderr)
            _clear_ttt_output(safe_output_path)
            _safe_gpu_clear()
            try:
                train_runner = training_session.train if training_session is not None else train_distributed
                metrics = train_runner(source_model_path, train_ds_core, safe_output_path, retry_args)
                if needs_promote:
                    _finalize_training_output_path(safe_output_path, desired_output_path)
                print("TTT successful after OOM batch backoff. Using:", desired_output_path)
                return True, metrics
            except Exception as retry_exc:
                print(
                    f"TTT OOM batch backoff failed for {mc.model_basename}: {retry_exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
                e = retry_exc
        failure_kind = classify_ttt_failure(e)
        if training_session is not None and failure_kind not in {"nonfinite", "device"}:
            print(
                f"Persistent LoRA TTT failed for {mc.model_basename}: {e}. "
                "Falling back to cold training_worker path for this group.",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            _clear_ttt_output(safe_output_path)
            _safe_gpu_clear()
            try:
                metrics = train_distributed(source_model_path, train_ds_core, safe_output_path, args)
                if needs_promote:
                    _finalize_training_output_path(safe_output_path, desired_output_path)
                print("TTT successful after cold fallback. Using:", desired_output_path)
                return True, metrics
            except Exception as fallback_exc:
                print(
                    f"Cold TTT fallback also failed for {mc.model_basename}: {fallback_exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
                e = fallback_exc
        if _is_nonfinite_ttt_error(e) and _uses_reduced_precision(args):
            print(
                f"TTT produced non-finite values for {mc.model_basename}; "
                "retrying once with full-precision training.",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            _clear_ttt_output(safe_output_path)
            _safe_gpu_clear()
            retry_args = dict(args)
            retry_args["use_mixed_precision"] = False
            retry_args["use_bf16"] = False
            retry_args["use_fp16"] = False
            try:
                train_runner = training_session.train if training_session is not None else train_distributed
                metrics = train_runner(source_model_path, train_ds_core, safe_output_path, retry_args)
                if needs_promote:
                    _finalize_training_output_path(safe_output_path, desired_output_path)
                print("TTT successful after full-precision retry. Using:", desired_output_path)
                return True, metrics
            except Exception as retry_exc:
                print(
                    f"TTT full-precision retry failed for {mc.model_basename}: {retry_exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
                _clear_ttt_output(safe_output_path)
                return False, None
        msg = f"TTT failed for {mc.model_basename}: {e}"
        print(msg, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        _clear_ttt_output(safe_output_path)
        return False, None
    finally:
        _safe_gpu_clear()


def _infer_for_payload(
    model_for_run: str,
    inf_payload: dict[str, Any],
    mc: ModelContext,
    *,
    settings_override: dict[str, Any] | None = None,
    runtime_budget_seconds: int | None = None,
    cuda_visible_devices: str | None = None,
    inference_session: PersistentLoraTrainingSession | None = None,
) -> dict[str, Any]:
    if not inf_payload:
        print("No inference data; skipping inference.")
        return {}
    print(f"Running inference on {len(inf_payload)} active tasks…")
    settings = build_inference_settings(mc.settings, mc.model_path, mc.airv_enabled)
    if isinstance(settings_override, dict) and settings_override:
        settings = config.deep_update(copy.deepcopy(settings), copy.deepcopy(settings_override))
    cuda_visible_devices = str(cuda_visible_devices or "").strip() or None
    if cuda_visible_devices:
        visible_parts = [part.strip() for part in cuda_visible_devices.split(",") if part.strip()]
        if visible_parts:
            worker_limit = len(visible_parts)
            existing_limit = _coerce_int_value(settings.get("max_gpu_workers") or settings.get("num_workers"))
            if existing_limit is not None and existing_limit > 0:
                worker_limit = min(worker_limit, int(existing_limit))
            settings["max_gpu_workers"] = max(1, int(worker_limit))
            settings["cuda_visible_devices"] = cuda_visible_devices
            print(
                "Persistent LoRA TTT reserved a training GPU; "
                f"running inference with CUDA_VISIBLE_DEVICES={cuda_visible_devices} "
                f"and max_gpu_workers={settings['max_gpu_workers']}."
            )
    if runtime_budget_seconds is not None:
        settings["runtime_budget_seconds"] = int(max(5, runtime_budget_seconds))
        settings["timeout"] = int(max(5, runtime_budget_seconds))
    if mc.is_coda:
        mode = settings.get("generation_mode")
        if isinstance(mode, str) and mode.strip().lower() == "diffusion":
            _print_phase_marker(mc, "inference")
            summary = _format_coda_inference_summary(settings)
            if summary:
                print(summary)
            preset_summary = _format_coda_quality_preset(settings)
            if preset_summary:
                print(preset_summary)

    giotto_cfg = settings.get("giotto") if isinstance(settings.get("giotto"), dict) else {}
    giotto_enabled = bool(settings.get("giotto_enabled") or giotto_cfg.get("enabled"))

    def _giotto_generation_cfg() -> dict[str, Any]:
        if not isinstance(giotto_cfg, dict):
            return {}
        generation_cfg = giotto_cfg.get("generation")
        if not isinstance(generation_cfg, dict):
            generation_cfg = {}
            giotto_cfg["generation"] = generation_cfg
        return generation_cfg

    def _dynamic_batching_enabled() -> bool:
        generation_cfg = _giotto_generation_cfg()
        return bool(
            settings.get("use_dynamic_batching")
            or giotto_cfg.get("use_dynamic_batching")
            or generation_cfg.get("use_dynamic_batching")
        )

    def _current_dynamic_token_budget() -> int:
        generation_cfg = _giotto_generation_cfg()
        for value in (
            generation_cfg.get("max_tokens_per_batch"),
            giotto_cfg.get("max_tokens_per_batch"),
            settings.get("max_tokens_per_batch"),
        ):
            parsed = _coerce_int_value(value)
            if parsed is not None and parsed > 0:
                return int(parsed)
        return 0

    def _current_dynamic_max_batch_size() -> int:
        generation_cfg = _giotto_generation_cfg()
        for value in (
            generation_cfg.get("max_batch_size"),
            giotto_cfg.get("dynamic_max_batch_size"),
            giotto_cfg.get("max_batch_size"),
            settings.get("dynamic_max_batch_size"),
            settings.get("giotto_max_batch_size"),
        ):
            parsed = _coerce_int_value(value)
            if parsed is not None and parsed > 0:
                return int(parsed)
        return 0

    def _dynamic_oom_backoff_factor() -> float:
        generation_cfg = _giotto_generation_cfg()
        for value in (
            generation_cfg.get("oom_backoff_factor"),
            giotto_cfg.get("oom_backoff_factor"),
            settings.get("giotto_oom_backoff_factor"),
            settings.get("oom_backoff_factor"),
        ):
            parsed = _coerce_float_value(value)
            if parsed is not None:
                return min(0.99, max(0.1, float(parsed)))
        return 0.9

    def _backoff_int(value: int, factor: float) -> int:
        value = max(1, int(value or 0))
        if value <= 1:
            return value
        reduced = int(math.floor(float(value) * float(factor)))
        if reduced >= value:
            reduced = value - 1
        return max(1, reduced)

    def _set_dynamic_batching_budget(*, token_budget: int | None = None, max_batch_size: int | None = None) -> None:
        generation_cfg = _giotto_generation_cfg()
        if token_budget is not None and token_budget > 0:
            token_budget = int(token_budget)
            settings["max_tokens_per_batch"] = token_budget
            giotto_cfg["max_tokens_per_batch"] = token_budget
            generation_cfg["max_tokens_per_batch"] = token_budget
        if max_batch_size is not None and max_batch_size > 0:
            max_batch_size = int(max_batch_size)
            settings["dynamic_max_batch_size"] = max_batch_size
            giotto_cfg["dynamic_max_batch_size"] = max_batch_size
            giotto_cfg["max_batch_size"] = max_batch_size
            generation_cfg["max_batch_size"] = max_batch_size

    def _current_eval_batch_size() -> int:
        for key in ("giotto_eval_batch_size", "eval_batch_size", "batch_size"):
            try:
                value = int(settings.get(key) or 0)
            except Exception:
                value = 0
            if value > 0:
                return value
        return 1

    def _set_eval_batch_size(value: int) -> None:
        value = max(1, int(value))
        settings["giotto_eval_batch_size"] = value
        settings["eval_batch_size"] = value
        settings["batch_size"] = value

    def _current_beam_size() -> int:
        try:
            return int(settings.get("num_beams") or settings.get("num_return_sequences") or 1)
        except Exception:
            return 1

    def _set_beam_size(value: int) -> None:
        value = max(1, int(value))
        settings["num_beams"] = value
        settings["num_return_sequences"] = value
        if isinstance(giotto_cfg, dict):
            generation_cfg = giotto_cfg.get("generation")
            if not isinstance(generation_cfg, dict):
                generation_cfg = {}
                giotto_cfg["generation"] = generation_cfg
            generation_cfg["beam_size"] = value

    if giotto_enabled:
        try:
            configured_retries = int(giotto_cfg.get("oom_retries", GiottoSettings.from_model_settings(mc.settings).oom_retries) or 0)
        except Exception:
            configured_retries = 0
        initial_batch = _current_eval_batch_size()
        initial_beams = _current_beam_size()
        batch_retries = int(math.ceil(math.log2(max(1, initial_batch)))) if initial_batch > 1 else 0
        beam_retries = int(math.ceil(math.log2(max(1.0, initial_beams / 2.0)))) if initial_beams > 2 else 0
        max_attempts = max(1, max(configured_retries, batch_retries + beam_retries) + 1)
    else:
        max_attempts = 1

    if giotto_enabled and _dynamic_batching_enabled():
        _set_dynamic_batching_budget(
            token_budget=_current_dynamic_token_budget(),
            max_batch_size=_current_dynamic_max_batch_size(),
        )

    def _predict_with_cuda_scope() -> dict[str, Any]:
        use_persistent_inference = (
            inference_session is not None
            and _truthy(os.environ.get("ARC_PERSISTENT_LORA_INFERENCE", "1"))
            and not cuda_visible_devices
        )
        if use_persistent_inference:
            try:
                print("🧩 Persistent LoRA inference enabled: using resident TTT adapter for AIRV.")
                return inference_session.predict(model_for_run, inf_payload, list(inf_payload.keys()), settings)
            except Exception as exc:
                print(
                    f"Persistent LoRA inference failed for {mc.model_basename}: {exc}. "
                    "Falling back to cold inference_worker path.",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
        if not cuda_visible_devices:
            return predict_distributed(model_for_run, inf_payload, list(inf_payload.keys()), settings)
        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        try:
            return predict_distributed(model_for_run, inf_payload, list(inf_payload.keys()), settings)
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible

    dynamic_parent_oom_count = 0
    for attempt_idx in range(max_attempts):
        try:
            result = _predict_with_cuda_scope()
            if giotto_enabled and dynamic_parent_oom_count > 0:
                token_budget = _current_dynamic_token_budget()
                max_batch_size = _current_dynamic_max_batch_size()
                factor = _dynamic_oom_backoff_factor()
                for augment in _iter_prediction_augments(result):
                    metadata = augment.get("giotto_dynamic_batching")
                    if not isinstance(metadata, dict):
                        metadata = {"enabled": _dynamic_batching_enabled()}
                    metadata["effective_max_tokens_per_batch"] = token_budget
                    metadata["effective_max_batch_size"] = max_batch_size
                    metadata["oom_backoff_factor"] = factor
                    metadata["parent_oom_count"] = int(metadata.get("parent_oom_count", 0) or 0) + dynamic_parent_oom_count
                    metadata["oom_count"] = int(metadata.get("oom_count", 0) or 0) + dynamic_parent_oom_count
                    augment["giotto_dynamic_batching"] = metadata
                    candidate_metadata = augment.get("predecoded_candidate_metadata")
                    if isinstance(candidate_metadata, list):
                        for item in candidate_metadata:
                            if isinstance(item, dict):
                                item["giotto_dynamic_batching"] = dict(metadata)
            _safe_gpu_clear()
            return result
        except Exception as e:
            if not (giotto_enabled and _is_oom_like_error(e) and attempt_idx < max_attempts - 1):
                msg = f"Inference failed for {mc.model_basename}: {e}"
                print(f"🔴 {msg}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                _safe_gpu_clear()
                return {}

            batch_size = _current_eval_batch_size()
            beam_size = _current_beam_size()
            dynamic_token_budget = _current_dynamic_token_budget()
            dynamic_max_batch_size = _current_dynamic_max_batch_size()
            if _dynamic_batching_enabled() and (dynamic_token_budget > 1 or dynamic_max_batch_size > 1):
                factor = _dynamic_oom_backoff_factor()
                token_budget = dynamic_token_budget
                max_batch_size = dynamic_max_batch_size
                next_token_budget = _backoff_int(token_budget, factor) if token_budget > 1 else token_budget
                next_max_batch_size = _backoff_int(max_batch_size, factor) if max_batch_size > 1 else max_batch_size
                if next_token_budget != token_budget or next_max_batch_size != max_batch_size:
                    _set_dynamic_batching_budget(
                        token_budget=next_token_budget,
                        max_batch_size=next_max_batch_size,
                    )
                    print(
                        f"[Giotto] OOM during inference for {mc.model_basename}; "
                        f"retrying with max_tokens_per_batch={next_token_budget or 'unset'} "
                        f"and max_batch_size={next_max_batch_size or 'unset'} "
                        f"(backoff_factor={factor:.3g}).",
                        file=sys.stderr,
                        flush=True,
                    )
                    dynamic_parent_oom_count += 1
                else:
                    msg = f"Inference failed for {mc.model_basename}: {e}"
                    print(f"🔴 {msg}", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    _safe_gpu_clear()
                    return {}
            elif batch_size > 1:
                next_batch = max(1, batch_size // 2)
                _set_eval_batch_size(next_batch)
                print(
                    f"[Giotto] OOM during inference for {mc.model_basename}; "
                    f"retrying with eval_batch_size={next_batch}.",
                    file=sys.stderr,
                    flush=True,
                )
            elif beam_size > 2:
                next_beams = max(2, beam_size // 2)
                _set_beam_size(next_beams)
                print(
                    f"[Giotto] OOM during inference for {mc.model_basename}; "
                    f"retrying with beam_size={next_beams}.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                msg = f"Inference failed for {mc.model_basename}: {e}"
                print(f"🔴 {msg}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                _safe_gpu_clear()
                return {}
            _safe_gpu_clear()
    _safe_gpu_clear()
    return {}


def _postprocess_and_aggregate(
    raw_pred: dict[str, Any],
    mc: ModelContext,
    state,
    model_idx: int,
    run_num: int,
    averaged_mode: bool = False,
) -> dict[str, int]:
    ctx = PostprocessContext(
        model_basename=mc.model_basename,
        model_settings=mc.settings,
        per_run_store=state.per_run_predictions,
        per_model_store=state.per_model_predictions,
        aggregated_store=state.aggregated_predictions,
        task_postprocess_debug=state.task_postprocess_debug,
        model_idx=model_idx,
        run_idx=run_num,
        enable_self_ensemble=mc.ensemble["enable_self_ensemble"],
        enable_model_ensemble=False,
        averaged_mode=averaged_mode,
    )
    run_delta, _, _ = postprocess_predictions(raw_pred, state.counters, ctx)
    # Rebuild global aggregation explicitly after each run
    state.aggregated_predictions = _rebuild_aggregated_predictions(
        state.per_model_predictions,
        state.model_ensemble_flags,
        model_idx,
        list(state.aggregated_predictions.keys()),
    )
    return run_delta


def _score_and_log(
    runtime,
    mc: ModelContext,
    tasks,
    state,
    run_logger,
    run_num: int,
    run_stats: dict[str, Any],
    *,
    skip_visuals: bool,
) -> None:
    print(f"\n📊 Scoring progress after Run {run_num + 1} …")
    run_aug_meta = {
        "total_model_outputs": state.counters["total_raw"],
        "unparseable_outputs": state.counters["total_raw"] - state.counters["total_parsed"],
        "run_info": f"Model {mc.model_basename}, Run {run_num + 1}/{mc.self_ensemble_runs}",
    }
    scoring_keys = _attempted_task_keys_for_scoring(state.aggregated_predictions, tasks.loaded_keys)
    def attach_coverage(scoring_result: dict[str, Any]) -> None:
        scoring_result["task_coverage"] = _build_task_coverage_details(
            tasks.loaded_keys,
            state.aggregated_predictions,
            state.task_postprocess_debug,
            scoring_result,
        )

    effective_skip_visuals = skip_visuals or not _intermediate_scoring_visuals_enabled()
    if effective_skip_visuals:
        print("🖼️ Intermediate scoring visuals disabled; skipping PNG/HTML report generation for this progress pass.")

    inter = score_if_solutions_available(
        config.SUBMISSION_PATH,
        config.DATA_PATH,
        scoring_keys,
        run_aug_meta,
        run_logger.run_data,
        state.aggregated_predictions,
        scoring_result_callback=attach_coverage,
        skip_visuals=effective_skip_visuals,
    )
    if not inter:
        print("📝 No scoring available")
        return

    overall = inter.get("overall_stats", {})
    task_results = inter.get("task_results", [])
    overall_score = overall.get("overall_top2_score", 0.0)
    solved = sum(1 for t in task_results if t.get("task_score", 0) > 0)
    total_tasks = overall.get("total_tasks", len(tasks.loaded_keys))
    score_delta = overall_score - state.last_score
    solved_delta = solved - state.last_solved
    solved_pct = (solved / total_tasks * 100) if total_tasks else 0.0

    print(
        "🎯 Current Score: "
        f"{overall_score:.3f} ({score_delta:+.3f}) | "
        f"Solved: {solved}/{total_tasks} ({solved_delta:+d}) ({solved_pct:.1f}%)"
    )

    run_errors = state.error_tracker["current_run_errors"].copy()
    state.error_tracker["current_run_errors"].clear()
    state.progress_log.append(
        {
            "checkpoint": f"Model {mc.model_basename} Run {run_num + 1}",
            "score": overall_score,
            "score_delta": score_delta,
            "solved": solved,
            "solved_delta": solved_delta,
            "total": total_tasks,
            "active_remaining": len(tasks.active_keys),
            "time_elapsed": time.time() - runtime.start_time,
            "errors": run_errors,
            "has_errors": len(run_errors) > 0,
        }
    )
    state.last_score, state.last_solved = overall_score, solved

    # Update run_stats for the logger
    run_stats["score"] = overall_score
    run_stats["solved_tasks"] = solved
    run_stats["total_tasks"] = total_tasks


def _filter_active_tasks(
    state,
    active_task_keys: list[str],
    current_model_settings: dict,
) -> tuple[list[str], dict[str, Any]]:
    inference_cfg = current_model_settings.get("inference", {}) if isinstance(current_model_settings, dict) else {}
    if isinstance(inference_cfg, dict) and not _truthy(inference_cfg.get("confidence_filter_enabled", True)):
        print("Confidence filtering disabled for this model; preserving the full task set for later ensemble models.")
        return list(active_task_keys), {}
    print("🔍 Applying confidence-based filtering…")
    active_task_keys, filt = apply_confidence_filter(
        state.aggregated_predictions,
        active_task_keys,
        current_model_settings,
        config.DATA_PATH,
    )
    print(f"Active tasks remaining: {len(active_task_keys)}")
    return active_task_keys, (filt or {})


# -----------------------------------------------------------------------------
# Pretraining hook extracted intact to a helper to reduce core function size
# -----------------------------------------------------------------------------

def _maybe_run_pretraining_hook(runtime, mc: ModelContext, state) -> str:
    """Run optional pretraining before TTT/inference phases."""
    training_cfg = mc.settings.get("training") if isinstance(mc.settings, dict) else {}
    if not _pretraining_requested(training_cfg):
        return mc.model_path
    if config.USE_FLAX:
        print("⚠️ Pretraining skipped: TPU/Flax path not supported by GPU trainer.")
        return mc.model_path

    explicit_steps = _resolve_pretraining_steps(training_cfg or {})
    record_limit = _resolve_pretraining_record_limit(training_cfg or {}, explicit_steps)
    loader_limit = None if record_limit == -1 else record_limit
    if record_limit == 0:
        print("ℹ️ Pretraining skipped: pretraining record limit set to 0.")
        return mc.model_path

    seed = _resolve_pretraining_seed(training_cfg or {})
    rng = random.Random(seed) if seed is not None else random.Random()
    verbose = getattr(config, "VERBOSE_LOGGING", False) or _truthy(os.environ.get("PRETRAINING_VERBOSE"))

    try:
        records, meta = load_pretraining_records(
            training_cfg or {},
            limit=loader_limit,
            rng=rng,
            verbose=verbose,
        )
    except PretrainingLoadError as exc:
        message = str(exc).strip()
        if message and message != "Config does not specify a pretraining source.":
            print(f"⚠️ Pretraining skipped: {message}")
        return mc.model_path

    if not records:
        print("⚠️ Pretraining skipped: no records available after sampling.")
        return mc.model_path

    refine_cfg = (training_cfg or {}).get("refine") or {}
    refine_mode = str(refine_cfg.get("mode") or "").strip().lower()
    if refine_cfg.get("enabled") and refine_mode in {"span_corruption", "span-corruption", "scr"}:
        train_prob = float(refine_cfg.get("train_prob", 1.0) or 0.0)
        train_prob = min(max(train_prob, 0.0), 1.0)
        if train_prob > 0.0:
            records = _apply_refine_training_span_corruption(
                records,
                refine_cfg,
                rng=rng,
                train_prob=train_prob,
                model_path=mc.model_path,
                log_summary=False,
            )

    try:
        dataset = _build_pretraining_dataset(
            records,
            include_grid_features=_grid_feature_targets_enabled(mc),
        )
    except PretrainingLoadError as exc:
        print(f"⚠️ Pretraining skipped: {exc}")
        return mc.model_path

    general_prefix = getattr(mc, "prompt_general_prefix", "")
    refine_prefix = getattr(mc, "prompt_refine_prefix", general_prefix)
    if general_prefix or refine_prefix:
        try:
            def _apply_prompt_prefixes(example):
                prompt_text = ensure_general_prompt_prefix(example.get("prompt"), general_prefix, refine_prefix)
                if looks_like_refine_prompt(prompt_text):
                    prompt_text = ensure_refine_prompt_prefix(prompt_text, general_prefix, refine_prefix)
                example["prompt"] = prompt_text
                return example

            dataset = dataset.map(_apply_prompt_prefixes)
        except Exception as map_err:
            print(f"⚠️ Pretraining prefix map failed: {map_err}")

    dataset_len = len(dataset)
    if dataset_len == 0:
        print("⚠️ Pretraining skipped: dataset empty after normalization.")
        return mc.model_path

    meta = dict(meta)
    meta["records_loaded"] = dataset_len

    print("\n=== Pretraining Phase ===")
    source_label = meta.get("source", "unknown source")
    limit_display: str | int = "auto"
    if record_limit == -1:
        limit_display = "unlimited"
    elif record_limit is not None:
        limit_display = record_limit

    print(
        f"Preparing {dataset_len} record(s) from {source_label} "
        f"(limit={limit_display})"
    )
    files_detail = meta.get("files_detail") or []
    if files_detail:
        print(f"  • Files used: {len(files_detail)}")
        max_lines = 5
        for entry in files_detail[:max_lines]:
            file_path = entry.get("path", "")
            display = Path(file_path).name if file_path else str(file_path)
            try:
                count = int(entry.get("records", 0))
            except Exception:
                count = entry.get("records")
            print(f"     - {display}: {count} record(s)")
        remaining = len(files_detail) - max_lines
        if remaining > 0:
            print(f"     - … {remaining} more file(s)")
    elif meta.get("files_used"):
        print(f"  • Files used: {len(meta['files_used'])}")
    if meta.get("records_generated") and meta["records_generated"] != dataset_len:
        print(f"  • Sampled {dataset_len} of {meta['records_generated']} available records")

    args = _build_train_args(
        mc,
        seed=seed if seed is not None else int(time.time() * 1000) % 100000,
        enable_tf=mc.get("enable_token_filtering", "general", True),
        phase="pretraining",
    )
    args["pretraining"] = True
    args["pretraining_metadata"] = meta
    if hasattr(runtime.run_logger, "run_id"):
        args["run_id"] = runtime.run_logger.run_id
    args["pretraining_records"] = dataset_len
    objective_name = args.get("pretraining_objective")
    if objective_name:
        print(f"  • Objective: {str(objective_name).upper()}")
        settings_blob = args.get("pretraining_objective_settings")
        if settings_blob:
            try:
                settings_dict = json.loads(settings_blob) if isinstance(settings_blob, str) else settings_blob
            except Exception:
                settings_dict = None
            if isinstance(settings_dict, dict):
                mix_cfg = settings_dict.get("mixture") if "mixture" in settings_dict else settings_dict
                if isinstance(mix_cfg, dict):
                    mix_parts: list[str] = []
                    for key, cfg in mix_cfg.items():
                        name = str(key).upper()
                        weight = cfg.get("weight")
                        if name in {"R", "X"}:
                            mix_parts.append(
                                f"{name}:{weight} (noise={cfg.get('noise_density')}, span={cfg.get('mean_span_length')})"
                            )
                        elif name == "S":
                            mix_parts.append(
                                f"{name}:{weight} (prefix=[{cfg.get('min_prefix_ratio')}, {cfg.get('max_prefix_ratio')}])"
                            )
                        else:
                            mix_parts.append(f"{name}:{weight}")
                    if mix_parts:
                        print(f"  • Objective mix: {', '.join(mix_parts)}")

    steps_applied = _apply_pretraining_step_budget(args, dataset_len, explicit_steps)
    save_default = mc.get("save_steps", "training", None)
    save_steps = _determine_save_steps(dataset_len, args, save_default)
    args.update({"save_strategy": "steps", "save_steps": save_steps})
    if steps_applied == "unlimited":
        print(f"  • Step budget: unlimited (manual stop required, save every {save_steps} step(s))")
    else:
        print(f"  • Step budget: {steps_applied} step(s) (save every {save_steps} step(s))")

    pretrained_root_setting = (
        (training_cfg or {}).get("pretraining_root")
        or os.environ.get("ARC_PRETRAINED_DIR")
        or "model_pretrained"
    )
    pretrained_root = Path(pretrained_root_setting).expanduser()
    pretrained_root.mkdir(parents=True, exist_ok=True)
    target_dir = _resolve_pretrained_output_dir(pretrained_root, mc.model_basename, training_cfg or {}).resolve()
    force_overwrite = _truthy(
        (training_cfg or {}).get("pretraining_force_overwrite")
        or os.environ.get("PRETRAINING_FORCE_OVERWRITE")
    )
    if not force_overwrite and _directory_has_model_weights(str(target_dir)):
        target_dir_str = str(target_dir)
        print(f"✅ Pretraining checkpoint already exists; reusing {target_dir_str}")
        config.MODEL_SETTINGS.setdefault(target_dir_str, mc.settings)
        config.MODEL_PATHS[mc.model_idx] = target_dir_str
        if state.model_paths_for_tracking:
            state.model_paths_for_tracking[-1] = target_dir_str
        if _truthy(os.environ.get("ARC_PRETRAIN_ONLY")) or _truthy(os.environ.get("ARC_EXIT_AFTER_PRETRAINING")):
            runtime.pretraining_exit_requested = True
            print("🛑 Pretraining-only mode enabled; skipping downstream TTT/inference.")
        return target_dir_str
    target_dir.mkdir(parents=True, exist_ok=True)
    target_dir_str = str(target_dir)
    args["metrics_output"] = os.path.join(target_dir_str, "pretraining_metrics.json")
    print(f"  • Output directory: {target_dir_str}")

    source_model_path = mc.model_path
    metrics = None
    try:
        metrics = train_distributed(source_model_path, dataset, target_dir_str, args)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"❌ Pretraining failed for {mc.model_basename}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        if (training_cfg or {}).get("require_pretraining_success"):
            raise RuntimeError(f"Required pretraining failed for {mc.model_basename}") from exc
        return mc.model_path
    finally:
        _safe_gpu_clear()

    if metrics:
        print(f"  • Training metrics: {metrics}")
    print(f"✅ Pretraining complete. Using {target_dir_str} for subsequent phases.")

    if runtime.session_logger is not None:
        runtime.session_logger.log_custom_event(
            "pretraining",
            f"Pretrained {mc.model_basename}",
            {
                "records": dataset_len,
                "source": source_label,
                "output_dir": target_dir_str,
                "steps": steps_applied,
            },
        )

    new_model_path = target_dir_str
    config.MODEL_SETTINGS.setdefault(new_model_path, mc.settings)
    config.MODEL_PATHS[mc.model_idx] = new_model_path
    if state.model_paths_for_tracking:
        state.model_paths_for_tracking[-1] = new_model_path
    try:
        runtime.run_logger.data["models"][mc.model_idx]["model_path"] = new_model_path
        runtime.run_logger.data["models"][mc.model_idx]["model_basename"] = clean_model_basename(new_model_path)
        runtime.run_logger._save()
    except Exception:
        pass

    mc.model_path = new_model_path
    if _truthy(os.environ.get("ARC_PRETRAIN_ONLY")) or _truthy(os.environ.get("ARC_EXIT_AFTER_PRETRAINING")):
        runtime.pretraining_exit_requested = True
        print("🛑 Pretraining-only mode enabled; skipping downstream TTT/inference.")
    return new_model_path


# -----------------------------------------------------------------------------
# Main orchestration refactor
# -----------------------------------------------------------------------------

def _process_single_model(  # noqa: PLR0912, PLR0915 - parity with original control flow
    runtime,
    tasks,
    state,
    model_idx: int,
    model_path_current: str,
) -> None:
    """Refactored single-model processing pipeline.

    High-level flow:
      1) Create ModelContext + banner
      2) (Optional) pretraining hook
      3) Choose execution mode:
           a) Model-averaging mode (TTT → average → single inference)
           b) Standard mode (TTT + Inference per run)
      4) After runs: per-model scoring summary + scaling finalize
      5) Persist state last_score/solved and active tasks
    """
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    scaling_collector = runtime.scaling_collector
    repo_state = runtime.repo_state
    device_summary = runtime.device_summary
    world_size = runtime.world_size
    start_time = runtime.start_time
    model_deadline = getattr(runtime, "current_model_deadline", None)

    per_run_predictions = state.per_run_predictions
    per_model_predictions = state.per_model_predictions
    model_paths_for_tracking = state.model_paths_for_tracking
    counters = state.counters
    global_aug_stats = state.global_aug_stats
    global_filter_stats = state.global_filter_stats

    active_task_keys = tasks.active_keys
    all_task_data = tasks.all_task_data
    all_task_keys_for_submission = tasks.submission_keys
    all_task_keys_loaded = tasks.loaded_keys

    total_models = len(config.MODEL_PATHS)

    current_model_settings = config.MODEL_SETTINGS.get(model_path_current, {})
    setting_getter = _model_getter(current_model_settings, model_path_current)

    model_basename = clean_model_basename(model_path_current)
    logged_model_idx = run_logger.log_model_start(model_path_current, current_model_settings)
    session_logger.log_model_usage(model_basename, current_model_settings)

    prompt_general_prefix, prompt_refine_prefix = _get_prompt_prefixes_for_model(model_path_current)

    prompt_format = str(setting_getter("prompt_format", "general", "legacy") or "legacy").lower()

    mc = ModelContext(
        model_idx=model_idx,
        model_path=model_path_current,
        model_basename=model_basename,
        settings=current_model_settings,
        get=setting_getter,
        is_causal=(setting_getter("model_type", "general", "seq2seq") == "causal_lm"),
        is_coda=bool(
            setting_getter("coda_enabled", "general", False)
            or str(setting_getter("generation_mode", "inference", "") or "").strip().lower() == "diffusion"
        ),
        ttt_enabled=setting_getter("ttt_enabled", "general", True) and config.GLOBAL_TTT_ENABLED,
        airv_enabled=setting_getter("airv_enabled", "general", True),
        self_ensemble_runs=int(setting_getter("self_ensemble_count", "training", 1) or 1),
        task_group_size=setting_getter("task_group_size", "training", None),
        group_itemized_test_items=bool(setting_getter("group_itemized_test_items", "training", False)),
        model_averaging=bool(setting_getter("model_averaging", "training", False)),
        ensemble=get_ensemble_settings(model_path_current),
        scaling_enabled_for_model=bool(
            config.SCALING_ENABLED or (
                (get_scaling_settings(model_path_current) or {}).get("enabled_default", False)
            )
        ),
        prompt_general_prefix=prompt_general_prefix,
        prompt_refine_prefix=prompt_refine_prefix,
        prompt_format=prompt_format,
        power_sampling_cfg=_normalize_power_sampling_config(current_model_settings),
    )

    print(
        "🔍 Debug: "
        f"model_scaling_enabled={mc.scaling_enabled_for_model}, SCALING_ENABLED={config.SCALING_ENABLED}, "
        f"scaling_settings={get_scaling_settings(model_path_current)}"
    )
    print(f"🔍 Debug: scaling_collector is {'None' if scaling_collector is None else 'initialized'}")

    _summarize_model_context(model_idx, total_models, mc)

    model_paths_for_tracking.append(mc.model_path)
    per_run_predictions[model_idx] = {}
    per_model_predictions[model_idx] = {k: [] for k in all_task_keys_for_submission}

    ttft_phase_context: PhaseContext | None = None
    last_ttt_items_for_scaling: list[Any] | None = None
    last_ttft_train_metrics: dict[str, Any] | None = None
    ood_panel_info: dict[str, Any] | None = None
    if mc.scaling_enabled_for_model and scaling_collector is not None:
        try:
            ttft_phase_context = PhaseContext(
                run_logger.run_id,
                "ttft_airv",
                {
                    "model_name": mc.model_basename,
                    "scaling_enabled": True,
                },
                time_start=time.time(),
            )
            scaling_collector.start_phase(ttft_phase_context)
        except Exception as exc:
            print(f"⚠️ Scaling phase start failed: {exc}")
            ttft_phase_context = None
        try:
            ood_cfg = (get_scaling_settings(mc.model_path) or {}).get("ood_panel", {})
            if ood_cfg.get("enabled"):
                ood_panel_info = load_ood_panel(ood_cfg)
        except Exception as exc:
            print(f"⚠️ OOD panel load failed: {exc}")

    # ---- Pretraining hook (parity) ----
    mc.model_path = _maybe_run_pretraining_hook(runtime, mc, state)
    if runtime.pretraining_exit_requested:
        return

    # ---- Optional task grouping ----
    model_task_groups, _grouping_total = _prepare_task_groups(
        active_task_keys,
        mc.task_group_size,
        group_itemized_test_items=mc.group_itemized_test_items,
    )
    giotto_mode_enabled = is_giotto_enabled(current_model_settings)

    # ---- Execution modes ----
    if giotto_mode_enabled:
        active_task_keys = _run_giotto_mode(
            runtime,
            tasks,
            state,
            mc,
            model_idx=model_idx,
            logged_model_idx=logged_model_idx,
            current_model_settings=current_model_settings,
            active_task_keys=active_task_keys,
        )
    elif (
        mc.model_averaging
        and mc.ttt_enabled
        and mc.self_ensemble_runs > 1
        and not mc.model_basename.startswith("local-dummy")
    ):
        # Model-averaging path: N TTT iterations → (optional) average → single inference
        print(f"\n🔄 Model Averaging Mode: {mc.self_ensemble_runs} TTT iterations then single inference")
        ensemble_paths = get_model_ensemble_paths(config.RELOAD_PATH, mc.self_ensemble_runs)
        successful_paths: list[str] = []

        print(f"\n=== TTT Training Phase ({mc.self_ensemble_runs} iterations) ===")
        for run_num in range(mc.self_ensemble_runs):
            if _time_limit_reached(start_time, model_deadline=model_deadline):
                _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"before {mc.model_basename} averaging run {run_num + 1} stop",
                )
                print(f"Time limit during TTT run {run_num + 1}. Stopping.", file=sys.stderr)
                break
            if model_task_groups and run_num < len(model_task_groups):
                cur_run_keys = model_task_groups[run_num]
            else:
                cur_run_keys = active_task_keys
            run_output_path = ensemble_paths[run_num]
            print(
                "\n--- TTT Run "
                f"{run_num + 1}/{mc.self_ensemble_runs} "
                f"({len(cur_run_keys)} tasks) -> {run_output_path} ---"
            )

            # Build datasets
            ttt_items, _, ds_stats = _make_ttt_and_infer_datasets(
                mc,
                all_task_data,
                cur_run_keys,
                airv_enabled_for_run=mc.airv_enabled,
            )
            update_augmentation_stats(global_aug_stats, ds_stats)
            self_ttt_seed_pool = list(ttt_items or [])
            ttt_items = _maybe_apply_refine_training_to_ttt(ttt_items, mc.model_path)
            if ttt_items:
                last_ttt_items_for_scaling = ttt_items
            train_ds = _prep_ttt_dataset(
                ttt_items,
                include_grid_features=_grid_feature_targets_enabled(mc),
            )

            success = False
            ttt_source_model_path = mc.model_path
            self_ttt_before_path = f"{run_output_path}_self_ttt_before"
            if _self_ttt_stage_enabled(_get_self_ttt_cfg(mc), "before"):
                before_ok, before_model_path, _before_info = _run_self_ttt_stage(
                    mc,
                    runtime,
                    run_logger,
                    run_num,
                    stage="before",
                    source_model_path=ttt_source_model_path,
                    desired_output_path=self_ttt_before_path,
                    all_task_data=all_task_data,
                    cur_run_keys=cur_run_keys,
                    existing_ttt_items=self_ttt_seed_pool,
                )
                if before_ok:
                    ttt_source_model_path = before_model_path
            if train_ds:
                args = _build_train_args(
                    mc,
                    seed=int(time.time() * 1000) % 100000 + run_num,
                    enable_tf=mc.get("enable_token_filtering", "general", True),
                    phase="ttt",
                )
                _apply_train_until_early_stop_budget(args, len(train_ds), mc)
                _configure_ttt_checkpoint_args(
                    args,
                    len(train_ds),
                    mc,
                    context="TTT ensemble",
                    fallback_save_steps=mc.get("save_steps", "training", None),
                )
                if hasattr(run_logger, "run_id"):
                    args["run_id"] = run_logger.run_id
                try:
                    model_budget_seconds = _runtime_budget_seconds(start_time, model_deadline=model_deadline)
                    if model_budget_seconds is not None:
                        args["runtime_budget_seconds"] = model_budget_seconds
                    metrics = train_distributed(ttt_source_model_path, train_ds, run_output_path, args)
                    if metrics:
                        last_ttft_train_metrics = metrics
                    saved = _directory_has_model_weights(run_output_path)
                    if saved:
                        print(f" ✅ TTT ensemble {run_num + 1} completed successfully")
                        success = True
                    else:
                        contents = os.listdir(run_output_path) if os.path.exists(run_output_path) else []
                        print(f" ❌ TTT ensemble {run_num + 1} failed (no model file). Files: {contents}")
                except Exception as e:
                    print(f" ❌ TTT run error: {e}", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                finally:
                    _safe_gpu_clear()

            final_model_path = run_output_path if success else ttt_source_model_path
            if _self_ttt_stage_enabled(_get_self_ttt_cfg(mc), "after"):
                after_ok, after_model_path, _after_info = _run_self_ttt_stage(
                    mc,
                    runtime,
                    run_logger,
                    run_num,
                    stage="after",
                    source_model_path=final_model_path,
                    desired_output_path=run_output_path,
                    all_task_data=all_task_data,
                    cur_run_keys=cur_run_keys,
                    existing_ttt_items=self_ttt_seed_pool,
                )
                if after_ok:
                    final_model_path = after_model_path
            successful_paths.append(final_model_path)

        # Average paths if applicable
        if len(successful_paths) >= 2:
            print(f"\n=== Averaging {len(successful_paths)} models ===")
            _safe_gpu_clear()
            averaged_path = f"{config.RELOAD_PATH}_averaged"
            if validate_models_for_averaging(successful_paths):
                ok = average_model_weights(successful_paths, averaged_path, device="cpu")
                model_for_infer = averaged_path if ok else successful_paths[0]
                if ok:
                    print(f"✅ Averaging successful -> {averaged_path}")
                    cleanup_ensemble_models(successful_paths, keep_averaged=True)
                else:
                    print("❌ Averaging failed. Using first successful model.")
            else:
                print("❌ Model validation failed. Using first successful model.")
                model_for_infer = successful_paths[0]
        elif len(successful_paths) == 1:
            print(f"⚠️ Only one successful TTT model. Using it directly: {successful_paths[0]}")
            model_for_infer = successful_paths[0]
        else:
            print(f"❌ No successful TTT models. Using original: {mc.model_path}")
            model_for_infer = mc.model_path

        # Single inference pass with averaged/best model
        data_for_keys = {k: all_task_data[k] for k in active_task_keys if k in all_task_data}
        target_inf = mc.get("target_total_inference_items", "inference", 0)
        max_in, max_tg = mc.get("max_input_length", "general", 2048), mc.get("max_target_length", "general", 512)
        enable_tf = mc.get("enable_token_filtering", "general", True)
        _, inf_data, ds_stats = make_datasets(
            data_for_keys,
            list(data_for_keys.keys()),
            0,
            target_inf,
            max_in,
            max_tg,
            mc.model_path,
            airv_enabled_for_model=mc.airv_enabled,
            enable_token_filtering=enable_tf,
        )
        update_augmentation_stats(global_aug_stats, ds_stats)
        inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get("tasks")}
        run_stats = {
            "start_time": time.time(),
            "ttt_items": len(successful_paths),
            "inference_items": sum(len(v.get("tasks", [])) for v in inf_payload.values()) if inf_payload else 0,
            "active_tasks_before": len(active_task_keys),
            "raw_outputs": 0,
            "parsed_outputs": 0,
            "valid_outputs": 0,
        }
        if inf_payload:
            print("Running inference on averaged/best model…")
            raw_pred = _infer_for_payload(
                model_for_infer,
                inf_payload,
                mc,
                runtime_budget_seconds=_runtime_budget_seconds(start_time, model_deadline=model_deadline),
            )
            run_delta = _postprocess_and_aggregate(raw_pred, mc, state, model_idx, 0, averaged_mode=True)
            run_stats.update(run_delta)
            _persist_submission_snapshot(
                state,
                all_task_keys_for_submission,
                reason=f"{mc.model_basename} averaging inference complete",
            )
            active_task_keys, filt = _filter_active_tasks(state, active_task_keys, current_model_settings)
            if filt:
                global_filter_stats.update({
                    "total_filtering_calls": global_filter_stats["total_filtering_calls"] + 1,
                    "total_tasks_filtered": filt.get("filtered_total", 0),
                    "total_correct_filtered": filt.get("filtered_correct", 0),
                    "total_remaining_tasks": filt.get("remaining_total", 0),
                    "total_correct_remaining": filt.get("remaining_correct", 0),
                })
                global_filter_stats["filtering_history"].append({
                    "model": mc.model_basename,
                    "run": 1,
                    "stage": "model_averaging",
                    "filtered_correct": filt.get("filtered_correct", 0),
                    "filtered_total": filt.get("filtered_total", 0),
                    "remaining_correct": filt.get("remaining_correct", 0),
                    "remaining_total": filt.get("remaining_total", 0),
                    "current_threshold": filt.get("current_threshold"),
                    "optimal_threshold": filt.get("optimal_threshold"),
                })
            run_logger.log_model_run(logged_model_idx, 0, run_stats)
        else:
            print("No active tasks for inference.")
        run_logger.log_model_end(logged_model_idx)

    else:
        # Standard multi-run path
        print(f"\n📝 Standard Mode: {mc.self_ensemble_runs} combined TTT+Inference run(s)")
        # Build run schedule if grouped
        repeat_groups_per_self_ensemble = bool(
            mc.get("grouped_self_ensemble_per_group", "training", False)
        )
        schedule = _prepare_task_group_schedule(
            model_task_groups,
            mc.self_ensemble_runs,
            repeat_groups_per_self_ensemble=repeat_groups_per_self_ensemble,
        )
        if model_task_groups and repeat_groups_per_self_ensemble and mc.self_ensemble_runs > 1:
            print(
                " Grouped self-ensemble: repeating each task group "
                f"{mc.self_ensemble_runs} time(s); planned grouped runs={len(schedule)}"
            )

        planned_runs = len(schedule)
        zero_shot_logged = False
        airv_only_logged = False
        ttft_only_logged = False
        use_distinct_runs = bool(mc.ensemble.get("use_distinct_ensemble_items", False)) and mc.self_ensemble_runs > 1

        run_plans: list[tuple[list[str], bool]] = []
        for s_idx, selector in enumerate(schedule):
            run_num = s_idx
            base_airv = mc.get("airv_enabled", "general", True)
            iterative_mode = mc.ensemble.get("iterative_ensemble_mode", False)
            airv_last_only = mc.ensemble.get("airv_last_cycle_only", False) if iterative_mode else False
            airv_enabled_run = (
                (run_num == planned_runs - 1 and base_airv)
                if airv_last_only
                else base_airv
            )
            cur_run_keys = model_task_groups[selector] if model_task_groups else active_task_keys
            run_plans.append((list(cur_run_keys), bool(airv_enabled_run)))

        precomputed_distinct_runs = None
        if use_distinct_runs:
            precomputed_distinct_runs = _prepare_distinct_ensemble_run_payloads(mc, all_task_data, run_plans)

        persistent_lora_ok, persistent_lora_reason = _should_use_persistent_lora_ttt(mc)
        parallel_lora_ok, parallel_lora_reason, parallel_lora_devices = _should_use_parallel_persistent_lora_ttt(
            mc,
            model_task_groups=model_task_groups,
            run_plans=run_plans,
            persistent_lora_ok=persistent_lora_ok,
            persistent_lora_reason=persistent_lora_reason,
            use_distinct_runs=use_distinct_runs,
        )
        if parallel_lora_ok:
            active_task_keys, parallel_metrics, parallel_ttt_items = _run_parallel_persistent_lora_grouped_runs(
                runtime,
                tasks,
                state,
                mc,
                model_idx=model_idx,
                logged_model_idx=logged_model_idx,
                current_model_settings=current_model_settings,
                active_task_keys=active_task_keys,
                run_plans=run_plans,
                worker_devices=parallel_lora_devices,
            )
            if parallel_metrics:
                last_ttft_train_metrics = parallel_metrics
            if parallel_ttt_items:
                last_ttt_items_for_scaling = parallel_ttt_items
            run_plans = []
        elif _truthy(os.environ.get("ARC_VERBOSE_PARALLEL_PERSISTENT_LORA_TTT")):
            print(f"Parallel persistent LoRA TTT not used: {parallel_lora_reason}")

        persistent_lora_ttt_session: PersistentLoraTrainingSession | None = None
        if run_plans and persistent_lora_ok:
            persistent_lora_ttt_session = PersistentLoraTrainingSession()
            print(f"🧩 Persistent LoRA TTT enabled: {persistent_lora_reason}")
        elif run_plans and _truthy(os.environ.get("ARC_VERBOSE_PERSISTENT_LORA_TTT")):
            print(f"Persistent LoRA TTT not used: {persistent_lora_reason}")

        for s_idx, (cur_run_keys, airv_enabled_run) in enumerate(run_plans):
            run_num = s_idx
            if _time_limit_reached(start_time, model_deadline=model_deadline):
                _persist_submission_snapshot(
                    state,
                    all_task_keys_for_submission,
                    reason=f"before {mc.model_basename} run {run_num + 1} stop",
                )
                print(f"Time limit during run {run_num + 1} for {mc.model_basename}. Stopping.", file=sys.stderr)
                break

            run_start = time.time()
            per_run_predictions[model_idx][run_num] = {k: [] for k in all_task_keys_for_submission}
            if not cur_run_keys:
                print("No active tasks. Skipping.", file=sys.stderr)
                break

            use_notebook_runner, configured_notebook_runner = _resolve_notebook_runner_settings(mc)
            skip_upfront_datasets = use_notebook_runner and not mc.model_basename.startswith("local-dummy")

            # Datasets
            if precomputed_distinct_runs is not None and run_num < len(precomputed_distinct_runs):
                ttt_items, inf_data, ds_stats = precomputed_distinct_runs[run_num]
            elif skip_upfront_datasets:
                print(
                    "📓 Notebook runner: skipping upfront TTT/inference dataset generation "
                    "(legacy worker builds training data in-memory)."
                )
                ttt_items, inf_data, ds_stats = [], {}, {"skipped": "notebook_runner"}
            else:
                ttt_items, inf_data, ds_stats = _make_ttt_and_infer_datasets(
                    mc,
                    all_task_data,
                    cur_run_keys,
                    airv_enabled_for_run=airv_enabled_run,
                )
            update_augmentation_stats(global_aug_stats, ds_stats)
            self_ttt_seed_pool = list(ttt_items or [])
            ttt_items = _maybe_apply_refine_training_to_ttt(ttt_items, mc.model_path)
            if ttt_items:
                last_ttt_items_for_scaling = ttt_items

            run_stats = {
                "start_time": run_start,
                "ttt_items": len(ttt_items or []),
                "inference_items": sum(len(v.get("tasks", [])) for v in inf_data.values()),
                "active_tasks_before": len(cur_run_keys),
                "raw_outputs": 0,
                "parsed_outputs": 0,
                "valid_outputs": 0,
            }

            # Iterative ensemble support: choose start model
            iterative_ens = mc.ensemble.get("iterative_ensemble_mode", False)
            reuse_finetuned_between_groups = bool(mc.ensemble.get("reuse_finetuned_base_between_groups", True))

            def _prepare_fresh_group_reload_dir(start_model_path: str) -> None:
                if os.path.exists(config.RELOAD_PATH):
                    print(f"🔧 Resetting fine-tuned directory before run {run_num + 1}: {config.RELOAD_PATH}")
                    cleanup_directories([config.RELOAD_PATH])
                os.makedirs(config.RELOAD_PATH, exist_ok=True)
                with open(os.path.join(config.RELOAD_PATH, "BASE_MODEL_SOURCE.txt"), "w") as fh:
                    fh.write(f"run={run_num + 1}\nbase_model_path={start_model_path}\n")

            if use_notebook_runner:
                # The notebook-faithful runner fine-tunes in memory and does not persist a reloadable checkpoint.
                # Reusing RELOAD_PATH here can accidentally pick up stale adapters from a different model family.
                start_model = mc.model_path
            elif mc.task_group_size and mc.task_group_size > 0 and not reuse_finetuned_between_groups:
                start_model = mc.model_path
                _prepare_fresh_group_reload_dir(start_model)
                print(f"🔄 Resetting to ORIGINAL base for grouped run {run_num + 1}: {start_model}")
            elif iterative_ens and mc.task_group_size and mc.task_group_size > 0:
                # Alternate between base and fine-tuned
                if not hasattr(_process_single_model, "_alt_state"):
                    _process_single_model._alt_state = {"next_use_original": True}  # type: ignore[attr-defined]
                alt = _process_single_model._alt_state  # type: ignore[attr-defined]
                if alt["next_use_original"] or not os.path.exists(config.RELOAD_PATH):
                    start_model = mc.model_path
                    alt["next_use_original"] = False
                    _prepare_fresh_group_reload_dir(start_model)
                else:
                    start_model = config.RELOAD_PATH
                    alt["next_use_original"] = True
                    print(f"🔁 Using FINE-TUNED base for run {run_num + 1}: {start_model}")
            else:
                start_model = (
                    mc.model_path
                    if run_num == 0
                    else (config.RELOAD_PATH if os.path.exists(config.RELOAD_PATH) else mc.model_path)
                )

            model_for_run = start_model

            # Scaling: optional zero-shot + AIRV-only bookkeeping
            if mc.scaling_enabled_for_model and scaling_collector is not None:
                try:
                    if not zero_shot_logged:
                        run_scaling_inference_phase(
                            "zero_shot", mc.model_path, mc.settings, all_task_data,
                            all_task_keys_for_submission, active_task_keys, scaling_collector, run_logger,
                            repo_state, device_summary, world_size, airv_enabled=False, data_path=config.DATA_PATH,
                            get_setting=mc.get, build_inference_settings_fn=build_inference_settings,
                            postprocess_fn=_scaling_postprocess_wrapper, ood_panel_info=ood_panel_info,
                        )
                        zero_shot_logged = True
                except Exception as exc:
                    print(f"⚠️ Zero-shot scaling phase failed: {exc}")
                try:
                    if not airv_only_logged and mc.airv_enabled:
                        _print_phase_marker(mc, "airv")
                        run_scaling_inference_phase(
                            "airv_only", mc.model_path, mc.settings, all_task_data,
                            all_task_keys_for_submission, active_task_keys, scaling_collector, run_logger,
                            repo_state, device_summary, world_size, airv_enabled=True, data_path=config.DATA_PATH,
                            get_setting=mc.get, build_inference_settings_fn=build_inference_settings,
                            postprocess_fn=_scaling_postprocess_wrapper, ood_panel_info=ood_panel_info,
                        )
                        airv_only_logged = True
                except Exception as exc:
                    print(f"⚠️ AIRV-only scaling phase failed: {exc}")
            if use_notebook_runner and not mc.model_basename.startswith("local-dummy"):
                if _truthy(_get_self_ttt_cfg(mc).get("enabled")):
                    print("Self-TTT skipped: notebook-runner mode does not support the external pseudo-label stage.")
                if configured_notebook_runner in {"architects", "architects_2025", "architects2025"}:
                    runner_label = "ARChitects 2025"
                elif configured_notebook_runner in {"architects_llada", "llada"}:
                    runner_label = "ARChitects LLaDA"
                else:
                    runner_label = "NVARC"
                print(f"Using notebook-faithful {runner_label} in-memory runner for this run.")
                notebook_end_time = _effective_runtime_deadline(
                    runtime.start_time,
                    model_deadline=model_deadline,
                )
                notebook_settings = copy.deepcopy(mc.settings)
                notebook_general = notebook_settings.get("general")
                if not isinstance(notebook_general, dict):
                    notebook_general = {}
                    notebook_settings["general"] = notebook_general
                notebook_general["ttt_enabled"] = bool(mc.ttt_enabled)
                if configured_notebook_runner in {"architects", "architects_2025", "architects2025"}:
                    raw_pred, ttft_train_metrics = run_architects_2025_subset(
                        model_path=start_model,
                        all_task_data=all_task_data,
                        selected_keys=list(cur_run_keys),
                        settings=notebook_settings,
                        run_id=run_logger.run_id,
                        run_num=run_num,
                        end_time=notebook_end_time,
                    )
                elif configured_notebook_runner in {"architects_llada", "llada"}:
                    raw_pred, ttft_train_metrics = run_architects_llada_subset(
                        model_path=start_model,
                        all_task_data=all_task_data,
                        selected_keys=list(cur_run_keys),
                        settings=notebook_settings,
                        run_id=run_logger.run_id,
                        run_num=run_num,
                        end_time=notebook_end_time,
                    )
                else:
                    raw_pred, ttft_train_metrics = run_nvarc_notebook_subset(
                        model_path=start_model,
                        all_task_data=all_task_data,
                        selected_keys=list(cur_run_keys),
                        settings=notebook_settings,
                        run_id=run_logger.run_id,
                        run_num=run_num,
                        end_time=notebook_end_time,
                    )
                _record_nvarc_notebook_runner_metrics(
                    state.task_postprocess_debug,
                    list(cur_run_keys),
                    (ttft_train_metrics or {}).get("nvarc_notebook_runner")
                    or (ttft_train_metrics or {}).get("architects_2025_runner")
                    or (ttft_train_metrics or {}).get("architects_llada_runner"),
                )
                if ttft_train_metrics:
                    last_ttft_train_metrics = ttft_train_metrics
                _accumulate_ttrl_candidates_for_raw_pred(state, model_path=model_path_current, raw_pred=raw_pred)
                run_delta = _postprocess_and_aggregate(raw_pred, mc, state, model_idx, run_num)
                run_stats.update(run_delta)
            else:
                # TTT
                train_ds = _prep_ttt_dataset(
                    ttt_items,
                    include_grid_features=_grid_feature_targets_enabled(mc),
                )
                ttft_train_metrics = None
                if _self_ttt_stage_enabled(_get_self_ttt_cfg(mc), "before") and not mc.model_basename.startswith("local-dummy"):
                    before_ok, model_for_run, before_info = _run_self_ttt_stage(
                        mc,
                        runtime,
                        run_logger,
                        run_num,
                        stage="before",
                        source_model_path=model_for_run,
                        desired_output_path=config.RELOAD_PATH,
                        all_task_data=all_task_data,
                        cur_run_keys=cur_run_keys,
                        existing_ttt_items=self_ttt_seed_pool,
                    )
                    _record_self_ttt_run_stats(run_stats, "before", before_info)
                if mc.ttt_enabled and train_ds and not mc.model_basename.startswith("local-dummy"):
                    ok, ttft_train_metrics = _run_ttt(
                        mc,
                        runtime,
                        run_logger,
                        run_num,
                        train_ds,
                        source_model_path=model_for_run,
                        desired_output_path=config.RELOAD_PATH,
                        training_session=persistent_lora_ttt_session,
                    )
                    if ok:
                        if ttft_train_metrics:
                            last_ttft_train_metrics = ttft_train_metrics
                        model_for_run = config.RELOAD_PATH
                        if mc.scaling_enabled_for_model and scaling_collector is not None and not ttft_only_logged:
                            try:
                                run_scaling_inference_phase(
                                    "ttft_only", model_for_run, mc.settings, all_task_data,
                                    all_task_keys_for_submission, active_task_keys, scaling_collector, run_logger,
                                    repo_state, device_summary, world_size, airv_enabled=False, data_path=config.DATA_PATH,
                                    get_setting=mc.get, build_inference_settings_fn=build_inference_settings,
                                    postprocess_fn=_scaling_postprocess_wrapper, extra_metrics=ttft_train_metrics,
                                    ttft_task_rows=build_ttft_task_rows(ttt_items, ttft_train_metrics),
                                    ood_panel_info=ood_panel_info,
                                )
                                ttft_only_logged = True
                            except Exception as exc:
                                print(f"⚠️ TTFT-only scaling phase failed: {exc}")
                if _self_ttt_stage_enabled(_get_self_ttt_cfg(mc), "after") and not mc.model_basename.startswith("local-dummy"):
                    after_ok, model_for_run, after_info = _run_self_ttt_stage(
                        mc,
                        runtime,
                        run_logger,
                        run_num,
                        stage="after",
                        source_model_path=model_for_run,
                        desired_output_path=config.RELOAD_PATH,
                        all_task_data=all_task_data,
                        cur_run_keys=cur_run_keys,
                        existing_ttt_items=self_ttt_seed_pool,
                    )
                    _record_self_ttt_run_stats(run_stats, "after", after_info)
                _safe_gpu_clear()

                # Inference
                inf_payload = {k: v for k, v in inf_data.items() if k in active_task_keys and v.get("tasks")}
                if inf_payload:
                    if mc.model_basename.startswith("local-dummy"):
                        raw_pred = {
                            k: [
                                {
                                    "texts": ["5 2 2 01 01 10", "5 2 2 01 10 01"],
                                    "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}},
                                }
                            ]
                            for k in inf_payload
                        }
                    else:
                        raw_pred = _infer_for_payload(
                            model_for_run,
                            inf_payload,
                            mc,
                            runtime_budget_seconds=_runtime_budget_seconds(
                                start_time,
                                model_deadline=model_deadline,
                            ),
                            cuda_visible_devices=(
                                persistent_lora_ttt_session.inference_cuda_visible_devices()
                                if persistent_lora_ttt_session is not None
                                else None
                            ),
                            inference_session=persistent_lora_ttt_session,
                        )
                    _accumulate_ttrl_candidates_for_raw_pred(state, model_path=model_path_current, raw_pred=raw_pred)
                    run_delta = _postprocess_and_aggregate(raw_pred, mc, state, model_idx, run_num)
                    run_stats.update(run_delta)
                else:
                    print("No inference data; skipping inference.")

            # Cleanup fine-tuned model if not needed
            grouped_alt = (
                mc.ensemble.get("iterative_ensemble_mode", False)
                and mc.task_group_size
                and mc.task_group_size > 0
            )
            if not grouped_alt and model_for_run == config.RELOAD_PATH and os.path.exists(config.RELOAD_PATH):
                if not config.PRESERVE_FINETUNED_MODEL:
                    print(f"Cleaning fine-tuned model directory: {config.RELOAD_PATH}")
                    cleanup_directories([config.RELOAD_PATH])
                else:
                    print(f"🔒 PRESERVE_FINETUNED_MODEL=True; keeping {config.RELOAD_PATH}")

            # Write submission
            _persist_submission_snapshot(
                state,
                all_task_keys_for_submission,
                reason=f"{mc.model_basename} run {run_num + 1} complete",
            )

            # Score + filter
            _score_and_log(
                runtime,
                mc,
                tasks,
                state,
                run_logger,
                run_num,
                run_stats,
                skip_visuals=mc.scaling_enabled_for_model,
            )

            if active_task_keys:
                active_task_keys, filt = _filter_active_tasks(state, active_task_keys, current_model_settings)
                if filt:
                    global_filter_stats["total_filtering_calls"] += 1
                    global_filter_stats["total_tasks_filtered"] = filt.get("filtered_total", 0)
                    global_filter_stats["total_correct_filtered"] = filt.get("filtered_correct", 0)
                    global_filter_stats["total_remaining_tasks"] = filt.get("remaining_total", 0)
                    global_filter_stats["total_correct_remaining"] = filt.get("remaining_correct", 0)
                    entry = {
                        "model": mc.model_basename,
                        "run": run_num + 1,
                        "stage": "post_scoring",
                        "filtered_correct": filt.get("filtered_correct", 0),
                        "filtered_total": filt.get("filtered_total", 0),
                        "remaining_correct": filt.get("remaining_correct", 0),
                        "remaining_total": filt.get("remaining_total", 0),
                        "current_threshold": filt.get("current_threshold"),
                        "optimal_threshold": filt.get("optimal_threshold"),
                    }
                    if "vote_counts" in filt:
                        entry["vote_counts"] = filt["vote_counts"]
                    global_filter_stats["filtering_history"].append(entry)

            run_dur = time.time() - run_start
            run_stats["duration"] = run_dur
            run_stats["active_tasks_after"] = len(active_task_keys)
            run_logger.log_model_run(logged_model_idx, run_num + 1, run_stats)
            session_logger.log_run_completion(
                run_stats.get("score", 0),
                {
                    "model": mc.model_basename,
                    "run_number": run_num + 1,
                    "duration": run_dur,
                    "solved_tasks": run_stats.get("solved_tasks", 0),
                    "total_tasks": run_stats.get("total_tasks", 0),
                    "active_tasks_remaining": len(active_task_keys),
                },
            )
            elapsed = time.time() - start_time
            model_remaining = _remaining_runtime_seconds(start_time, model_deadline=model_deadline)
            print(
                f"Run {run_num + 1} complete in {run_dur:.1f}s | "
                f"elapsed {elapsed:.1f}s | model remaining {model_remaining:.1f}s | "
                f"active remaining {len(active_task_keys)}"
            )

        if persistent_lora_ttt_session is not None:
            persistent_lora_ttt_session.close()
        run_logger.log_model_end(logged_model_idx)

    # ---- Per-model scoring summary (preserved) ----
    print(
        f"\n🎯 SCORING SUMMARY AFTER MODEL {model_idx + 1}/{len(config.MODEL_PATHS)}: {mc.model_basename}\n"
        f"{'=' * 60}"
    )
    model_aug_meta = {
        "total_model_outputs": counters["total_raw"],
        "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
        "model_info": f"After all runs for {mc.model_basename}",
    }
    run_log_data = run_logger.run_data
    scoring_keys = _attempted_task_keys_for_scoring(state.aggregated_predictions, all_task_keys_loaded)
    def attach_model_coverage(scoring_result: dict[str, Any]) -> None:
        scoring_result["task_coverage"] = _build_task_coverage_details(
            all_task_keys_loaded,
            state.aggregated_predictions,
            state.task_postprocess_debug,
            scoring_result,
        )

    model_skip_visuals = not _intermediate_scoring_visuals_enabled()
    if model_skip_visuals:
        print("🖼️ Per-model scoring visuals disabled; final scoring pass will generate reports.")

    mres = score_if_solutions_available(
        config.SUBMISSION_PATH,
        config.DATA_PATH,
        scoring_keys,
        model_aug_meta,
        run_log_data,
        state.aggregated_predictions,
        scoring_result_callback=attach_model_coverage,
        skip_visuals=model_skip_visuals or mc.scaling_enabled_for_model,
    )
    if mres:
        overall = mres.get("overall_stats", {})
        score = overall.get("overall_top2_score", 0.0)
        top1_score = overall.get("overall_top1_score")
        task_res = mres.get("task_results", [])
        solved = sum(1 for t in task_res if t.get("task_score", 0) > 0)
        total_tasks = overall.get("total_tasks", len(all_task_keys_loaded))
        solved_pct = (solved / total_tasks * 100) if total_tasks else 0.0
        print(
            f"🏆 Final Score: {score:.3f}\n"
            f"✅ Tasks Solved: {solved}/{total_tasks} ({solved_pct:.1f}%)\n"
            f"🔄 Active Remaining: {len(active_task_keys)}\n{'=' * 60}"
        )
    else:
        top1_score = None
        score = None
        solved = None
        total_tasks = None
        print("📝 No scoring available for this model\n{'=' * 60}")

    if (
        mc.scaling_enabled_for_model
        and scaling_collector is not None
        and ttft_phase_context is not None
    ):
        try:
            phase_end = time.time()
            devices_per_host = device_summary.get("devices_per_host")
            host_count = None
            try:
                if devices_per_host and devices_per_host > 0:
                    host_count = max(1, world_size // devices_per_host)
            except Exception:
                host_count = None
            metrics_row = {
                "time_start": ttft_phase_context.time_start,
                "time_end": phase_end,
                "commit_sha": repo_state.get("commit_sha"),
                "git_branch": repo_state.get("git_branch"),
                "git_dirty": repo_state.get("git_dirty"),
                "host_count": host_count,
                "devices_per_host": devices_per_host,
                "world_size": world_size,
                "device_type": device_summary.get("device_type"),
                "vram_gb": device_summary.get("vram_gb"),
                "driver_version": device_summary.get("driver_version"),
                "cuda_rocm_xla_version": device_summary.get("cuda_rocm_xla_version"),
                "scaling_enabled": True,
                "scaling_phases": "ttft_airv",
                "model_name": mc.model_basename,
                "ttt_enabled": mc.ttt_enabled,
                "airv_enabled": mc.airv_enabled,
                "items_solved": solved,
                "items_scored": total_tasks,
                "items_failed": (total_tasks - solved) if (total_tasks is not None and solved is not None) else None,
                "top1_pass": top1_score,
                "top2_pass": score,
                "beam_size": mc.get("num_beams", "inference", 1),
                "temperature": mc.get("temperature", "inference", None),
                "top_p": mc.get("top_p", "inference", None),
                "dataset_mixture_json": json.dumps({}),
                "delta_vs_prev_phase_json": json.dumps({}),
                "determinism_flags_json": json.dumps({"beam_size": mc.get("num_beams", "inference", 1)}),
                "shape_metadata_json": json.dumps({"model_type": mc.get("model_type", "general", "seq2seq")}),
                "precision_metadata_json": json.dumps({
                    "use_bf16": mc.get("use_bf16", "training", False),
                    "use_fp16": mc.get("use_fp16", "training", False),
                }),
            }
            if last_ttft_train_metrics:
                for key, value in last_ttft_train_metrics.items():
                    if key in SCALING_CSV_COLUMNS and value is not None:
                        metrics_row[key] = value
            ood_metrics_final: dict[str, Any] = {}
            if ood_panel_info:
                ood_metrics_final = _evaluate_ood_panel(
                    "ttft_airv",
                    mc.model_path,
                    mc.settings,
                    ood_panel_info,
                    airv_enabled=mc.airv_enabled,
                    baseline_score=score,
                )
                if ood_metrics_final.get("ood_panel_loss") is not None:
                    metrics_row["ood_panel_loss"] = ood_metrics_final["ood_panel_loss"]
                if ood_metrics_final.get("ood_offset_vs_indist") is not None:
                    metrics_row["ood_offset_vs_indist"] = ood_metrics_final["ood_offset_vs_indist"]
            summary_payload = {
                "run_id": run_logger.run_id,
                "phase": "ttft_airv",
                "model": mc.model_basename,
                "items_solved": solved,
                "items_scored": total_tasks,
                "score_top2": score,
                "duration_s": phase_end - ttft_phase_context.time_start,
                "ood_panel_loss": ood_metrics_final.get("ood_panel_loss") if ood_metrics_final else None,
            }
            final_ttft_rows = (
                build_ttft_task_rows(last_ttt_items_for_scaling, last_ttft_train_metrics)
                if last_ttft_train_metrics and last_ttt_items_for_scaling
                else None
            )
            scaling_collector.finalize_phase(
                metrics_row,
                summary=summary_payload,
                ttft_tasks=final_ttft_rows,
            )
        except Exception as exc:
            print(f"⚠️ Scaling metrics finalize failed: {exc}")

    _persist_submission_snapshot(state, all_task_keys_for_submission, reason=f"model {mc.model_basename} complete")
    tasks.active_keys = active_task_keys


def _print_finalization_banner(runtime: RuntimeContext, active_task_count: int) -> float:
    print("\n" + "=" * 70 + "\nALL MODEL PROCESSING COMPLETE\n" + "=" * 70)
    if config.SCALING_ENABLED and runtime.scaling_collector is not None:
        try:
            runtime.scaling_collector.print_csv_to_logs()
        except Exception as exc:
            print(f"⚠️ Failed to print CSV data to logs: {exc}")
    total_time = time.time() - runtime.start_time
    print(
        f"Total execution time: {total_time:.1f}s\n"
        f"Active tasks remaining: {active_task_count}\n"
        f"Final submission: {config.SUBMISSION_PATH}"
    )
    return total_time


def _maybe_run_refine_after_vote_stage(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
) -> dict[str, Any] | None:
    if not config.MODEL_PATHS or DISABLE_REFINEMENT:
        return None

    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    aggregated_predictions = state.aggregated_predictions
    all_task_data = tasks.all_task_data

    try:
        refine_source, rfv = select_refine_after_vote_source(config.MODEL_PATHS, config.MODEL_SETTINGS)
        default_model = refine_source or config.MODEL_PATHS[0]
        if not rfv.get("enabled", False):
            return None

        refine_model_path = resolve_refine_model_path(rfv, default_model)
        train_cfg = (config.MODEL_SETTINGS.get(refine_model_path, {}) or {}).get("training", {})
        refine_train = train_cfg.get("refine", {}) or {}
        steps = int(rfv.get("iterative_steps") or refine_train.get("iterative_steps", 2))
        top_k = int(rfv.get("top_k", 1))
        print(
            f"\n🔧 Refine-After-Vote enabled: refining top-{top_k} per task using "
            f"{os.path.basename(refine_model_path)} (steps={steps})"
        )
        refine_stage_info: dict[str, Any] = {
            "model_path": refine_model_path,
            "top_k": top_k,
            "steps": steps,
            "start_time": time.time(),
            "run_logger_idx": None,
            "result": None,
            "duration": 0.0,
        }
        if run_logger is not None:
            refine_stage_info["run_logger_idx"] = run_logger.log_model_start(
                "refine_after_vote",
                {
                    "stage": "refine_after_vote",
                    "refine_model": refine_model_path,
                    "top_k": top_k,
                    "steps": steps,
                },
            )
        session_logger.log_custom_event(
            "refine_after_vote_start",
            f"Refining with {os.path.basename(refine_model_path)}",
            {
                "model_path": refine_model_path,
                "top_k": top_k,
                "steps": steps,
            },
        )
        refine_result = refine_after_vote_enhancement(
            aggregated_predictions,
            all_task_data,
            refine_model_path,
            top_k=top_k,
            steps=steps,
            rfv_settings=rfv,
        )
        refine_stage_info["duration"] = time.time() - refine_stage_info["start_time"]
        refine_stage_info["result"] = refine_result or {}
        return refine_stage_info
    except Exception as exc:
        print(f"[Refine-After-Vote] Error: {exc}")
    return None


def _generate_submission_metadata(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    refine_stage_info: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    aggregated_predictions = state.aggregated_predictions
    counters = state.counters
    global_aug_stats = state.global_aug_stats
    global_filter_stats = state.global_filter_stats
    per_run_predictions = state.per_run_predictions
    per_model_predictions = state.per_model_predictions
    model_paths_for_tracking = state.model_paths_for_tracking
    run_logger = runtime.run_logger

    consensus_cfg = get_nested_setting("consensus_synthesis", "inference", default_value={})
    vote_refine_cfg = get_nested_setting("vote_refinement", "inference", default_value={})
    if isinstance(consensus_cfg, dict) and consensus_cfg.get("enabled"):
        consensus_policy = str(consensus_cfg.get("policy") or "").strip().lower()
        if consensus_policy in {"sidecarrank_airv", "sidecarrank-airv", "sidecarrank"}:
            print("SidecarRank-AIRV enabled; reranking AIRV candidate sidecars.")
        else:
            print("Consensus synthesis enabled; generating agreement-gated consensus attempt_2.")
        make_submission_with_consensus(
            aggregated_predictions,
            tasks.submission_keys,
            config.SUBMISSION_PATH,
            consensus_settings=consensus_cfg,
            solutions_path=get_solutions_path(config.DATA_PATH),
            all_task_data=tasks.all_task_data,
        )
    elif isinstance(vote_refine_cfg, dict) and vote_refine_cfg.get("enabled"):
        print("Vote refinement enabled; generating refined attempt_2 alongside base submission.")
        make_submission_with_refinement(
            aggregated_predictions,
            tasks.submission_keys,
            config.SUBMISSION_PATH,
            refinement_settings={
                "strategy": vote_refine_cfg.get("strategy", "heuristic"),
                "heuristic": vote_refine_cfg.get("heuristic", {}),
                "model": vote_refine_cfg.get("model", {}),
            },
        )
    else:
        make_submission(aggregated_predictions, tasks.submission_keys, config.SUBMISSION_PATH)
    print("Submission generation finished.\n--- Final Post-processing Stats (All Runs) ---")
    print(f"Total raw model outputs: {counters['total_raw']}")
    if counters["total_raw"] > 0:
        parse_perc = counters["total_parsed"] / counters["total_raw"] * 100
        dec_total_perc = counters["total_valid"] / counters["total_raw"] * 100
        print(
            f"Parsed by output_to_grid: {counters['total_parsed']} ({parse_perc:.2f}%)\n"
            f"Decoded & validated (of total raw): {counters['total_valid']} ({dec_total_perc:.2f}%)"
        )
    else:
        print(f"Parsed by output_to_grid: {counters['total_parsed']}\nDecoded & validated: {counters['total_valid']}")

    overall_stats = {
        "total_raw_outputs": counters["total_raw"],
        "total_parsed_outputs": counters["total_parsed"],
        "total_valid_outputs": counters["total_valid"],
    }
    task_stats = {
        "total_tasks_loaded": len(tasks.loaded_keys),
        "active_tasks_remaining": len(tasks.active_keys),
        "tasks_processed": len(tasks.loaded_keys) - len(tasks.active_keys),
        "loaded_task_keys": list(tasks.loaded_keys),
        "loaded_challenge_ids": sorted({str(key).rsplit("_", 1)[0] for key in tasks.loaded_keys}),
    }
    run_logger.log_overall_stats(overall_stats)
    run_logger.log_task_stats(task_stats)

    granular_data = {
        "per_run_predictions": per_run_predictions,
        "per_model_predictions": per_model_predictions,
        "model_paths_for_tracking": model_paths_for_tracking,
        "ensemble_settings_per_model": [get_ensemble_settings(mp) for mp in model_paths_for_tracking],
    }
    aug_meta: dict[str, Any] = {
        "total_model_outputs": counters["total_raw"],
        "unparseable_outputs": counters["total_raw"] - counters["total_parsed"],
        "total_augmentations_generated": global_aug_stats["total_augmentations_generated"],
        "successful_augmentations": global_aug_stats["successful_augmentations"],
        "failed_augmentations": global_aug_stats["failed_augmentations"],
        "augmentation_type_breakdown": global_aug_stats["augmentation_type_breakdown"],
        "parsing_error_breakdown": {
            "empty_output": counters["total_raw"] - counters["total_parsed"],
            "invalid_format": 0,
            "grid_validation_failed": counters["total_parsed"] - counters["total_valid"],
        },
        "filtering_stats": global_filter_stats,
    }
    if refine_stage_info:
        result_stats = refine_stage_info.get("result") or {}
        aug_meta["refine_after_vote"] = {
            "model_path": refine_stage_info.get("model_path"),
            "model_name": os.path.basename(refine_stage_info.get("model_path", ""))
            if refine_stage_info.get("model_path")
            else None,
            "top_k": refine_stage_info.get("top_k"),
            "steps": refine_stage_info.get("steps"),
            "duration_seconds": refine_stage_info.get("duration", 0.0),
            "refined_predictions": result_stats.get("refined_predictions", 0),
            "affected_tasks": result_stats.get("affected_tasks", 0),
        }

    return aug_meta, granular_data


def _score_submission_and_update_progress(
    runtime: RuntimeContext,
    tasks: TaskLoadResult,
    state: PipelineState,
    refine_stage_info: dict[str, Any] | None,
    aug_meta: dict[str, Any],
    granular_data: dict[str, Any],
) -> dict[str, Any] | None:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger
    scaling_collector = runtime.scaling_collector
    aggregated_predictions = state.aggregated_predictions
    active_task_keys = tasks.active_keys
    all_task_keys_loaded = tasks.loaded_keys

    last_score = state.last_score
    last_solved = state.last_solved
    progress_log = state.progress_log

    scoring_keys = _attempted_task_keys_for_scoring(aggregated_predictions, all_task_keys_loaded)
    task_coverage_holder: dict[str, Any] = {}
    def attach_final_coverage(scoring_result: dict[str, Any]) -> None:
        task_coverage = _build_task_coverage_details(
            all_task_keys_loaded,
            aggregated_predictions,
            state.task_postprocess_debug,
            scoring_result,
        )
        scoring_result["task_coverage"] = task_coverage
        task_coverage_holder["task_coverage"] = task_coverage

    final_skip_visuals = bool(scaling_collector) or not _final_scoring_visuals_enabled()
    if final_skip_visuals:
        print("🖼️ Final scoring visuals disabled; skipping PNG/HTML report generation.")

    scoring_result = score_if_solutions_available(
        config.SUBMISSION_PATH,
        config.DATA_PATH,
        scoring_keys,
        aug_meta,
        run_logger.run_data,
        aggregated_predictions,
        granular_scoring_data=granular_data,
        scoring_result_callback=attach_final_coverage,
        skip_visuals=final_skip_visuals,
    )
    task_coverage = task_coverage_holder.get("task_coverage") or _build_task_coverage_details(
        all_task_keys_loaded,
        aggregated_predictions,
        state.task_postprocess_debug,
        scoring_result,
    )
    run_logger.log_task_coverage(task_coverage)

    if scoring_result:
        if refine_stage_info:
            overall = scoring_result.get("overall_stats", {})
            task_results = scoring_result.get("task_results", [])
            score = overall.get("overall_top2_score", 0.0)
            solved = sum(1 for t in task_results if t.get("task_score", 0) > 0)
            total_tasks = overall.get("total_tasks", len(all_task_keys_loaded))
            score_delta = score - last_score
            solved_delta = solved - last_solved
            checkpoint_name = (
                f"Refine {os.path.basename(refine_stage_info['model_path'])}"
                if refine_stage_info.get("model_path")
                else "Refine-After-Vote"
            )
            progress_log.append(
                {
                    "checkpoint": checkpoint_name,
                    "score": score,
                    "score_delta": score_delta,
                    "solved": solved,
                    "solved_delta": solved_delta,
                    "total": total_tasks,
                    "active_remaining": len(active_task_keys),
                    "time_elapsed": time.time() - runtime.start_time,
                    "errors": [],
                    "has_errors": False,
                }
            )
            last_score = score
            last_solved = solved
            if refine_stage_info.get("run_logger_idx") is not None:
                refine_run_stats = {
                    "start_time": refine_stage_info.get("start_time"),
                    "duration": refine_stage_info.get("duration", 0.0),
                    "active_tasks_after": len(active_task_keys),
                    "score": score,
                    "solved_tasks": solved,
                    "total_tasks": total_tasks,
                    "final_score": score,
                    "final_solved": solved,
                }
                run_logger.log_model_run(refine_stage_info["run_logger_idx"], "refine", refine_run_stats)
                run_logger.log_model_end(refine_stage_info["run_logger_idx"])
            session_logger.log_custom_event(
                "refine_after_vote_complete",
                "Refine stage completed",
                {
                    "score": score,
                    "solved": solved,
                    "total_tasks": total_tasks,
                    "duration_seconds": refine_stage_info.get("duration", 0.0),
                },
            )
        run_logger.log_scoring_results(scoring_result)
    elif refine_stage_info:
        if refine_stage_info.get("run_logger_idx") is not None:
            refine_run_stats = {
                "start_time": refine_stage_info.get("start_time"),
                "duration": refine_stage_info.get("duration", 0.0),
                "active_tasks_after": len(active_task_keys),
            }
            run_logger.log_model_run(refine_stage_info["run_logger_idx"], "refine", refine_run_stats)
            run_logger.log_model_end(refine_stage_info["run_logger_idx"])
        session_logger.log_custom_event(
            "refine_after_vote_complete",
            "Refine stage completed without scoring",
            {
                "duration_seconds": refine_stage_info.get("duration", 0.0),
                "reason": "scoring_unavailable",
            },
        )

    state.last_score = last_score
    state.last_solved = last_solved
    return scoring_result


def _display_progress_summary(runtime: RuntimeContext, state: PipelineState) -> None:
    progress_log = state.progress_log
    if not progress_log:
        return

    error_tracker = state.error_tracker
    run_logger = runtime.run_logger

    print("\n" + "=" * 90 + "\n📊 PROGRESS SUMMARY TABLE\n" + "=" * 90)
    print(

            f"{'Checkpoint':<25} {'Score':<8} {'Delta':<8} "
            f"{'Solved':<8} {'Delta':<6} {'Active':<7} "
            f"{'Time(s)':<8} {'Status':<9}"

    )
    print("-" * 90)
    total_errors = 0
    for entry in progress_log:
        checkpoint = entry["checkpoint"][:24]
        score = f"{entry['score']:.3f}"
        sdelta = f"{entry['score_delta']:+.3f}" if entry["score_delta"] != 0 else "+0.000"
        solved = f"{entry['solved']}/{entry['total']}"
        sdd = f"{entry['solved_delta']:+d}" if entry["solved_delta"] != 0 else "+0"
        active = str(entry["active_remaining"])
        elapsed = f"{entry['time_elapsed']:.1f}"
        status = "❌ ERROR" if entry.get("has_errors", False) else "✅ OK"
        if entry.get("has_errors", False):
            total_errors += 1
        print(f"{checkpoint:<25} {score:<8} {sdelta:<8} {solved:<8} {sdd:<6} {active:<7} {elapsed:<8} {status}")
    print("=" * 90)
    if len(progress_log) > 1:
        total_score_gain = progress_log[-1]["score"] - progress_log[0]["score"]
        total_solved_gain = progress_log[-1]["solved"] - progress_log[0]["solved"]
        success_rate = ((len(progress_log) - total_errors) / len(progress_log)) * 100
        print(
            f"🚀 Total Progress: Score +{total_score_gain:.3f} | "
            f"Tasks +{total_solved_gain} | Time {progress_log[-1]['time_elapsed']:.1f}s"
        )
        print(
            f"📈 Success Rate: {success_rate:.1f}% ({len(progress_log) - total_errors}/{len(progress_log)}) | "
            f"Errors: {total_errors}"
        )
        if total_errors > 0:
            print("\n⚠️ ERROR SUMMARY:")
            print(
                " Training Errors: "
                f"{len(error_tracker['training_errors'])}\n Inference Errors: {len(error_tracker['inference_errors'])}"
            )
            recent = [
                f"{entry['checkpoint']}: {msg}"
                for entry in progress_log
                if entry.get("has_errors")
                for msg in entry.get("errors", [])
            ][-3:]
            if recent:
                print(" Recent Errors:")
                for line in recent:
                    print(f" • {line}")
    try:
        csv_dir = Path(getattr(run_logger, "logs_dir", "run_logs"))
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / f"{getattr(run_logger, 'run_id', 'run')}_progress.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "checkpoint",
                    "score",
                    "score_delta",
                    "solved",
                    "solved_delta",
                    "active",
                    "time_seconds",
                    "status",
                ]
            )
            for entry in progress_log:
                writer.writerow(
                    [
                        entry["checkpoint"],
                        f"{entry['score']:.3f}",
                        f"{entry['score_delta']:+.3f}",
                        f"{entry['solved']}/{entry['total']}",
                        f"{entry['solved_delta']:+d}",
                        entry["active_remaining"],
                        f"{entry['time_elapsed']:.1f}",
                        "ERROR" if entry.get("has_errors") else "OK",
                    ]
                )
        print(f"🗂️ Progress summary CSV saved to {csv_path}")
    except Exception as exc:
        print(f"⚠️ Failed to write progress summary CSV: {exc}")
    print("=" * 90)


def _finalize_run_artifacts(runtime: RuntimeContext) -> None:
    run_logger = runtime.run_logger
    session_logger = runtime.session_logger

    if session_logger is not None:
        run_logger.register_session_artifacts(session_logger.get_artifact_manifest())
    run_logger.finalize_run("completed")
    try:
        export_scaling_artifacts(run_logger.run_id)
    except Exception as exc:
        print(f"⚠️ Failed to stage scaling artifacts locally: {exc}")
    print(
        "\n"
        + "=" * 70
        + f"\n✅ COMPLETED: {config.RUN_TITLE}\n🆔 Run ID: {run_logger.run_id}\n📁 Run logs: {run_logger.run_log_file}"
    )
    scoring_vis_dir = "/kaggle/working/scoring_visualizations" if runtime.is_kaggle else "scoring_visualizations"
    if os.path.exists(os.path.join(scoring_vis_dir, "scoring_report.html")):
        port = 8000
        print(
            f"\n🌐 START WEB SERVER FOR SCORING VISUALIZATIONS:\n"
            f" cd {scoring_vis_dir}\n"
            f" python -m http.server {port}\n"
            f" Then open: http://localhost:{port}/scoring_report.html\n"
            f" Or use: make serve PORT={port}"
        )
    session_logger.log_custom_event("session_end", "Finalizing session and creating archive")
    zip_path: str | None = None
    try:
        zip_path = finalize_session_logger()
    finally:
        if session_logger is not None:
            session_logger.stop_console_capture()
    if zip_path:
        run_logger.register_session_artifacts({"session_archive": zip_path})
    print(f"\n📦 Session archive created: {zip_path}" if zip_path else "\n⚠️ Failed to create session archive")
    print("=" * 70)


def finalize_pipeline(runtime: RuntimeContext, tasks: TaskLoadResult, state: PipelineState) -> None:
    aggregated_predictions = state.aggregated_predictions
    active_task_keys = tasks.active_keys

    _print_finalization_banner(runtime, len(active_task_keys))
    # Baseline snapshot on whatever is currently in submission/aggregated_predictions.
    # For implicit-grid runs this becomes the "before" for any post-vote stages.
    baseline_keys = list(tasks.active_keys) if tasks.active_keys else list(tasks.loaded_keys)
    baseline_ttrl_score_before = _score_snapshot(
        runtime, tasks, state, label="ttrl_before", attempted_task_keys=baseline_keys
    )
    ttrl_stage_info = _maybe_run_ttrl_after_vote_stage(runtime, tasks, state)
    ttrl_rerun_info = _maybe_rerun_inference_after_ttrl(runtime, tasks, state, ttrl_stage_info)
    ttrl_score_before = None
    ttrl_score_after = None
    if ttrl_stage_info:
        base_model = ttrl_stage_info.get("model_path")
        base_model = base_model if isinstance(base_model, str) else None
        score_keys = list(tasks.loaded_keys)
        if base_model:
            ttrl_cfg = _get_ttrl_cfg_for_model(base_model)
            if bool(ttrl_cfg.get("train_on_active_only", True)) and tasks.active_keys:
                score_keys = list(tasks.active_keys)
        # Prefer the baseline snapshot computed right before TTRL starts.
        ttrl_score_before = baseline_ttrl_score_before or _score_snapshot(
            runtime, tasks, state, label="ttrl_before", attempted_task_keys=score_keys
        )
        if ttrl_rerun_info:
            ttrl_score_after = _score_snapshot(runtime, tasks, state, label="ttrl_after", attempted_task_keys=score_keys)
    if ttrl_stage_info:
        try:
            runtime.session_logger.log_custom_event(
                "ttrl_after_vote_scores",
                "TTRL (after-vote) scoring snapshot",
                {
                    "before": ttrl_score_before,
                    "after": ttrl_score_after,
                },
            )
        except Exception:
            pass
    refine_stage_info = _maybe_run_refine_after_vote_stage(runtime, tasks, state)
    aug_meta, granular_data = _generate_submission_metadata(runtime, tasks, state, refine_stage_info)
    if ttrl_stage_info:
        aug_meta["ttrl_after_vote"] = {
            "model_path": ttrl_stage_info.get("model_path"),
            "model_name": os.path.basename(str(ttrl_stage_info.get("model_path") or "")),
            "pairs": ttrl_stage_info.get("pairs"),
            "output_path": ttrl_stage_info.get("output_path"),
            "duration_seconds": ttrl_stage_info.get("duration", 0.0),
            "train_duration_seconds": ttrl_stage_info.get("duration", 0.0),
        }
    if ttrl_rerun_info:
        aug_meta["ttrl_after_vote"]["rerun_inference"] = ttrl_rerun_info
    if ttrl_stage_info:
        aug_meta["ttrl_after_vote"]["score_before"] = ttrl_score_before
        aug_meta["ttrl_after_vote"]["score_after"] = ttrl_score_after
        if ttrl_score_before and ttrl_score_after:
            try:
                before = float(ttrl_score_before.get("score_top2") or 0.0)
                after = float(ttrl_score_after.get("score_top2") or 0.0)
                aug_meta["ttrl_after_vote"]["score_delta_top2"] = after - before
            except Exception:
                pass
        elif ttrl_score_before and not ttrl_score_after:
            aug_meta["ttrl_after_vote"]["score_after_reason"] = "ttrl_rerun_inference_skipped"
    _score_submission_and_update_progress(
        runtime,
        tasks,
        state,
        refine_stage_info,
        aug_meta,
        granular_data,
    )
    _display_progress_summary(runtime, state)
    _finalize_run_artifacts(runtime)

    state.aggregated_predictions = aggregated_predictions
    state.refine_stage_info = {"refine_after_vote": refine_stage_info, "ttrl_after_vote": ttrl_stage_info}
