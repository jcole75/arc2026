#!/usr/bin/env python3
"""Driver for implicit grid search using list-valued parameters in MODEL_SETTINGS.

Workflow:
1. Import MODEL_SETTINGS from config and expand combinations via expand_model_configurations.
2. For each combination: override config.MODEL_SETTINGS in-memory, run src.main.main() once.
3. After run, attempt to extract a score (heuristic) and duration.
4. Collect results and emit HTML + JSON report via implicit_grid_reporting.

Notes:
- This lightweight approach runs combinations serially in one process. If a run mutates
  global state beyond MODEL_SETTINGS, you may need to reset more fields.
- Each run re-imports src.main to call main(); we guard with reload to minimize cross-run leakage.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Iterable
from typing import Any

from .modules import config as config_mod
from .modules.config import (
    expand_augmentation_configurations,
    expand_model_configurations,
)
from .modules.implicit_grid_reporting import (
    extract_scoring_summary_from_latest_run,
    find_latest_run_log,
    write_reports,
)


def _seed_runtime_from_env() -> int | None:
    """Seed stochastic inference immediately before each grid combination."""
    raw_seed = os.environ.get("ARC_INFERENCE_SEED")
    if raw_seed is None or not raw_seed.strip():
        return None
    seed = int(raw_seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    print(f"Implicit-grid runtime seed: ARC_INFERENCE_SEED={seed}", flush=True)
    return seed


class _RunTitleSafeDict(dict):
    def __missing__(self, key: str) -> str:
        return '{' + key + '}'


def _format_run_title(template: str, metadata: dict[str, Any]) -> str:
    try:
        return template.format_map(_RunTitleSafeDict(metadata))
    except Exception:
        return template


def _json_signature(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=True)
    except Exception:
        return repr(value)


def _parameters_signature(parameters: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), _json_signature(v)) for k, v in parameters.items()))


def _load_report_rows(report_path: str) -> list[dict[str, Any]]:
    path = Path(report_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume report not found: {report_path}")
    if path.suffix.lower() not in {".json"}:
        raise ValueError(f"Only JSON report files are supported for resume mode: {report_path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid report format in {report_path}: expected JSON object")
    rows = data.get("combinations")
    if rows is None:
        raise ValueError(f"Invalid report format in {report_path}: missing 'combinations'")
    if not isinstance(rows, list):
        raise ValueError(f"Invalid report format in {report_path}: 'combinations' must be a list")
    return [row for row in rows if isinstance(row, dict)]


def _coerce_status_filter(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    statuses = set()
    for status in raw.split(","):
        value = status.strip().lower()
        if value:
            statuses.add(value)
    return statuses or None


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _coerce_filter_value(raw: str) -> Any:
    trimmed = raw.strip()
    if not trimmed:
        return ""
    lowered = trimmed.lower()
    if lowered in {"true", "false", "null", "none"}:
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        return None

    if trimmed[0] in "[{\"" or trimmed.isdigit() or (trimmed[0] in "+-" and trimmed[1:].isdigit()):
        try:
            return json.loads(trimmed)
        except Exception:
            pass

    try:
        return int(trimmed)
    except Exception:
        pass

    try:
        return float(trimmed)
    except Exception:
        return trimmed


def _parse_parameter_filters(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    filters: dict[str, Any] = {}
    for token in str(raw).split(","):
        value = token.strip()
        if not value:
            continue
        if "=" not in value:
            raise ValueError(f"Invalid --resume-parameter-filter token '{value}'. Expected key=value.")
        key, raw_value = value.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --resume-parameter-filter token '{value}'. Key cannot be empty.")
        filters[key] = _coerce_filter_value(raw_value)
    return filters


def _row_matches_filters(row: dict[str, Any], parameter_filters: dict[str, Any]) -> bool:
    if not parameter_filters:
        return True
    parameters = row.get("parameters_used")
    if not isinstance(parameters, dict):
        return False
    for key, expected in parameter_filters.items():
        if key not in parameters:
            return False
        if _json_signature(parameters[key]) != _json_signature(expected):
            return False
    return True


def _parse_int_list(raw: str | None) -> list[int]:
    if raw is None:
        return []
    values: list[int] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        values.append(int(token))
    return values


def _iter_model_target_paths(model_settings: dict[str, Any]) -> Iterable[str]:
    for model_path in list(model_settings.keys()):
        if isinstance(model_settings.get(model_path), dict):
            yield model_path


def _set_nested(node: dict[str, Any], key_path: list[str], value: Any) -> None:
    current = node
    for part in key_path[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[key_path[-1]] = value


def _apply_flat_parameters(
    model_settings: dict[str, Any],
    augmentation_config: dict[str, Any],
    parameters: dict[str, Any],
) -> None:
    for full_key, value in parameters.items():
        parts = str(full_key).split(".")
        if len(parts) < 2:
            continue
        root = parts[0]
        remainder = parts[1:]
        applied = False
        for model_path in _iter_model_target_paths(model_settings):
            model_cfg = model_settings[model_path]
            if not isinstance(model_cfg, dict):
                continue
            if root in model_cfg:
                _set_nested(model_cfg, [root] + remainder, value)
                applied = True
        if not applied and isinstance(augmentation_config, dict) and root in augmentation_config:
            section = augmentation_config[root]
            if not isinstance(section, dict):
                section = {}
                augmentation_config[root] = section
            _set_nested(augmentation_config, [root] + remainder, value)


def _select_rows_from_report(
    rows: list[dict[str, Any]],
    *,
    resume_last: int | None,
    resume_run_ids: str | None,
    resume_parameter_filters: dict[str, Any],
    resume_statuses: set[str] | None,
    resume_base_combination_ids: list[int] | None,
    resume_indices: list[int] | None,
) -> list[dict[str, Any]]:
    selected = list(rows)
    if resume_last is not None:
        if resume_last <= 0:
            raise ValueError("--resume-last must be > 0")
        selected = selected[-resume_last:]
    elif resume_run_ids:
        wanted = {token.strip() for token in resume_run_ids.split(",") if token.strip()}
        selected = [row for row in selected if str(row.get("run_id")).strip() in wanted]
    elif resume_base_combination_ids:
        wanted = set(resume_base_combination_ids)
        selected = [row for row in selected if int(row.get("base_combination_id", -1)) in wanted]
    elif resume_indices:
        wanted = set(resume_indices)
        selected = [row for idx, row in enumerate(rows) if idx in wanted or row.get("combination_id") in wanted]

    if resume_statuses:
        selected = [row for row in selected if str(row.get("status", "")).lower() in resume_statuses]

    if resume_parameter_filters:
        selected = [row for row in selected if _row_matches_filters(row, resume_parameter_filters)]

    return selected


def _select_combinations_for_resume(
    combined: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    signature_to_combo: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = {}
    for combo in combined:
        signature = _parameters_signature(combo.get("parameters_used", {}))
        signature_to_combo.setdefault(signature, []).append(combo)

    default_model_settings = copy.deepcopy(config_mod.MODEL_SETTINGS)
    default_aug = copy.deepcopy(config_mod.AUGMENTATION_CONFIG)

    out: list[dict[str, Any]] = []
    for run_index, row in enumerate(rows):
        parameters = row.get("parameters_used", {})
        if not isinstance(parameters, dict):
            parameters = {}

        if not parameters:
            signature = ()
        else:
            signature = _parameters_signature(parameters)

        source = signature_to_combo.get(signature)
        if source:
            combo = source[0]
            model_settings = copy.deepcopy(combo["model_settings"])
            augmentation_config = copy.deepcopy(combo.get("augmentation_config", {}))
            base_combo_id = _coerce_int(combo.get("combination_id", 0), 0)
        else:
            model_settings = copy.deepcopy(default_model_settings)
            augmentation_config = copy.deepcopy(default_aug)
            _apply_flat_parameters(model_settings, augmentation_config, parameters)
            base_combo_id = _coerce_int(row.get("base_combination_id", row.get("combination_id")), 0)

        out.append(
            {
                "combination_id": _coerce_int(row.get("combination_id"), base_combo_id),
                "base_combination_id": _coerce_int(row.get("base_combination_id"), base_combo_id),
                "model_settings": model_settings,
                "augmentation_config": augmentation_config,
                "parameters_used": parameters,
                "source_run_id": row.get("run_id"),
                "source_run_index": run_index,
            }
        )
    return out


def _reset_runtime_state_for_grid_search() -> None:
    fresh_start = time.time()
    try:
        config_mod._env.START_TIME = fresh_start
    except Exception:
        pass
    config_mod.START_TIME = fresh_start

    # Some worker helpers import these values by name at module import time, so update
    # already-imported modules in place before each combination starts.
    for module_name in (
        "src.modules.distributed_executor",
        "src.modules.pipeline_orchestrator",
        "src.modules.config.run_logging",
    ):
        module = importlib.import_module(module_name) if module_name in sys.modules else None
        if module is None:
            continue
        if hasattr(module, "START_TIME"):
            setattr(module, "START_TIME", fresh_start)
        if hasattr(module, "TOTAL_TIME"):
            setattr(module, "TOTAL_TIME", config_mod.TOTAL_TIME)
        if hasattr(module, "BUFFER_TIME"):
            setattr(module, "BUFFER_TIME", config_mod.BUFFER_TIME)


def _extract_grid_score_from_stats(cached_stats: dict[str, Any]) -> dict[str, Any]:
    """Normalize scoring stats for grid-search reporting.

    Grid-search comparisons should use attempted-task metrics so a constrained
    test run is not diluted by the full solution file coverage. Fall back to
    legacy overall metrics if attempted-task fields are unavailable.
    """
    attempted_tasks = cached_stats.get("attempted_tasks")
    total_tasks = cached_stats.get("total_tasks")

    if attempted_tasks is not None:
        return {
            "top1_score": cached_stats.get("attempted_top1_score", 0.0),
            "top2_score": cached_stats.get("attempted_top2_score", 0.0),
            "top_max_score": cached_stats.get("attempted_top_max_score", 0.0),
            "pixel_acc_top1": cached_stats.get("attempted_pixel_accuracy_top1", 0.0),
            "pixel_acc_top2": cached_stats.get("attempted_pixel_accuracy_top2", 0.0),
            "num_test_cases": attempted_tasks,
            "attempted_tasks": attempted_tasks,
            "total_tasks": total_tasks,
            "attempted_percentage": cached_stats.get("attempted_percentage"),
            "avg_correct_position": cached_stats.get("average_correct_answer_position"),
            "median_correct_position": cached_stats.get("median_correct_answer_position"),
        }

    return {
        "top1_score": cached_stats.get("overall_top1_score", 0.0),
        "top2_score": cached_stats.get("overall_top2_score", 0.0),
        "top_max_score": cached_stats.get("overall_top_max_score", 0.0),
        "pixel_acc_top1": cached_stats.get("overall_pixel_accuracy_top1", 0.0),
        "pixel_acc_top2": cached_stats.get("overall_pixel_accuracy_top2", 0.0),
        "num_test_cases": total_tasks or 0,
        "attempted_tasks": total_tasks or 0,
        "total_tasks": total_tasks,
        "attempted_percentage": None,
        "avg_correct_position": cached_stats.get("average_correct_answer_position"),
        "median_correct_position": cached_stats.get("median_correct_answer_position"),
    }


def run_single_combination(
    expanded_settings: dict[str, Any],
    combination_id: int,
    aug_settings: dict[str, Any] | None = None,
    run_title: str | None = None,
) -> dict[str, Any]:
    """Run one configuration combination, returning metadata dict."""
    # Backup original
    original = copy.deepcopy(config_mod.MODEL_SETTINGS)
    original_model_paths = list(getattr(config_mod, "MODEL_PATHS", []))
    original_aug = copy.deepcopy(config_mod.AUGMENTATION_CONFIG)
    original_title = getattr(config_mod, "RUN_TITLE", None)
    original_model_paths_env = os.environ.get("MODEL_PATHS")
    config_mod.MODEL_SETTINGS.clear()
    for k, v in expanded_settings.items():
        config_mod.MODEL_SETTINGS[k] = v
    if hasattr(config_mod, "MODEL_PATHS"):
        config_mod.MODEL_PATHS[:] = list(expanded_settings.keys())
    os.environ["MODEL_PATHS"] = ",".join(str(path) for path in expanded_settings.keys())
    if aug_settings is not None:
        # Mutate in place to preserve references held by other modules
        config_mod.AUGMENTATION_CONFIG.clear()
        for k, v in aug_settings.items():
            config_mod.AUGMENTATION_CONFIG[k] = v

    if run_title is not None:
        config_mod.RUN_TITLE = run_title

    min_mtime: float | None = None
    # Use 24h window to find any recent log for min_mtime baseline
    prev_log_path = find_latest_run_log(within_seconds=86400)
    if prev_log_path:
        try:
            min_mtime = os.path.getmtime(prev_log_path)
        except OSError:
            min_mtime = None

    start = time.time()
    run_meta_run_id: str | None = None
    run_meta_run_title: str | None = None
    status = "success"
    error = None
    score = None
    ttrl = None
    submission_path = None
    task_stats_for_run: dict[str, Any] | None = None
    try:
        _reset_runtime_state_for_grid_search()
        # Reload main to ensure fresh globals inside main module if needed
        main_module = importlib.import_module("src.main")
        importlib.reload(main_module)
        _seed_runtime_from_env()
        # Execute
        if hasattr(main_module, "main"):
            main_module.main()
        else:
            raise RuntimeError("src.main.main not found")

        # Get scores directly from config (set by scoring module during pipeline run)
        cached_stats = getattr(config_mod, "_LAST_OVERALL_STATS", None)
        if cached_stats:
            score = _extract_grid_score_from_stats(cached_stats)
            # Clear for next run
            config_mod._LAST_OVERALL_STATS = None

        # Submission location (heuristic)
        submission_path = getattr(config_mod, "SUBMISSION_PATH", None) or "/kaggle/working/submission.json"

        # Try to get run metadata from log (non-blocking, short timeout)
        log_summary = extract_scoring_summary_from_latest_run(min_mtime=min_mtime, wait_seconds=2.0)
        if log_summary:
            run_meta_run_id = log_summary.get("run_id") or run_meta_run_id
            run_meta_run_title = log_summary.get("run_title") or run_meta_run_title
            submission_path = log_summary.get("submission_path", submission_path)
            augmentation_stats = log_summary.get("augmentation_stats")
            task_stats = log_summary.get("task_stats")
            task_coverage = log_summary.get("task_coverage")
            if isinstance(task_stats, dict):
                task_stats_for_run = task_stats
                if isinstance(score, dict):
                    loaded_tasks = task_stats.get("total_tasks_loaded")
                    attempted_tasks = int(score.get("attempted_tasks") or score.get("num_test_cases") or 0)
                    if loaded_tasks is not None:
                        score["loaded_tasks"] = loaded_tasks
                        score["unattempted_tasks"] = max(0, int(loaded_tasks) - attempted_tasks)
                    loaded_task_keys = task_stats.get("loaded_task_keys")
                    if isinstance(loaded_task_keys, list):
                        score["loaded_task_keys"] = list(loaded_task_keys)
                    loaded_challenge_ids = task_stats.get("loaded_challenge_ids")
                    if isinstance(loaded_challenge_ids, list):
                        score["loaded_challenge_ids"] = list(loaded_challenge_ids)
                    score["top1_solved_tasks"] = int(round(float(score.get("top1_score") or 0.0) * attempted_tasks))
                    score["top2_solved_tasks"] = int(round(float(score.get("top2_score") or 0.0) * attempted_tasks))
                    score["top_max_solved_tasks"] = int(round(float(score.get("top_max_score") or 0.0) * attempted_tasks))
            if isinstance(task_coverage, dict) and isinstance(score, dict):
                for key in (
                    "attempted_task_ids",
                    "unattempted_task_ids",
                    "unattempted_task_details",
                    "unattempted_reason_summary",
                    "incorrect_task_ids",
                    "top1_solved_tasks",
                    "top1_solved_task_ids",
                    "top1_incorrect_tasks",
                    "top1_incorrect_task_ids",
                    "top2_solved_tasks",
                    "top2_solved_task_ids",
                    "top2_incorrect_tasks",
                    "top2_incorrect_task_ids",
                    "top_max_solved_tasks",
                    "top_max_solved_task_ids",
                    "top_max_incorrect_tasks",
                    "top_max_incorrect_task_ids",
                ):
                    value = task_coverage.get(key)
                    if value is not None:
                        score[key] = value
            if isinstance(augmentation_stats, dict):
                ttrl_stats = augmentation_stats.get("ttrl_after_vote")
                if isinstance(ttrl_stats, dict):
                    ttrl = ttrl_stats
            error_summary = log_summary.get("error_summary")
            if error_summary and error is None:
                error = error_summary
                status = "failed"
    except Exception as e:
        status = "failed"
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        # Restore original settings so next run gets a clean base
        config_mod.MODEL_SETTINGS.clear()
        for k, v in original.items():
            config_mod.MODEL_SETTINGS[k] = v
        if hasattr(config_mod, "MODEL_PATHS"):
            config_mod.MODEL_PATHS[:] = original_model_paths
        # Restore augmentation config
        config_mod.AUGMENTATION_CONFIG.clear()
        for k, v in original_aug.items():
            config_mod.AUGMENTATION_CONFIG[k] = v
        if original_model_paths_env is None:
            os.environ.pop("MODEL_PATHS", None)
        else:
            os.environ["MODEL_PATHS"] = original_model_paths_env
        if run_title is not None:
            if original_title is not None:
                config_mod.RUN_TITLE = original_title
            else:
                if hasattr(config_mod, 'RUN_TITLE'):
                    delattr(config_mod, 'RUN_TITLE')
    duration = time.time() - start
    return {
        "combination_id": combination_id,
        "parameters_used": {},  # filled later by caller
        "status": status,
        "duration_sec": duration,
        "score": score,
        "ttrl_after_vote": ttrl,
        "submission_path": submission_path,
        "task_stats": task_stats_for_run,
        "error": error,
        "run_id": run_meta_run_id,
        "run_title": run_meta_run_title,
    }


def main():
    ap = argparse.ArgumentParser(description="Implicit Grid Search Runner")
    ap.add_argument(
        "--report-prefix", default="implicit_grid_search", help="Base filename (without extension) for reports"
    )
    ap.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    ap.add_argument(
        "--combination-indices",
        type=str,
        default=None,
        help="Comma-separated zero-based combination ids to run after grid expansion.",
    )
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of times to repeat each detected combination (>=1)",
    )
    ap.add_argument(
        "--run-title",
        type=str,
        default=None,
        help=("Optional template for RUN_TITLE. Available fields: "
              "{combo_id}, {base_combo_id}, {repeat_index}, {repeat_number}, {repeat_count}, {run_index}"),
    )
    ap.add_argument(
        "--title",
        type=str,
        default="Implicit Grid Search",
        help="Title for the grid search report",
    )
    ap.add_argument(
        "--resume-report",
        type=str,
        default=None,
        help="Path to a previous implicit-grid report JSON file to replay specific rows.",
    )
    ap.add_argument(
        "--resume-last",
        type=int,
        default=None,
        help="Replay only the last N rows from --resume-report.",
    )
    ap.add_argument(
        "--resume-run-ids",
        type=str,
        default=None,
        help="Comma-separated source run_id values to replay from --resume-report.",
    )
    ap.add_argument(
        "--resume-parameter-filters",
        type=str,
        default=None,
        help=(
            "Comma-separated key=value filters for rows in --resume-report (e.g. "
            "ensembling.use_distinct_ensemble_items=False)."
        ),
    )
    ap.add_argument(
        "--resume-status",
        type=str,
        default=None,
        help="Comma-separated statuses to include when replaying rows (e.g. failed).",
    )
    ap.add_argument(
        "--resume-base-combination-ids",
        type=str,
        default=None,
        help="Comma-separated base_combination_id values from the source report to replay.",
    )
    ap.add_argument(
        "--resume-indices",
        type=str,
        default=None,
        help=(
            "Comma-separated zero-based row indices from the source report to replay. "
            "Useful for repeating specific rows."
        ),
    )
    args = ap.parse_args()

    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")

    model_combos = expand_model_configurations(config_mod.MODEL_SETTINGS)
    aug_combos = expand_augmentation_configurations(config_mod.AUGMENTATION_CONFIG)

    # Cross-product of model + augmentation combinations
    combined: list[dict[str, Any]] = []
    for mc in model_combos:
        for ac in aug_combos:
            cid = len(combined)
            params = {}
            params.update(mc.get("parameters_used", {}))
            params.update(ac.get("parameters_used", {}))
            combined.append(
                {
                    "combination_id": cid,
                    "model_settings": mc["model_settings"],
                    "augmentation_config": ac["augmentation_config"],
                    "parameters_used": params,
                }
            )

    selected_combination_indices = _parse_int_list(args.combination_indices)
    if selected_combination_indices:
        wanted = set(selected_combination_indices)
        combined = [combo for combo in combined if int(combo.get("combination_id", -1)) in wanted]
        if not combined:
            raise ValueError(f"No combinations matched --combination-indices={args.combination_indices}")

    if args.max_combinations is not None:
        combined = combined[: args.max_combinations]
    if args.resume_report is not None:
        rows = _load_report_rows(args.resume_report)
        selected_rows = _select_rows_from_report(
            rows,
            resume_last=args.resume_last,
            resume_run_ids=args.resume_run_ids,
            resume_parameter_filters=_parse_parameter_filters(args.resume_parameter_filters),
            resume_statuses=_coerce_status_filter(args.resume_status),
            resume_base_combination_ids=_parse_int_list(args.resume_base_combination_ids),
            resume_indices=_parse_int_list(args.resume_indices),
        )
        if not selected_rows:
            raise ValueError("No rows matched resume filters.")
        print(f"▶ Resume mode active: replaying {len(selected_rows)} row(s) from {args.resume_report}")
        combined = _select_combinations_for_resume(combined, selected_rows)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    repeat_count = args.repeat
    report_prefix = args.report_prefix
    if report_prefix == "implicit_grid_search":
        # Collect parameter keys that varied across combinations
        keys = set()
        for combo in combined:
            for k in combo.get("parameters_used", {}):
                # Use last segment after dot for brevity
                keys.add(k.split(".")[-1])
        key_list = sorted(keys)
        if key_list:
            slug = "_".join(key_list)
            # Limit length to keep filenames reasonable
            if len(slug) > 64:
                import hashlib

                slug_hash = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:8]
                slug = "_".join(key_list[:6]) + f"_{slug_hash}"
            report_prefix = f"implicit_grid__{slug}"
        else:
            report_prefix = "implicit_grid__no_params"

    total_runs = len(combined) * repeat_count
    if repeat_count > 1:
        print(
            f"📊 Implicit grid search: {len(combined)} combinations detected "
            f"(total runs: {total_runs}, repeat={repeat_count})"
        )
    else:
        print(f"📊 Implicit grid search: {len(combined)} combinations detected")

    results: list[dict[str, Any]] = []
    last_paths: dict[str, str] | None = None
    global_run_id = 0
    for combo in combined:
        cid = combo["combination_id"]
        params_used = combo["parameters_used"]
        for repeat_index in range(repeat_count):
            run_id_for_combo = global_run_id
            repeat_note = ""
            if repeat_count > 1:
                repeat_note = f" (repeat {repeat_index + 1}/{repeat_count})"
            print(f"\n▶ Running combination {cid}{repeat_note}: {params_used}")
            run_title_override = None
            if args.run_title:
                run_title_override = _format_run_title(
                    args.run_title,
                    {
                        "combo_id": cid,
                        "base_combo_id": cid,
                        "repeat_index": repeat_index,
                        "repeat_number": repeat_index + 1,
                        "repeat_count": repeat_count,
                        "run_index": run_id_for_combo,
                    },
                )
            run_meta = run_single_combination(
                combo["model_settings"], run_id_for_combo, combo["augmentation_config"], run_title=run_title_override
            )
            run_meta["parameters_used"] = params_used
            if combo.get("source_run_id") is not None:
                run_meta["source_run_id"] = combo["source_run_id"]
            if run_title_override and not run_meta.get("run_title"):
                run_meta["run_title"] = run_title_override
            run_meta["base_combination_id"] = cid
            if repeat_count > 1:
                run_meta["repeat_index"] = repeat_index
            print(
                "   ↳ Status: "
                f"{run_meta['status']} | Score: {run_meta['score']} | "
                f"Duration: {run_meta['duration_sec']:.1f}s"
            )
            if run_meta.get("error"):
                print(f"   ⚠ Error: {run_meta['error']}")
            results.append(run_meta)
            global_run_id += 1

            last_paths = write_reports(args.title, run_id, results, report_prefix)
            if last_paths:
                print(f"   📝 Report updated: {last_paths['html']}")

    if last_paths:
        print(f"\n📝 Reports written: {last_paths['html']} | {last_paths['json']}")
    # Simple best summary
    successful = [r for r in results if r["status"] == "success" and isinstance(r.get("score"), dict)]
    best = None
    if successful:
        # Exact score is primary; pixel accuracy only breaks ties or fills
        # missing score fields. A 0-correct high-pixel run should not outrank
        # a lower-pixel run that solved at least one item.
        best = max(
            successful,
            key=lambda r: (
                r["score"].get("top2_score")
                if r["score"].get("top2_score") is not None
                else float("-inf"),
                r["score"].get("top_max_score")
                if r["score"].get("top_max_score") is not None
                else float("-inf"),
                r["score"].get("top1_score")
                if r["score"].get("top1_score") is not None
                else float("-inf"),
                r["score"].get("pixel_acc_top2")
                if r["score"].get("pixel_acc_top2") is not None
                else float("-inf"),
            ),
        )
        scores = best["score"]
        base_cid = best.get("base_combination_id", best["combination_id"])
        repeat_idx = best.get("repeat_index")
        if repeat_count > 1 and repeat_idx is not None:
            repeat_msg = f", repeat {repeat_idx + 1}"
        else:
            repeat_msg = ""
        print(f"🏆 Best combination: run {best['combination_id']} (base {base_cid}{repeat_msg})")
        print(f"   Top-2: {scores.get('top2_score', 0):.4f} | Top-1: {scores.get('top1_score', 0):.4f}")
        print(
            "   Pixel Acc (Top-2): "
            f"{scores.get('pixel_acc_top2', 0):.4f} | "
            f"Pixel Acc (Top-1): {scores.get('pixel_acc_top1', 0):.4f}"
        )
        num_cases = scores.get("num_test_cases", 0)
        total_cases = scores.get("total_tasks")
        attempted_percentage = scores.get("attempted_percentage")
        if total_cases and attempted_percentage is not None:
            case_summary = f"{num_cases}/{total_cases} attempted ({attempted_percentage:.1f}%)"
        else:
            case_summary = str(num_cases)
        print(f"   Test Cases: {case_summary} | Params: {best['parameters_used']}")
        if best.get('run_title'):
            print(f"   Run Title: {best['run_title']}")
        if best.get('run_id'):
            print(f"   Run ID: {best['run_id']}")


if __name__ == "__main__":
    main()
