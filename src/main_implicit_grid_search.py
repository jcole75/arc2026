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
import time
import traceback
from typing import Any

from .modules import config as config_mod
from .modules.config import (
    expand_augmentation_configurations,
    expand_model_configurations,
)
from .modules.implicit_grid_reporting import (
    extract_score_from_latest_run,
    extract_scoring_summary_from_latest_run,
    find_latest_run_log,
    write_reports,
)
from .modules.scoring import get_solutions_path, score_submission


class _RunTitleSafeDict(dict):
    def __missing__(self, key: str) -> str:
        return '{' + key + '}'


def _format_run_title(template: str, metadata: dict[str, Any]) -> str:
    try:
        return template.format_map(_RunTitleSafeDict(metadata))
    except Exception:
        return template


def run_single_combination(
    expanded_settings: dict[str, Any],
    combination_id: int,
    aug_settings: dict[str, Any] | None = None,
    run_title: str | None = None,
) -> dict[str, Any]:
    """Run one configuration combination, returning metadata dict."""
    # Backup original
    original = copy.deepcopy(config_mod.MODEL_SETTINGS)
    original_aug = copy.deepcopy(config_mod.AUGMENTATION_CONFIG)
    original_title = getattr(config_mod, "RUN_TITLE", None)
    config_mod.MODEL_SETTINGS.clear()
    for k, v in expanded_settings.items():
        config_mod.MODEL_SETTINGS[k] = v
    if aug_settings is not None:
        # Mutate in place to preserve references held by other modules
        config_mod.AUGMENTATION_CONFIG.clear()
        for k, v in aug_settings.items():
            config_mod.AUGMENTATION_CONFIG[k] = v

    if run_title is not None:
        config_mod.RUN_TITLE = run_title

    min_mtime: float | None = None
    prev_log_path = find_latest_run_log()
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
    submission_path = None
    try:
        # Reload main to ensure fresh globals inside main module if needed
        main_module = importlib.import_module("src.main")
        importlib.reload(main_module)
        # Execute
        if hasattr(main_module, "main"):
            main_module.main()
        else:
            raise RuntimeError("src.main.main not found")
        # Try extracting heuristic score from logs first (fallback)
        log_score = extract_score_from_latest_run()
        # Submission location (heuristic)
        submission_path = getattr(config_mod, "SUBMISSION_PATH", None) or "/kaggle/working/submission.json"

        # Calculate proper ARC scores using the same scoring system as main pipeline
        if submission_path and os.path.exists(submission_path):
            # Load submission to get the actual tasks that were processed
            with open(submission_path) as f:
                submission_data = json.load(f)

            # Resolve a solutions file that matches the active data path
            data_paths: list[str | None] = [
                getattr(config_mod, "DATA_PATH", None),
            ]
            try:
                resolved_data_path = config_mod.get_data_path()
            except Exception:
                resolved_data_path = None
            if resolved_data_path and resolved_data_path not in data_paths:
                data_paths.append(resolved_data_path)

            candidate_paths: list[str] = []
            for dp in data_paths:
                if not dp:
                    continue
                candidate = get_solutions_path(dp)
                if candidate:
                    candidate_paths.append(candidate)
            default_solutions = os.path.join("data", "arc-agi-1-5_solutions.json")
            if default_solutions not in candidate_paths:
                candidate_paths.append(default_solutions)

            base_solutions_path = next((p for p in candidate_paths if os.path.exists(p)), None)

            if base_solutions_path:
                # Load full solutions and filter to only the tasks in submission
                with open(base_solutions_path) as f:
                    full_solutions_data = json.load(f)

                # Create filtered solutions file with only tasks that have non-placeholder predictions
                filtered_solutions_data = {}
                placeholder_prediction = [{"attempt_1": [[0]], "attempt_2": [[0]]}]

                for task_key, task_predictions in submission_data.items():
                    # Skip tasks with placeholder predictions (all [[0]] attempts)
                    if task_predictions != placeholder_prediction and task_key in full_solutions_data:
                        filtered_solutions_data[task_key] = full_solutions_data[task_key]

                # If no tasks have real predictions, use a small subset to avoid empty scoring
                if not filtered_solutions_data:
                    task_keys = list(submission_data.keys())
                    num_tasks_to_score = min(len(task_keys), getattr(config_mod, "TEST_MODE_NUM_TASKS", 10))
                    for i in range(num_tasks_to_score):
                        task_key = task_keys[i]
                        if task_key in full_solutions_data:
                            filtered_solutions_data[task_key] = full_solutions_data[task_key]

                # Write filtered solutions to temporary file
                solutions_path = f"{base_solutions_path}.filtered"
                with open(solutions_path, "w") as f:
                    json.dump(filtered_solutions_data, f)

                # The scoring function has a bug where it parses task_N as 'task' + N,
                # but both submission and solutions use task_N format.
                # Create temporary files with hex-like IDs to avoid the parsing issue
                solutions_data = filtered_solutions_data

                # Create mapping from task_N to hex-like IDs
                hex_mapping = {}
                temp_submission = {}
                temp_solutions = {}

                for i, task_key in enumerate(sorted(submission_data.keys()), 1):
                    hex_id = f"temp{i:08d}"  # temp00000001, temp00000002, etc.
                    hex_mapping[task_key] = hex_id

                    if task_key in submission_data:
                        temp_submission[hex_id] = submission_data[task_key]
                    if task_key in solutions_data:
                        temp_solutions[hex_id] = solutions_data[task_key]

                # Write temporary files
                temp_submission_path = submission_path + ".hextemp"
                temp_solutions_path = solutions_path + ".hextemp"

                with open(temp_submission_path, "w") as f:
                    json.dump(temp_submission, f)
                with open(temp_solutions_path, "w") as f:
                    json.dump(temp_solutions, f)

                attempted_task_keys = list(temp_submission.keys())

                # Use the proper scoring function
                scoring_results = score_submission(temp_submission_path, temp_solutions_path, attempted_task_keys)

                # Clean up temporary files
                if os.path.exists(temp_submission_path):
                    os.remove(temp_submission_path)
                if os.path.exists(temp_solutions_path):
                    os.remove(temp_solutions_path)
                if os.path.exists(solutions_path):  # Clean up filtered solutions file
                    os.remove(solutions_path)

                if "error" not in scoring_results:
                    # Extract the overall scores that match the main pipeline reporting
                    stats = scoring_results.get("overall_stats", {})
                    score = {
                        "top1_score": stats.get("overall_top1_score", 0.0),
                        "top2_score": stats.get("overall_top2_score", 0.0),
                        "top_max_score": stats.get("overall_top_max_score", 0.0),
                        "pixel_acc_top1": stats.get("overall_pixel_accuracy_top1", 0.0),
                        "pixel_acc_top2": stats.get("overall_pixel_accuracy_top2", 0.0),
                        "num_test_cases": stats.get("total_tasks", 0),
                    }
                else:
                    # Fallback to log-based score if scoring failed
                    score = {"top1_score": log_score} if log_score is not None else None
            else:
                print("⚠️ No matching solutions file found; skipping detailed scoring.")
                # Fallback to log-based score if solutions not found
                score = {"top1_score": log_score} if log_score is not None else None
        else:
            # Fallback to log-based score if available
            score = {"top1_score": log_score} if log_score is not None else None

        log_summary = extract_scoring_summary_from_latest_run(min_mtime=min_mtime)
        if log_summary:
            stats = log_summary.get("overall_stats")
            if isinstance(stats, dict) and stats:
                score = {
                    "top1_score": stats.get("overall_top1_score", 0.0),
                    "top2_score": stats.get("overall_top2_score", 0.0),
                    "top_max_score": stats.get("overall_top_max_score", 0.0),
                    "pixel_acc_top1": stats.get("overall_pixel_accuracy_top1", 0.0),
                    "pixel_acc_top2": stats.get("overall_pixel_accuracy_top2", 0.0),
                    "num_test_cases": stats.get("total_tasks", 0),
                }
            run_meta_run_id = log_summary.get("run_id") or run_meta_run_id
            run_meta_run_title = log_summary.get("run_title") or run_meta_run_title
            submission_path = log_summary.get("submission_path", submission_path)
    except Exception as e:
        status = "failed"
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        # Restore original settings so next run gets a clean base
        config_mod.MODEL_SETTINGS.clear()
        for k, v in original.items():
            config_mod.MODEL_SETTINGS[k] = v
        # Restore augmentation config
        config_mod.AUGMENTATION_CONFIG.clear()
        for k, v in original_aug.items():
            config_mod.AUGMENTATION_CONFIG[k] = v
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
        "submission_path": submission_path,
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

    if args.max_combinations is not None:
        combined = combined[: args.max_combinations]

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
        # Prefer top2_score; fallback to pixel_acc_top2 if top2 unavailable
        best = max(
            successful,
            key=lambda r: r["score"]["top2_score"]
            if r["score"].get("top2_score", 0) > 0
            else r["score"].get("pixel_acc_top2", 0),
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
        print(f"   Test Cases: {scores.get('num_test_cases', 0)} | Params: {best['parameters_used']}")
        if best.get('run_title'):
            print(f"   Run Title: {best['run_title']}")
        if best.get('run_id'):
            print(f"   Run ID: {best['run_id']}")


if __name__ == "__main__":
    main()
