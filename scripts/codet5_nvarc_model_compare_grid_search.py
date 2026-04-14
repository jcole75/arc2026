#!/usr/bin/env python3
"""
Implicit grid-style comparison for CodeT5 Small base vs. the NVARC-finetuned checkpoint.

Each model path is run as its own combination using the same solve-time settings:
- internal seq2seq runner
- no pretraining hook
- configurable TTT / AIRV inference counts

Usage examples:
  python scripts/codet5_nvarc_model_compare_grid_search.py --dry-run
  python scripts/codet5_nvarc_model_compare_grid_search.py --test-mode --num-tasks 25
"""

from __future__ import annotations

import argparse
import copy
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _RunTitleSafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _format_run_title(template: str, metadata: dict[str, Any]) -> str:
    try:
        return template.format_map(_RunTitleSafeDict(metadata))
    except Exception:
        return template


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare CodeT5 Small base vs NVARC-finetuned checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each combination this many times")
    parser.add_argument(
        "--report-prefix",
        default="codet5_nvarc_model_compare_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="CodeT5 Small: Base vs NVARC-Finetuned",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        type=str,
        default=None,
        help=(
            "Optional template for RUN_TITLE. Available fields: "
            "{combo_id}, {base_combo_id}, {repeat_index}, {repeat_number}, {repeat_count}, {run_index}, {variant}"
        ),
    )
    parser.add_argument(
        "--ttt-items",
        type=int,
        default=50_000,
        help="Target total TTT items for each run",
    )
    parser.add_argument(
        "--inference-items",
        type=int,
        default=10_000,
        help="Target total AIRV / inference items for each run",
    )
    parser.add_argument("--test-mode", action="store_true", help="Enable TEST_MODE for faster comparisons")
    parser.add_argument("--task-ids", default="", help="Optional comma-separated task ids for test mode")
    parser.add_argument("--num-tasks", type=int, default=100, help="TEST_MODE_NUM_TASKS override")
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    return parser


def _apply_env_overrides(args: argparse.Namespace) -> None:
    os.environ["MODEL_CONFIG_MODULES"] = "codet5_small_nvarc_compare"
    os.environ["CODET5_NVARC_TTT_ITEMS"] = str(args.ttt_items)
    os.environ["CODET5_NVARC_INFERENCE_ITEMS"] = str(args.inference_items)

    if args.test_mode:
        os.environ["TEST_MODE"] = "true"
        os.environ["TEST_MODE_TTT_ITEMS"] = str(args.ttt_items)
        os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(args.inference_items)
        os.environ["TEST_MODE_NUM_TASKS"] = str(args.num_tasks)
        os.environ["TEST_MODE_SAMPLE_SEED"] = str(args.sample_seed)
        if args.task_ids.strip():
            os.environ["TEST_MODE_TASK_IDS"] = args.task_ids.strip()
        else:
            os.environ.pop("TEST_MODE_TASK_IDS", None)
    else:
        os.environ.pop("TEST_MODE", None)
        os.environ.pop("TEST_MODE_TTT_ITEMS", None)
        os.environ.pop("TEST_MODE_INFERENCE_ITEMS", None)
        os.environ.pop("TEST_MODE_NUM_TASKS", None)
        os.environ.pop("TEST_MODE_SAMPLE_SEED", None)
        os.environ.pop("TEST_MODE_TASK_IDS", None)


def _load_modules():
    cfg = importlib.import_module("src.modules.config")
    cfg = importlib.reload(cfg)
    runner = importlib.import_module("src.main_implicit_grid_search")
    runner = importlib.reload(runner)
    reporting = importlib.import_module("src.modules.implicit_grid_reporting")
    reporting = importlib.reload(reporting)
    return cfg, runner, reporting


def _build_combinations(cfg) -> list[dict[str, Any]]:
    combinations: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for model_path, settings in cfg.MODEL_SETTINGS.items():
        if model_path in seen_paths:
            raise ValueError(f"Duplicate model path in comparison config: {model_path}")
        seen_paths.add(model_path)

        general = settings.get("general", {}) if isinstance(settings, dict) else {}
        variant = str(general.get("grid_variant_name") or os.path.basename(model_path) or model_path).strip()
        per_model_combos = cfg.expand_model_configurations({model_path: copy.deepcopy(settings)})

        for model_combo in per_model_combos:
            params = {
                "model.variant": variant,
                "model.path": model_path,
            }
            params.update(model_combo.get("parameters_used", {}))
            combinations.append(
                {
                    "combination_id": len(combinations),
                    "model_settings": model_combo["model_settings"],
                    "augmentation_config": copy.deepcopy(cfg.AUGMENTATION_CONFIG),
                    "parameters_used": params,
                    "variant": variant,
                }
            )

    return combinations


def _pick_best(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    successful = [r for r in results if r.get("status") == "success" and isinstance(r.get("score"), dict)]
    if not successful:
        return None
    return max(
        successful,
        key=lambda r: r["score"]["top2_score"]
        if r["score"].get("top2_score", 0) > 0
        else r["score"].get("pixel_acc_top2", 0),
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")

    _apply_env_overrides(args)
    cfg, runner, reporting = _load_modules()

    combinations = _build_combinations(cfg)
    if args.max_combinations is not None:
        combinations = combinations[: args.max_combinations]

    print("🚀 CodeT5 Small Base vs NVARC-Finetuned Comparison")
    print("=" * 70)
    print(f"TTT items: {args.ttt_items} | Inference items: {args.inference_items}")
    if args.test_mode:
        if args.task_ids.strip():
            print(f"Test mode task ids: {args.task_ids}")
        else:
            print(f"Test mode sample: num_tasks={args.num_tasks}, sample_seed={args.sample_seed}")
    print(f"📊 Detected {len(combinations)} combinations.")
    for combo in combinations:
        print(f"  Combination {combo['combination_id']} ({combo['variant']}): {combo['parameters_used']}")

    if args.dry_run:
        print("\n✅ Dry run complete. No runs executed.")
        return

    run_id = time.strftime("%Y%m%d_%H%M%S")
    results: list[dict[str, Any]] = []
    last_paths: dict[str, str] | None = None
    global_run_id = 0

    for combo in combinations:
        cid = combo["combination_id"]
        params_used = combo["parameters_used"]
        variant = combo["variant"]
        for repeat_index in range(args.repeat):
            repeat_note = f" (repeat {repeat_index + 1}/{args.repeat})" if args.repeat > 1 else ""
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
                        "repeat_count": args.repeat,
                        "run_index": global_run_id,
                        "variant": variant,
                    },
                )

            run_meta = runner.run_single_combination(
                combo["model_settings"],
                global_run_id,
                combo["augmentation_config"],
                run_title=run_title_override,
            )
            run_meta["parameters_used"] = params_used
            run_meta["base_combination_id"] = cid
            if args.repeat > 1:
                run_meta["repeat_index"] = repeat_index
            if run_title_override and not run_meta.get("run_title"):
                run_meta["run_title"] = run_title_override

            print(
                "   ↳ Status: "
                f"{run_meta['status']} | Score: {run_meta['score']} | Duration: {run_meta['duration_sec']:.1f}s"
            )
            if run_meta.get("error"):
                print(f"   ⚠ Error: {run_meta['error']}")

            results.append(run_meta)
            global_run_id += 1

            last_paths = reporting.write_reports(args.title, run_id, results, args.report_prefix)
            if last_paths:
                print(f"   📝 Report updated: {last_paths['html']}")

    if last_paths:
        print(f"\n📝 Reports written: {last_paths['html']} | {last_paths['json']}")

    best = _pick_best(results)
    if best:
        scores = best["score"]
        base_cid = best.get("base_combination_id", best["combination_id"])
        repeat_idx = best.get("repeat_index")
        repeat_msg = f", repeat {repeat_idx + 1}" if args.repeat > 1 and repeat_idx is not None else ""
        print(f"🏆 Best combination: run {best['combination_id']} (base {base_cid}{repeat_msg})")
        print(f"   Top-2: {scores.get('top2_score', 0):.4f} | Top-1: {scores.get('top1_score', 0):.4f}")
        print(f"   Test Cases: {scores.get('num_test_cases', 0)} | Params: {best['parameters_used']}")
        if best.get("run_title"):
            print(f"   Run Title: {best['run_title']}")
        if best.get("run_id"):
            print(f"   Run ID: {best['run_id']}")


if __name__ == "__main__":
    main()
