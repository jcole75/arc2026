#!/usr/bin/env python3
"""
Implicit grid search for the NVARC Qwen notebook-global runner, comparing
standard loss against focal loss in one shared global TTT + inference pass.

Usage examples:
  python scripts/nvarc_qwen_global_focal_grid_search.py --dry-run
  TEST_MODE=true TEST_MODE_NUM_TASKS=2 python scripts/nvarc_qwen_global_focal_grid_search.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["MODEL_CONFIG_MODULES"] = "nvarc_qwen3_4b"


LOSS_COMPARISON_GROUP = [
    "loss_variant",
    "focal_gamma_scaling_enabled",
    "focal_gamma",
    "focal_alpha",
    "focal_gamma_start",
    "focal_gamma_end",
]


def _grid_groups_without_duplicates(existing_groups: object) -> list[list[str]]:
    groups: list[list[str]] = []
    for group in existing_groups or []:
        normalized = [str(item) for item in list(group)]
        if normalized == LOSS_COMPARISON_GROUP:
            continue
        groups.append(normalized)
    groups.append(list(LOSS_COMPARISON_GROUP))
    return groups


def setup_grid(args: argparse.Namespace) -> None:
    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up NVARC Qwen global focal grid for model: {model_path}")
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})
        ensembling = settings.get("ensembling", {})
        if not isinstance(general, dict):
            general = {}
        if not isinstance(training, dict):
            training = {}
        if not isinstance(inference, dict):
            inference = {}
        if not isinstance(ensembling, dict):
            ensembling = {}

        max_generation_length = int(
            inference.get("max_generation_length")
            or general.get("max_generation_length")
            or general.get("max_target_length")
            or 931
        )
        max_seq_length = max(int(args.max_seq_length), max_generation_length + 1)

        general["use_notebook_runner"] = True
        general["max_length"] = max_seq_length

        training["self_ensemble_count"] = 1
        training["task_group_size"] = None
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = int(args.train_augs)
        training["max_length"] = max_seq_length
        training["loss_variant"] = ["focal", "standard"]
        training["label_smoothing"] = 0.0
        training["focal_gamma_scaling_enabled"] = [False, bool(args.focal_gamma_scaling_enabled)]
        training["focal_gamma"] = [float(args.focal_gamma), float(args.focal_gamma)]
        training["focal_alpha"] = [float(args.focal_alpha), float(args.focal_alpha)]
        training["focal_gamma_start"] = [float(args.focal_gamma_start), float(args.focal_gamma_start)]
        training["focal_gamma_end"] = [float(args.focal_gamma_end), float(args.focal_gamma_end)]
        training["_grid_zip_groups"] = _grid_groups_without_duplicates(training.get("_grid_zip_groups"))

        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(args.eval_augs)
        inference["nvarc_notebook_global_inference_backend"] = "vllm"
        inference["disable_unsloth_import"] = False
        inference["max_length"] = max_seq_length

        ensembling["enable_self_ensemble"] = False

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        settings["ensembling"] = ensembling
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(params: dict[str, Any]) -> str:
    variant = str(params.get("training.loss_variant") or "standard").strip().lower()
    return f"nvarc_qwen_global_{variant}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NVARC Qwen notebook-global focal-vs-standard grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_global_focal_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Notebook-Global Standard vs Focal Loss",
        help="Title for the generated report",
    )
    parser.add_argument("--task-ids", default="", help="Optional comma-separated task ids for test-mode comparisons")
    parser.add_argument("--num-tasks", type=int, default=100, help="TEST_MODE_NUM_TASKS override")
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument("--ttt-items", type=int, default=200, help="TEST_MODE_TTT_ITEMS override")
    parser.add_argument("--inference-items", type=int, default=200, help="TEST_MODE_INFERENCE_ITEMS override")
    parser.add_argument("--train-augs", type=int, default=8, help="Notebook-global train aug count")
    parser.add_argument("--eval-augs", type=int, default=2, help="Notebook-global eval aug count")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="NVARC max sequence length override")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal gamma for the focal arm")
    parser.add_argument("--focal-alpha", type=float, default=0.25, help="Focal alpha for the focal arm")
    parser.add_argument(
        "--focal-gamma-scaling-enabled",
        action="store_true",
        help="Enable focal gamma scaling for the focal arm",
    )
    parser.add_argument("--focal-gamma-start", type=float, default=2.0, help="Focal gamma start value")
    parser.add_argument("--focal-gamma-end", type=float, default=2.0, help="Focal gamma end value")
    return parser


ARGS, UNKNOWN = _build_parser().parse_known_args()

os.environ["TEST_MODE"] = "true"
if ARGS.task_ids.strip():
    os.environ["TEST_MODE_TASK_IDS"] = ARGS.task_ids
else:
    os.environ.pop("TEST_MODE_TASK_IDS", None)
os.environ["TEST_MODE_NUM_TASKS"] = str(ARGS.num_tasks)
os.environ["TEST_MODE_SAMPLE_SEED"] = str(ARGS.sample_seed)
os.environ["TEST_MODE_TTT_ITEMS"] = str(ARGS.ttt_items)
os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(ARGS.inference_items)

from src.modules import config as CFG
from src import main_implicit_grid_search as runner


def main() -> None:
    args = ARGS

    print("🚀 NVARC Qwen Notebook-Global Focal Grid Search")
    print("=" * 70)
    if args.task_ids.strip():
        print(f"Task IDs: {args.task_ids}")
    else:
        print("Task IDs: <auto sample>")
    print(
        "Test-mode overrides: "
        f"num_tasks={args.num_tasks}, sample_seed={args.sample_seed}, "
        f"ttt_items={args.ttt_items}, inference_items={args.inference_items}, "
        f"max_seq_length={args.max_seq_length}"
    )
    setup_grid(args)

    from src.modules.config import expand_model_configurations

    combos = expand_model_configurations(CFG.MODEL_SETTINGS)
    if args.max_combinations is not None:
        combos = combos[: args.max_combinations]

    print(f"📊 Detected {len(combos)} combinations.")
    for combo in combos:
        label = _combo_label(combo.get("parameters_used", {}))
        print(f"  Combination {combo['combination_id']} ({label}): {combo['parameters_used']}")

    if args.dry_run:
        print("\n✅ Dry run complete. No runs executed.")
        return

    print("\n▶ Starting notebook-global focal grid search...")
    sys.argv = [sys.argv[0]] + UNKNOWN
    sys.argv.extend(["--report-prefix", args.report_prefix, "--title", args.title, "--repeat", str(args.repeat)])
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
