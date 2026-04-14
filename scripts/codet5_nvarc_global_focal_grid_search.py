#!/usr/bin/env python3
"""
Implicit grid search for CodeT5 Small using the NVARC seq2seq notebook runner
in global-processing mode, comparing the current focal-loss setup against a
standard-loss control.

Usage examples:
  python scripts/codet5_nvarc_global_focal_grid_search.py --dry-run
  TEST_MODE=true TEST_MODE_NUM_TASKS=2 python scripts/codet5_nvarc_global_focal_grid_search.py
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

os.environ["MODEL_CONFIG_MODULES"] = "codet5_small"

from src.modules import config as CFG
from src import main_implicit_grid_search as runner


LOSS_COMPARISON_GROUP = [
    "loss_variant",
    "focal_gamma_scaling_enabled",
    "focal_gamma",
    "focal_alpha",
    "focal_gamma_start",
    "focal_gamma_end",
    "focal_dice_weight",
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


def setup_grid(*, train_augs: int = 8, eval_augs: int = 2) -> None:
    """Configure a 2-way sweep: notebook-global standard loss vs current focal loss."""
    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up notebook-global focal grid for model: {model_path}")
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

        current_variant = str(training.get("loss_variant") or "standard").strip().lower()
        if current_variant not in {"focal", "poly_focal"}:
            raise ValueError(
                "codet5_small focal A/B grid expects training.loss_variant to be 'focal' or 'poly_focal'."
            )

        focal_gamma = float(training.get("focal_gamma") or 2.0)
        focal_alpha = training.get("focal_alpha")
        focal_gamma_start = float(training.get("focal_gamma_start") or focal_gamma)
        focal_gamma_end = float(training.get("focal_gamma_end") or focal_gamma)
        focal_dice_weight = float(training.get("focal_dice_weight") or 0.0)
        focal_gamma_scaling_enabled = bool(training.get("focal_gamma_scaling_enabled", False))

        general["use_notebook_runner"] = True
        training["self_ensemble_count"] = 1
        training["task_group_size"] = None
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = int(train_augs)
        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(eval_augs)
        ensembling["enable_self_ensemble"] = False

        training["loss_variant"] = ["standard", current_variant]
        training["focal_gamma_scaling_enabled"] = [False, focal_gamma_scaling_enabled]
        training["focal_gamma"] = [focal_gamma, focal_gamma]
        training["focal_alpha"] = [focal_alpha, focal_alpha]
        training["focal_gamma_start"] = [focal_gamma_start, focal_gamma_start]
        training["focal_gamma_end"] = [focal_gamma_end, focal_gamma_end]
        training["focal_dice_weight"] = [focal_dice_weight, focal_dice_weight]
        training["_grid_zip_groups"] = _grid_groups_without_duplicates(training.get("_grid_zip_groups"))

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        settings["ensembling"] = ensembling
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(params: dict[str, Any]) -> str:
    variant = str(params.get("training.loss_variant") or "standard").strip().lower()
    return f"nvarc_global_{variant}"


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeT5 Small NVARC notebook-global focal-vs-standard grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="codet5_nvarc_global_focal_grid_search_report",
        help="Base filename for the emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="CodeT5 Small: NVARC Notebook-Global Standard vs Focal Loss",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--train-augs",
        type=int,
        default=8,
        help="Notebook-trace train augmentation count for the global runner",
    )
    parser.add_argument(
        "--eval-augs",
        type=int,
        default=2,
        help="Notebook-trace eval augmentation count for the global runner",
    )
    args, unknown = parser.parse_known_args()

    print("🚀 CodeT5 Small NVARC Notebook-Global Focal Grid Search")
    print("=" * 70)
    setup_grid(train_augs=args.train_augs, eval_augs=args.eval_augs)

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
    sys.argv = [sys.argv[0]] + unknown
    sys.argv.extend(["--report-prefix", args.report_prefix, "--title", args.title, "--repeat", str(args.repeat)])
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
