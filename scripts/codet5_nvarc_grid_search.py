#!/usr/bin/env python3
"""
Grid search for comparing codet5_small standard pipeline vs seq2seq notebook-runner/NVARC.

Usage examples:
  python scripts/codet5_nvarc_grid_search.py --dry-run
  TEST_MODE=true TEST_MODE_NUM_TASKS=2 python scripts/codet5_nvarc_grid_search.py --max-combinations 2
"""

from __future__ import annotations

import argparse
import os
import sys

# Force codet5_small as the only configured model before importing config.
os.environ["MODEL_CONFIG_MODULES"] = "codet5_small"

from src.modules import config as CFG
from src import main_implicit_grid_search as runner


def setup_grid() -> None:
    """Configure a 2-way sweep: standard pipeline vs notebook-runner."""
    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up grid for model: {model_path}")
        general = settings.get("general", {})
        general["use_notebook_runner"] = [False, True]
        settings["general"] = general
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(params: dict[str, object]) -> str:
    if bool(params.get("general.use_notebook_runner", False)):
        return "nvarc_notebook_runner"
    return "standard_pipeline"


def main() -> None:
    parser = argparse.ArgumentParser(description="codet5_small standard-vs-NVARC grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="codet5_nvarc_grid_search_report",
        help="Base filename for the emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="CodeT5 Small: Standard Pipeline vs NVARC Notebook Runner",
        help="Title for the generated report",
    )
    args, unknown = parser.parse_known_args()

    print("🚀 CodeT5 Small Standard vs NVARC Grid Search")
    print("=" * 70)
    setup_grid()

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

    print("\n▶ Starting grid search...")
    sys.argv = [sys.argv[0]] + unknown
    sys.argv.extend(["--report-prefix", args.report_prefix, "--title", args.title, "--repeat", str(args.repeat)])
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
