#!/usr/bin/env python3
"""
Implicit grid search for CodeT5 Small using the seq2seq NVARC notebook runner
in grouped mode.

This is notebook-runner only. It is intended for comparing grouped scopes
(`all` vs `1`) and notebook aug counts, not for comparing against the standard
pipeline.

Examples:
  python scripts/codet5_nvarc_grouped_grid_search.py --dry-run
  python scripts/codet5_nvarc_grouped_grid_search.py --num-tasks 20 --group-sizes all,1
  python scripts/codet5_nvarc_grouped_grid_search.py --task-ids task_18,task_31 --group-sizes all
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_csv_list(raw: str, caster: Callable[[str], Any]) -> list[Any]:
    items = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return [caster(item) for item in items]


def _parse_int_list(raw: str) -> list[int]:
    return _parse_csv_list(raw, int)


def _parse_group_size_list(raw: str) -> list[int | None]:
    values = _parse_csv_list(raw, str)
    parsed: list[int | None] = []
    for value in values:
        lowered = value.strip().lower()
        if lowered in ("all", "global", "none", "full"):
            parsed.append(None)
            continue
        parsed.append(int(lowered))
    return parsed


def _value_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CodeT5 Small grouped NVARC notebook grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="codet5_nvarc_grouped_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="CodeT5 Small: Grouped NVARC Notebook Runner",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="CodeT5 Grouped NVARC {combo_id}",
        help="Per-run RUN_TITLE template passed through to implicit runner",
    )
    parser.add_argument(
        "--task-ids",
        default="",
        help="Optional comma-separated task ids for test-mode comparisons",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=20,
        help="TEST_MODE_NUM_TASKS override",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="TEST_MODE_SAMPLE_SEED override for deterministic task sampling",
    )
    parser.add_argument(
        "--ttt-items",
        type=int,
        default=200,
        help="TEST_MODE_TTT_ITEMS override for generic target counts",
    )
    parser.add_argument(
        "--inference-items",
        type=int,
        default=200,
        help="TEST_MODE_INFERENCE_ITEMS override for generic target counts",
    )
    parser.add_argument(
        "--train-augs",
        default="8",
        help="Comma-separated notebook train aug counts to sweep",
    )
    parser.add_argument(
        "--eval-augs",
        default="2",
        help="Comma-separated notebook eval aug counts to sweep",
    )
    parser.add_argument(
        "--group-sizes",
        default="all,1",
        help="Comma-separated task group sizes to compare. Use 'all' for one global scope.",
    )
    return parser


ARGS, UNKNOWN = _build_parser().parse_known_args()

os.environ["MODEL_CONFIG_MODULES"] = "codet5_small"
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


def setup_grid(args: argparse.Namespace) -> None:
    train_augs = _parse_int_list(args.train_augs)
    eval_augs = _parse_int_list(args.eval_augs)
    group_sizes = _parse_group_size_list(args.group_sizes)

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up grouped notebook grid for model: {model_path}")
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})

        general["use_notebook_runner"] = True
        training["task_group_size"] = _value_or_list(group_sizes)
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = _value_or_list(train_augs)
        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = _value_or_list(eval_augs)

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(params: dict[str, object]) -> str:
    group = params.get("training.task_group_size")
    scope = "all" if group is None else f"group_{group}"
    train_augs = params.get("training.nvarc_notebook_train_augs", "default")
    eval_augs = params.get("inference.nvarc_notebook_eval_augs", "default")
    return f"notebook_{scope}_train{train_augs}_eval{eval_augs}"


def main() -> None:
    args = ARGS
    print("🚀 CodeT5 Small Grouped NVARC Notebook Grid Search")
    print("=" * 70)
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

    print("\n▶ Starting grouped notebook grid search...")
    sys.argv = [sys.argv[0]] + UNKNOWN
    sys.argv.extend(
        [
            "--report-prefix",
            args.report_prefix,
            "--title",
            args.title,
            "--repeat",
            str(args.repeat),
            "--run-title",
            args.run_title,
        ]
    )
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
