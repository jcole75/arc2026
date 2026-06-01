#!/usr/bin/env python3
"""Run CodeT5 hard100 support-cap implicit grids.

The standard pipeline treats ``training.target_total_ttt_items`` and
``inference.target_total_inference_items`` as per run/group targets. For
group-size-one hard100 runs, this launcher accepts total-equivalent budgets and
converts them to per-task targets before importing the project config.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HARD100 = PROJECT_ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_challenges.json"


def _parse_int_csv(raw: str) -> list[int]:
    values = [int(part.strip()) for part in str(raw or "").split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one comma-separated integer.")
    return values


def _model_module(model: str) -> str:
    normalized = str(model).strip().lower().replace("-", "_")
    if normalized in {"small", "codet5_small"}:
        return "codet5_small"
    if normalized in {"large", "codet5_large"}:
        return "codet5_large"
    raise ValueError(f"Unsupported model '{model}'. Expected small or large.")


def _model_label(model: str) -> str:
    return _model_module(model).removeprefix("codet5_")


def _load_task_ids(data_path: Path) -> list[str]:
    raw = json.loads(data_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Expected ARC challenge JSON object at {data_path}")
    return list(raw.keys())


def _count_test_items(data_path: Path, task_ids: list[str]) -> int:
    raw = json.loads(data_path.read_text())
    total = 0
    for task_id in task_ids:
        task = raw.get(task_id)
        if isinstance(task, dict):
            tests = task.get("test") or []
            total += len(tests) if isinstance(tests, list) else 0
    return total


def _per_group_target(total_items: int, task_count: int, group_size: int) -> int:
    if total_items <= 0:
        return 0
    if group_size <= 0:
        return int(total_items)
    group_count = max(1, math.ceil(task_count / group_size))
    return max(1, math.ceil(total_items / group_count))


def _set_default_env(name: str, value: str) -> None:
    os.environ.setdefault(name, value)


def _apply_env(args: argparse.Namespace, *, module_name: str, task_ids: list[str], per_group_ttt: int, per_group_inf: int) -> None:
    os.environ["MODEL_CONFIG_MODULES"] = module_name
    os.environ["PYTHONPATH"] = str(PROJECT_ROOT)
    os.environ["ARC_DATA_PATH"] = str(args.data_path)
    os.environ["DATA_PATH"] = str(args.data_path)
    os.environ["TEST_MODE"] = "true"
    os.environ["TEST_MODE_TASK_IDS"] = ",".join(task_ids)
    os.environ["TEST_MODE_NUM_TASKS"] = str(len(task_ids))
    os.environ["TEST_MODE_TTT_ITEMS"] = str(per_group_ttt)
    os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(per_group_inf)
    os.environ["GLOBAL_TTT_ENABLED"] = "true"
    os.environ["GROUP_SIZE"] = str(args.group_size)
    os.environ["SE"] = "1"
    os.environ["CODET5_PROMPT_FORMAT"] = "legacy"
    os.environ["CODET5_GENERATION_MODE"] = "standard"
    os.environ["CODET5_NVARC_NOTEBOOK_RERANK_ENABLED"] = "false"
    os.environ["CODET5_NVARC_NOTEBOOK_NUM_GUESSES"] = "2"
    os.environ["CODET5_SELF_TTT_ENABLED"] = "false"
    os.environ["CODET5_SYMBOLIC_FILTERS_ENABLED"] = "false"
    os.environ["CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED"] = "false"
    os.environ["CODET5_SYMBOLIC_FILTER_RULES"] = "zero_violation"
    os.environ["PRESERVE_FINETUNED_MODEL"] = "false"
    os.environ["ARC_SKIP_GIT_CHANGES_ARCHIVE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = os.environ.get("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    os.environ["TOKENIZERS_PARALLELISM"] = os.environ.get("TOKENIZERS_PARALLELISM", "false")

    if args.log_dir:
        os.environ["ARC_LOG_DIR"] = str(args.log_dir)
        os.environ["ARC_TRAINING_LOG_DIR"] = str(args.log_dir / "training_logs")
        os.environ["RELOAD_PATH"] = str(args.log_dir / "model_fine_tuned")

    if _model_label(args.model) == "small":
        if "CODET5_SMALL_MODEL_PATH" not in os.environ and Path("/kaggle/input/codet5_small").is_dir():
            os.environ["CODET5_SMALL_MODEL_PATH"] = "/kaggle/input/codet5_small"
        _set_default_env("CODET5_EVAL_BATCH_SIZE", "64")
    else:
        if "CODET5_LARGE_MODEL_PATH" not in os.environ and Path("/kaggle/input/codet5-large").is_dir():
            os.environ["CODET5_LARGE_MODEL_PATH"] = "/kaggle/input/codet5-large"
        _set_default_env("CODET5_EVAL_BATCH_SIZE", "8")
        _set_default_env("CODET5_USE_BF16_TRAINING", "true")
        _set_default_env("CODET5_USE_FP16_TRAINING", "false")

    _set_default_env("CODET5_PREVIEW_INTERVAL_BATCHES", "25")
    _set_default_env("CODET5_PREVIEW_MAX_SAMPLES", "1")
    _set_default_env("CODET5_PREVIEW_SHOW_TERMINAL_GRID", "true")


def _configure_grid(cfg: Any, args: argparse.Namespace, support_pairs: list[int], per_group_ttt: int, per_group_inf: int) -> None:
    for model_path, settings in list(cfg.MODEL_SETTINGS.items()):
        if not isinstance(settings, dict):
            continue
        general = settings.setdefault("general", {})
        training = settings.setdefault("training", {})
        inference = settings.setdefault("inference", {})
        ensembling = settings.setdefault("ensembling", {})

        general["use_notebook_runner"] = False
        general["ttt_enabled"] = True
        general["airv_enabled"] = True

        training["self_ensemble_count"] = 1
        training["task_group_size"] = int(args.group_size)
        training["target_total_ttt_items"] = per_group_ttt
        training["max_support_pairs"] = list(support_pairs)
        if isinstance(training.get("deduplicate_ttt_keys"), list):
            training["deduplicate_ttt_keys"] = True

        inference["target_total_inference_items"] = per_group_inf
        inference["max_support_pairs"] = list(support_pairs)

        ensembling["reuse_finetuned_base_between_groups"] = False

        zip_groups = settings.get("_grid_zip_groups")
        if not isinstance(zip_groups, list):
            zip_groups = []
        support_zip = ["training.max_support_pairs", "inference.max_support_pairs"]
        if support_zip not in zip_groups:
            zip_groups.append(support_zip)
        settings["_grid_zip_groups"] = zip_groups
        cfg.MODEL_SETTINGS[model_path] = settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CodeT5 hard100 support-pair implicit grid")
    parser.add_argument("--model", required=True, choices=["small", "large", "codet5_small", "codet5_large"])
    parser.add_argument("--data-path", type=Path, default=DEFAULT_HARD100)
    parser.add_argument("--support-pairs", default="1,2")
    parser.add_argument("--total-ttt-items", type=int, required=True)
    parser.add_argument("--total-inference-items", type=int, required=True)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--report-prefix", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--run-title", default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--max-combinations", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args, unknown = _build_parser().parse_known_args()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    module_name = _model_module(args.model)
    label = _model_label(args.model)
    data_path = args.data_path.resolve()
    args.data_path = data_path
    task_ids = _load_task_ids(data_path)
    task_count = _count_test_items(data_path, task_ids)
    support_pairs = _parse_int_csv(args.support_pairs)
    per_group_ttt = _per_group_target(args.total_ttt_items, task_count, args.group_size)
    per_group_inf = _per_group_target(args.total_inference_items, task_count, args.group_size)

    if args.report_prefix is None:
        args.report_prefix = (
            f"hard100_codet5_{label}_support{args.support_pairs.replace(',', '_')}_"
            f"equiv{args.total_ttt_items}ttt_{args.total_inference_items}airv_g{args.group_size}"
        )
    if args.title is None:
        args.title = (
            f"ARC 1.5 Hard100 CodeT5 {label.title()} support {args.support_pairs} "
            f"equiv {args.total_ttt_items} TTT / {args.total_inference_items} AIRV"
        )
    if args.run_title is None:
        args.run_title = f"codet5_{label}_hard100_support_grid_" + "{combo_id}"

    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)

    _apply_env(args, module_name=module_name, task_ids=task_ids, per_group_ttt=per_group_ttt, per_group_inf=per_group_inf)

    from src.modules import config as cfg
    from src import main_implicit_grid_search as runner

    _configure_grid(cfg, args, support_pairs, per_group_ttt, per_group_inf)

    combos = cfg.expand_model_configurations(cfg.MODEL_SETTINGS)
    if args.max_combinations is not None:
        combos = combos[: args.max_combinations]

    print(
        f"CodeT5 {label} hard100 support grid: {len(combos)} combination(s), "
        f"group_size={args.group_size}, tasks={task_count}, "
        f"per_group_ttt={per_group_ttt}, per_group_airv={per_group_inf}"
    )
    print(f"  model_paths: {list(getattr(cfg, 'MODEL_PATHS', []))}")
    for combo in combos:
        print(f"  combination {combo['combination_id']}: {combo.get('parameters_used', {})}")

    if args.dry_run:
        return

    sys.argv = [sys.argv[0], *unknown]
    sys.argv.extend(["--report-prefix", args.report_prefix])
    sys.argv.extend(["--title", args.title])
    sys.argv.extend(["--run-title", args.run_title])
    if args.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(args.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
