#!/usr/bin/env python3
"""
Implicit grid search for comparing NVARC Qwen notebook runner vs internal pipeline.

Defaults use the full test-mode item counts so the two pipelines can be compared
without the 1-item repro shortcut.

Examples:
  python scripts/nvarc_qwen_grid_search.py --dry-run
  python scripts/nvarc_qwen_grid_search.py --max-seq-length 4096
  python scripts/nvarc_qwen_grid_search.py --task-ids task_10 --train-augs 1 --eval-augs 1
  python scripts/nvarc_qwen_grid_search.py --task-ids task_10 --ttt-items 1 --inference-items 1
  python scripts/nvarc_qwen_grid_search.py --task-ids task_10 --dfs-min-prob 0.15,0.2 --rerank-candidates 2,4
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


def _parse_float_list(raw: str) -> list[float]:
    return _parse_csv_list(raw, float)


def _parse_aug_mode_list(raw: str) -> list[str]:
    values = _parse_csv_list(raw, str)
    normalized: list[str] = []
    for value in values:
        lowered = value.strip().lower()
        if lowered in ("nvarc", "notebook", "notebook_augs", "nvarc_augs"):
            normalized.append("nvarc")
            continue
        if lowered in ("generic", "internal", "internal_augs", "generic_augs"):
            normalized.append("generic")
            continue
        raise ValueError(
            f"Unsupported aug mode '{value}'. Expected one of: nvarc, generic."
        )
    return normalized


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
    parser = argparse.ArgumentParser(description="NVARC Qwen notebook-vs-internal grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_pipeline_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Notebook Runner vs Internal Pipeline",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="NVARC Grid {combo_id}",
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
        default=10,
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
        help="TEST_MODE_TTT_ITEMS override",
    )
    parser.add_argument(
        "--inference-items",
        type=int,
        default=200,
        help="TEST_MODE_INFERENCE_ITEMS override",
    )
    parser.add_argument(
        "--train-augs",
        default="1",
        help="Comma-separated train aug counts to sweep",
    )
    parser.add_argument(
        "--eval-augs",
        default="1",
        help="Comma-separated eval aug counts to sweep",
    )
    parser.add_argument(
        "--dfs-min-prob",
        default="0.2",
        help="Comma-separated dfs_min_prob values to sweep for internal notebook_dfs inference",
    )
    parser.add_argument(
        "--rerank-candidates",
        default="4",
        help="Comma-separated rerank-candidate counts to sweep",
    )
    parser.add_argument(
        "--internal-aug-modes",
        default="nvarc,generic",
        help="Comma-separated internal-pipeline aug modes to compare: nvarc,generic",
    )
    parser.add_argument(
        "--group-sizes",
        default="all,1",
        help="Comma-separated task group sizes to compare. Use 'all' for one global scope.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="NVARC max sequence length override for the rerun.",
    )
    return parser


ARGS, UNKNOWN = _build_parser().parse_known_args()

# Force the NVARC config before importing config/main.
os.environ["MODEL_CONFIG_MODULES"] = "nvarc_qwen3_4b"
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
from src.modules.config.grid_search import GRID_ZIP_KEY


def setup_grid(args: argparse.Namespace) -> None:
    train_augs = _parse_int_list(args.train_augs)
    eval_augs = _parse_int_list(args.eval_augs)
    dfs_min_prob = _parse_float_list(args.dfs_min_prob)
    rerank_candidates = _parse_int_list(args.rerank_candidates)
    internal_aug_modes = _parse_aug_mode_list(args.internal_aug_modes)
    group_sizes = _parse_group_size_list(args.group_sizes)

    runner_modes = [True] + ([False] * len(internal_aug_modes))
    training_aug_modes = [True] + [mode == "nvarc" for mode in internal_aug_modes]
    inference_aug_modes = [True] + [mode == "nvarc" for mode in internal_aug_modes]

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up grid for model: {model_path}")
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})

        max_generation_length = int(
            inference.get("max_generation_length")
            or general.get("max_generation_length")
            or general.get("max_target_length")
            or 931
        )
        max_seq_length = max(int(args.max_seq_length), max_generation_length + 1)
        max_input_length = max(256, max_seq_length - max_generation_length)

        general["use_notebook_runner"] = runner_modes
        general["max_length"] = max_seq_length
        general["max_input_length"] = max_input_length

        # Keep internal-path reload behavior aligned with the notebook-faithful fixes.
        inference["disable_unsloth_import"] = False
        inference["max_length"] = max_seq_length

        training["nvarc_use_notebook_aug_counts"] = training_aug_modes
        training["nvarc_notebook_train_augs"] = _value_or_list(train_augs)
        training["task_group_size"] = _value_or_list(group_sizes)
        training["max_length"] = max_seq_length
        inference["nvarc_use_notebook_aug_counts"] = inference_aug_modes
        inference["nvarc_notebook_eval_augs"] = _value_or_list(eval_augs)
        inference["dfs_min_prob"] = _value_or_list(dfs_min_prob)
        inference["nvarc_notebook_rerank_candidates"] = _value_or_list(rerank_candidates)
        settings[GRID_ZIP_KEY] = [
            [
                "general.use_notebook_runner",
                "training.nvarc_use_notebook_aug_counts",
                "inference.nvarc_use_notebook_aug_counts",
            ]
        ]

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(combo: dict[str, object]) -> str:
    params = combo.get("parameters_used", {}) if isinstance(combo, dict) else {}
    model_settings = combo.get("model_settings", {}) if isinstance(combo, dict) else {}
    concrete_model_cfg = next(iter(model_settings.values()), {}) if isinstance(model_settings, dict) else {}
    general_cfg = concrete_model_cfg.get("general", {}) if isinstance(concrete_model_cfg, dict) else {}
    training_cfg = concrete_model_cfg.get("training", {}) if isinstance(concrete_model_cfg, dict) else {}
    inference_cfg = concrete_model_cfg.get("inference", {}) if isinstance(concrete_model_cfg, dict) else {}

    runner_value = params.get("general.use_notebook_runner", general_cfg.get("use_notebook_runner", False))
    runner_label = "notebook_runner" if bool(runner_value) else "internal_pipeline"
    training_uses_nvarc_augs = params.get(
        "training.nvarc_use_notebook_aug_counts",
        training_cfg.get("nvarc_use_notebook_aug_counts", True),
    )
    inference_uses_nvarc_augs = params.get(
        "inference.nvarc_use_notebook_aug_counts",
        inference_cfg.get("nvarc_use_notebook_aug_counts", True),
    )
    if bool(runner_value):
        aug_label = "notebook_augs"
    else:
        aug_label = (
            "nvarc_augs"
            if bool(training_uses_nvarc_augs) and bool(inference_uses_nvarc_augs)
            else "generic_augs"
        )
    train_augs = params.get("training.nvarc_notebook_train_augs", training_cfg.get("nvarc_notebook_train_augs"))
    task_group_size = params.get("training.task_group_size", training_cfg.get("task_group_size"))
    group_label = "all_tasks" if task_group_size in (None, "", 0) else f"group_{task_group_size}"
    max_seq_length = params.get("general.max_length", general_cfg.get("max_length"))
    eval_augs = params.get("inference.nvarc_notebook_eval_augs", inference_cfg.get("nvarc_notebook_eval_augs"))
    dfs_min_prob = params.get("inference.dfs_min_prob", inference_cfg.get("dfs_min_prob"))
    rerank_candidates = params.get(
        "inference.nvarc_notebook_rerank_candidates",
        inference_cfg.get("nvarc_notebook_rerank_candidates"),
    )
    return (
        f"{runner_label}"
        f" | augs={aug_label}"
        f" | scope={group_label}"
        f" | max_seq={max_seq_length}"
        f" | train_augs={train_augs}"
        f" | eval_augs={eval_augs}"
        f" | dfs_min_prob={dfs_min_prob}"
        f" | rerank_candidates={rerank_candidates}"
    )


def _is_supported_combo(combo: dict[str, object]) -> tuple[bool, str | None]:
    return True, None


def main() -> None:
    print("🚀 NVARC Qwen Notebook vs Internal Grid Search")
    print("=" * 70)
    if ARGS.task_ids.strip():
        print(f"Task IDs: {ARGS.task_ids}")
    else:
        print("Task IDs: <auto sample>")
    print(
        "Test-mode overrides: "
        f"num_tasks={ARGS.num_tasks}, sample_seed={ARGS.sample_seed}, "
        f"ttt_items={ARGS.ttt_items}, inference_items={ARGS.inference_items}, "
        f"max_seq_length={ARGS.max_seq_length}"
    )

    setup_grid(ARGS)

    from src.modules.config import expand_model_configurations

    combos = expand_model_configurations(CFG.MODEL_SETTINGS)
    filtered_out: list[tuple[dict[str, object], str]] = []
    supported_combos: list[dict[str, object]] = []
    for combo in combos:
        supported, reason = _is_supported_combo(combo)
        if supported:
            supported_combos.append(combo)
        else:
            filtered_out.append((combo, reason or "unsupported"))
    combos = supported_combos
    if ARGS.max_combinations is not None:
        combos = combos[: ARGS.max_combinations]

    print(f"📊 Detected {len(combos)} combinations.")
    for combo in combos:
        label = _combo_label(combo)
        print(f"  Combination {combo['combination_id']} ({label}): {combo['parameters_used']}")
    if filtered_out:
        print(f"⚠️ Skipped {len(filtered_out)} unsupported combination(s):")
        for combo, reason in filtered_out:
            print(f"  Combination {combo['combination_id']} ({_combo_label(combo)}): {reason}")

    if ARGS.dry_run:
        print("\n✅ Dry run complete. No runs executed.")
        return

    print("\n▶ Starting grid search...")
    sys.argv = [sys.argv[0]] + UNKNOWN
    sys.argv.extend(
        [
            "--report-prefix",
            ARGS.report_prefix,
            "--title",
            ARGS.title,
            "--repeat",
            str(ARGS.repeat),
            "--run-title",
            ARGS.run_title,
        ]
    )
    if ARGS.max_combinations is not None:
        sys.argv.extend(["--max-combinations", str(ARGS.max_combinations)])
    runner.main()


if __name__ == "__main__":
    main()
