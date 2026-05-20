#!/usr/bin/env python3
"""
Implicit grid search for comparing notebook-global Qwen vLLM modes.

This keeps the notebook-faithful global runner fixed and compares:
  - raw_vllm: raw vLLM candidate ordering without notebook post-scoring
  - nvarc_rerank: current vLLM generation + notebook scoring/reranking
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


def _parse_mode_list(raw: str) -> list[str]:
    aliases = {
        "raw": "raw_vllm",
        "raw_vllm": "raw_vllm",
        "beam": "raw_vllm",
        "beam_only": "raw_vllm",
        "rerank": "nvarc_rerank",
        "nvarc_rerank": "nvarc_rerank",
        "typical": "nvarc_rerank",
    }
    parsed: list[str] = []
    for value in _parse_csv_list(raw, str):
        normalized = aliases.get(value.strip().lower())
        if normalized is None:
            raise ValueError(
                f"Unsupported mode '{value}'. Expected one of: raw_vllm, nvarc_rerank."
            )
        parsed.append(normalized)
    return parsed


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


def _parse_rerank_score_mode_list(raw: str) -> list[str]:
    aliases = {
        "full": "full",
        "legacy": "full",
        "model": "full",
        "generation": "generation",
        "generated": "generation",
        "reuse_generation": "generation",
        "reuse_inference": "generation",
        "observed": "generation",
        "beam": "generation",
        "fast": "generation",
    }
    parsed: list[str] = []
    for value in _parse_csv_list(raw, str):
        normalized = aliases.get(value.strip().lower())
        if normalized is None:
            raise ValueError(
                f"Unsupported rerank score mode '{value}'. Expected one of: full, generation."
            )
        parsed.append(normalized)
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NVARC Qwen notebook-global vLLM mode grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_notebook_vllm_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Notebook Global vLLM Raw vs Rerank",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="NVARC Notebook vLLM Grid {combo_id}",
        help="Per-run RUN_TITLE template passed through to implicit runner",
    )
    parser.add_argument("--task-ids", default="", help="Optional comma-separated task ids for test-mode comparisons")
    parser.add_argument("--num-tasks", type=int, default=10, help="TEST_MODE_NUM_TASKS override")
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument("--ttt-items", type=int, default=200, help="TEST_MODE_TTT_ITEMS override")
    parser.add_argument("--inference-items", type=int, default=200, help="TEST_MODE_INFERENCE_ITEMS override")
    parser.add_argument("--train-augs", type=int, default=1, help="Notebook-style NVARC train aug count")
    parser.add_argument("--eval-augs", type=int, default=1, help="Notebook-style NVARC eval aug count")
    parser.add_argument(
        "--group-sizes",
        default="all",
        help="Comma-separated task group sizes to compare. Use 'all' for one global scope.",
    )
    parser.add_argument(
        "--modes",
        default="raw_vllm,nvarc_rerank",
        help="Comma-separated notebook vLLM modes: raw_vllm, nvarc_rerank",
    )
    parser.add_argument(
        "--num-guesses",
        type=int,
        default=2,
        help="Number of vLLM candidates to keep per prompt",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=4,
        help="Notebook scoring candidate limit for rerank mode",
    )
    parser.add_argument(
        "--rerank-aug-limit",
        type=int,
        default=0,
        help="Cap notebook rerank scoring to the first N augmentation views per candidate; 0 keeps all.",
    )
    parser.add_argument(
        "--rerank-score-batch-size",
        type=int,
        default=16,
        help="Batch size for notebook rerank scoring calls.",
    )
    parser.add_argument(
        "--rerank-score-modes",
        default="full,generation",
        help="Comma-separated KGmon score modes to sweep for rerank mode: full,generation.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="NVARC max sequence length override",
    )
    return parser


ARGS, UNKNOWN = _build_parser().parse_known_args()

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
    group_sizes = _parse_group_size_list(args.group_sizes)
    modes = _parse_mode_list(args.modes)
    rerank_score_modes = _parse_rerank_score_mode_list(args.rerank_score_modes)

    specs = []
    for mode in modes:
        if mode == "raw_vllm":
            specs.append(
                {
                    "backend": "vllm",
                    "rerank_enabled": False,
                    "selection_algorithm": "score_beam_only_probmul_3",
                    "rerank_candidates": max(1, int(args.num_guesses)),
                    "rerank_score_mode": "none",
                }
            )
        else:
            for rerank_score_mode in rerank_score_modes:
                specs.append(
                    {
                        "backend": "vllm",
                        "rerank_enabled": True,
                        "selection_algorithm": "score_kgmon",
                        "rerank_candidates": max(int(args.rerank_candidates), int(args.num_guesses)),
                        "rerank_score_mode": rerank_score_mode,
                    }
                )

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up notebook vLLM grid for model: {model_path}")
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

        general["use_notebook_runner"] = True
        general["max_length"] = max_seq_length
        general["max_input_length"] = max_input_length

        training["task_group_size"] = group_sizes[0] if len(group_sizes) == 1 else group_sizes
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = int(args.train_augs)
        training["max_length"] = max_seq_length

        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(args.eval_augs)
        inference["nvarc_notebook_global_inference_backend"] = [spec["backend"] for spec in specs]
        inference["nvarc_notebook_rerank_enabled"] = [spec["rerank_enabled"] for spec in specs]
        inference["nvarc_notebook_selection_algorithm"] = [spec["selection_algorithm"] for spec in specs]
        inference["nvarc_notebook_rerank_candidates"] = [spec["rerank_candidates"] for spec in specs]
        inference["nvarc_notebook_rerank_score_mode"] = [spec["rerank_score_mode"] for spec in specs]
        inference["nvarc_notebook_num_guesses"] = int(args.num_guesses)
        inference["nvarc_notebook_rerank_aug_limit"] = int(args.rerank_aug_limit)
        inference["nvarc_notebook_rerank_score_batch_size"] = int(args.rerank_score_batch_size)
        inference["max_length"] = max_seq_length
        inference["disable_unsloth_import"] = False

        settings[GRID_ZIP_KEY] = [
            [
                "inference.nvarc_notebook_global_inference_backend",
                "inference.nvarc_notebook_rerank_enabled",
                "inference.nvarc_notebook_selection_algorithm",
                "inference.nvarc_notebook_rerank_candidates",
                "inference.nvarc_notebook_rerank_score_mode",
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
    training_cfg = concrete_model_cfg.get("training", {}) if isinstance(concrete_model_cfg, dict) else {}
    inference_cfg = concrete_model_cfg.get("inference", {}) if isinstance(concrete_model_cfg, dict) else {}

    task_group_size = params.get("training.task_group_size", training_cfg.get("task_group_size"))
    group_label = "all_tasks" if task_group_size in (None, "", 0) else f"group_{task_group_size}"
    backend = params.get(
        "inference.nvarc_notebook_global_inference_backend",
        inference_cfg.get("nvarc_notebook_global_inference_backend", "vllm"),
    )
    rerank_enabled = bool(
        params.get(
            "inference.nvarc_notebook_rerank_enabled",
            inference_cfg.get("nvarc_notebook_rerank_enabled", True),
        )
    )
    selection_algorithm = params.get(
        "inference.nvarc_notebook_selection_algorithm",
        inference_cfg.get("nvarc_notebook_selection_algorithm", "score_kgmon"),
    )
    rerank_candidates = params.get(
        "inference.nvarc_notebook_rerank_candidates",
        inference_cfg.get("nvarc_notebook_rerank_candidates", 4),
    )
    rerank_aug_limit = params.get(
        "inference.nvarc_notebook_rerank_aug_limit",
        inference_cfg.get("nvarc_notebook_rerank_aug_limit", 0),
    )
    rerank_score_batch_size = params.get(
        "inference.nvarc_notebook_rerank_score_batch_size",
        inference_cfg.get("nvarc_notebook_rerank_score_batch_size", 16),
    )
    rerank_score_mode = params.get(
        "inference.nvarc_notebook_rerank_score_mode",
        inference_cfg.get("nvarc_notebook_rerank_score_mode", "full"),
    )
    mode_label = "raw_vllm" if not rerank_enabled else "nvarc_rerank"
    return (
        f"notebook_runner | backend={backend} | mode={mode_label} | scope={group_label}"
        f" | selection={selection_algorithm} | rerank_candidates={rerank_candidates}"
        f" | rerank_score_mode={rerank_score_mode}"
        f" | rerank_aug_limit={rerank_aug_limit or 'all'} | rerank_score_batch={rerank_score_batch_size}"
    )


def main() -> None:
    print("🚀 NVARC Qwen Notebook Global vLLM Grid Search")
    print("=" * 70)
    if ARGS.task_ids.strip():
        print(f"Task IDs: {ARGS.task_ids}")
    else:
        print("Task IDs: <auto sample>")
    print(
        "Test-mode overrides: "
        f"num_tasks={ARGS.num_tasks}, sample_seed={ARGS.sample_seed}, "
        f"ttt_items={ARGS.ttt_items}, inference_items={ARGS.inference_items}, "
        f"max_seq_length={ARGS.max_seq_length}, rerank_aug_limit={ARGS.rerank_aug_limit}, "
        f"rerank_score_batch_size={ARGS.rerank_score_batch_size}, "
        f"rerank_score_modes={ARGS.rerank_score_modes}"
    )

    setup_grid(ARGS)

    from src.modules.config import expand_model_configurations

    combos = expand_model_configurations(CFG.MODEL_SETTINGS)
    if ARGS.max_combinations is not None:
        combos = combos[: ARGS.max_combinations]

    print(f"📊 Detected {len(combos)} combinations.")
    for combo in combos:
        label = _combo_label(combo)
        print(f"  Combination {combo['combination_id']} ({label}): {combo['parameters_used']}")

    if ARGS.dry_run:
        print("\n✅ Dry run complete. No runs executed.")
        return

    print("\n▶ Starting notebook vLLM grid search...")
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
