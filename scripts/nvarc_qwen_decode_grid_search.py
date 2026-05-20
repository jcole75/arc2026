#!/usr/bin/env python3
"""
Implicit grid search for comparing internal Qwen decode strategies.

This isolates generation strategy and notebook-style post-scoring on the
internal pipeline without mixing in notebook-runner dispatch differences.

Default modes:
  - beam
  - beam_rerank
  - dfs
  - dfs_rerank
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


def _parse_decode_mode_list(raw: str) -> list[str]:
    aliases = {
        "beam": "beam",
        "beam_only": "beam",
        "beam_rerank": "beam_rerank",
        "beam+rerank": "beam_rerank",
        "beam_score": "beam_rerank",
        "dfs": "dfs",
        "dfs_only": "dfs",
        "dfs_rerank": "dfs_rerank",
        "dfs+rerank": "dfs_rerank",
        "dfs_score": "dfs_rerank",
    }
    parsed: list[str] = []
    for value in _parse_csv_list(raw, str):
        normalized = aliases.get(value.strip().lower())
        if normalized is None:
            raise ValueError(
                f"Unsupported decode mode '{value}'. Expected one of: beam, beam_rerank, dfs, dfs_rerank."
            )
        parsed.append(normalized)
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


def _value_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NVARC Qwen internal decode-mode grid search")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_decode_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Internal Decode Mode Comparison",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="NVARC Decode Grid {combo_id}",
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
        "--decode-modes",
        default="beam,beam_rerank,dfs,dfs_rerank",
        help="Comma-separated decode modes: beam, beam_rerank, dfs, dfs_rerank",
    )
    parser.add_argument("--beam-size", type=int, default=2, help="Beam size for beam-based modes")
    parser.add_argument("--return-sequences", type=int, default=2, help="Final returned sequences per prompt")
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=4,
        help="Notebook-scoring candidate limit when reranking is enabled",
    )
    parser.add_argument(
        "--dfs-min-prob",
        type=float,
        default=0.2,
        help="dfs_min_prob value for DFS-based modes",
    )
    parser.add_argument(
        "--rerank-score-modes",
        default="full,generation",
        help="Comma-separated KGmon score modes to sweep for DFS rerank mode: full,generation.",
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
    decode_modes = _parse_decode_mode_list(args.decode_modes)
    rerank_score_modes = _parse_rerank_score_mode_list(args.rerank_score_modes)

    mode_specs: dict[str, dict[str, Any]] = {
        "beam": {
            "generation_mode": "standard",
            "num_beams": max(1, int(args.beam_size)),
            "num_return_sequences": max(1, int(args.return_sequences)),
            "rerank_enabled": False,
            "rerank_candidates": max(1, min(int(args.beam_size), int(args.return_sequences))),
            "dfs_min_prob": None,
            "rerank_score_mode": "none",
        },
        "beam_rerank": {
            "generation_mode": "standard",
            "num_beams": max(1, int(args.beam_size)),
            "num_return_sequences": max(1, int(args.return_sequences)),
            "rerank_enabled": True,
            "rerank_candidates": max(int(args.rerank_candidates), int(args.return_sequences)),
            "dfs_min_prob": None,
        },
        "dfs": {
            "generation_mode": "nvarc_notebook_dfs",
            "num_beams": 1,
            "num_return_sequences": max(1, int(args.return_sequences)),
            "rerank_enabled": False,
            "rerank_candidates": max(1, int(args.return_sequences)),
            "dfs_min_prob": float(args.dfs_min_prob),
            "rerank_score_mode": "none",
        },
        "dfs_rerank": {
            "generation_mode": "nvarc_notebook_dfs",
            "num_beams": 1,
            "num_return_sequences": max(1, int(args.return_sequences)),
            "rerank_enabled": True,
            "rerank_candidates": max(int(args.rerank_candidates), int(args.return_sequences)),
            "dfs_min_prob": float(args.dfs_min_prob),
        },
    }
    specs: list[dict[str, Any]] = []
    for mode in decode_modes:
        base_spec = dict(mode_specs[mode])
        if not base_spec.get("rerank_enabled"):
            specs.append(base_spec)
            continue
        if base_spec.get("generation_mode") != "nvarc_notebook_dfs":
            base_spec["rerank_score_mode"] = "full"
            specs.append(base_spec)
            continue
        for rerank_score_mode in rerank_score_modes:
            spec = dict(base_spec)
            spec["rerank_score_mode"] = rerank_score_mode
            specs.append(spec)

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up decode grid for model: {model_path}")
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

        general["use_notebook_runner"] = False
        general["max_length"] = max_seq_length
        general["max_input_length"] = max_input_length

        training["task_group_size"] = _value_or_list(group_sizes)
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = int(args.train_augs)
        training["max_length"] = max_seq_length

        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(args.eval_augs)
        if len(specs) == 1:
            spec = specs[0]
            inference["generation_mode"] = spec["generation_mode"]
            inference["num_beams"] = spec["num_beams"]
            inference["num_return_sequences"] = spec["num_return_sequences"]
            inference["nvarc_notebook_rerank_enabled"] = spec["rerank_enabled"]
            inference["nvarc_notebook_rerank_candidates"] = spec["rerank_candidates"]
            inference["nvarc_notebook_rerank_score_mode"] = spec["rerank_score_mode"]
            inference["dfs_min_prob"] = spec["dfs_min_prob"]
        else:
            inference["generation_mode"] = [spec["generation_mode"] for spec in specs]
            inference["num_beams"] = [spec["num_beams"] for spec in specs]
            inference["num_return_sequences"] = [spec["num_return_sequences"] for spec in specs]
            inference["nvarc_notebook_rerank_enabled"] = [spec["rerank_enabled"] for spec in specs]
            inference["nvarc_notebook_rerank_candidates"] = [spec["rerank_candidates"] for spec in specs]
            inference["nvarc_notebook_rerank_score_mode"] = [spec["rerank_score_mode"] for spec in specs]
            inference["dfs_min_prob"] = [spec["dfs_min_prob"] for spec in specs]
        inference["temperature"] = 0.0
        inference["max_length"] = max_seq_length
        inference["disable_unsloth_import"] = False

        if len(specs) == 1:
            settings.pop(GRID_ZIP_KEY, None)
        else:
            settings[GRID_ZIP_KEY] = [
                [
                    "inference.generation_mode",
                    "inference.num_beams",
                    "inference.num_return_sequences",
                    "inference.nvarc_notebook_rerank_enabled",
                    "inference.nvarc_notebook_rerank_candidates",
                    "inference.nvarc_notebook_rerank_score_mode",
                    "inference.dfs_min_prob",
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

    generation_mode = str(
        params.get("inference.generation_mode", inference_cfg.get("generation_mode", "standard")) or "standard"
    ).strip().lower()
    num_beams = params.get("inference.num_beams", inference_cfg.get("num_beams", 1))
    rerank_enabled = bool(
        params.get(
            "inference.nvarc_notebook_rerank_enabled",
            inference_cfg.get("nvarc_notebook_rerank_enabled", False),
        )
    )
    rerank_candidates = params.get(
        "inference.nvarc_notebook_rerank_candidates",
        inference_cfg.get("nvarc_notebook_rerank_candidates", 0),
    )
    rerank_score_mode = params.get(
        "inference.nvarc_notebook_rerank_score_mode",
        inference_cfg.get("nvarc_notebook_rerank_score_mode", "full"),
    )
    dfs_min_prob = params.get("inference.dfs_min_prob", inference_cfg.get("dfs_min_prob"))
    task_group_size = params.get("training.task_group_size", training_cfg.get("task_group_size"))
    group_label = "all_tasks" if task_group_size in (None, "", 0) else f"group_{task_group_size}"

    if generation_mode == "nvarc_notebook_dfs":
        mode_label = "dfs"
    else:
        mode_label = f"beam_{num_beams}"
    if rerank_enabled:
        mode_label += f"+rerank_{rerank_candidates}"
        mode_label += f"_{rerank_score_mode}"
    else:
        mode_label += "+raw"

    return f"internal_pipeline | mode={mode_label} | scope={group_label} | dfs_min_prob={dfs_min_prob}"


def main() -> None:
    print("🚀 NVARC Qwen Internal Decode Grid Search")
    print("=" * 70)
    if ARGS.task_ids.strip():
        print(f"Task IDs: {ARGS.task_ids}")
    else:
        print("Task IDs: <auto sample>")
    print(
        "Test-mode overrides: "
        f"num_tasks={ARGS.num_tasks}, sample_seed={ARGS.sample_seed}, "
        f"ttt_items={ARGS.ttt_items}, inference_items={ARGS.inference_items}, "
        f"max_seq_length={ARGS.max_seq_length}, rerank_score_modes={ARGS.rerank_score_modes}"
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

    print("\n▶ Starting decode grid search...")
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
