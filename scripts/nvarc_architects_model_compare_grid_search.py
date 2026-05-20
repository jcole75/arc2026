#!/usr/bin/env python3
"""Compare NVARC Qwen, ARChitects 2025, and their model ensemble.

The implicit grid runner can sweep list-valued parameters within one model
settings dictionary. This script builds the three model-set combinations
directly because the ensemble row intentionally contains two model paths.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import time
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


def _parse_task_id_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _default_hard_task_ids_csv() -> str:
    clusters = importlib.import_module("src.modules.nvarc_qwen_task_clusters")
    return str(clusters.ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV)


def _arc_1_5_data_path() -> str:
    candidates = [
        PROJECT_ROOT / "data" / "arc-agi-1-5_challenges.json",
        Path("/kaggle/input/arc-1-5-json/challenges.json"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return str(candidates[0])


def _expand_task_keys_from_arc_json(data_path: str, requested_ids: list[str]) -> list[str]:
    raw_data = json.loads(Path(data_path).read_text())
    if not isinstance(raw_data, dict):
        raise RuntimeError(f"ARC data file must contain a JSON object at top level: {data_path}")

    expanded: list[str] = []
    available_ids = set(raw_data.keys())
    for item in requested_ids:
        task_id = str(item).strip()
        if not task_id:
            continue
        if task_id in available_ids:
            challenge = raw_data.get(task_id, {})
            test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
            if isinstance(test_examples, list):
                expanded.extend(f"{task_id}_{idx}" for idx, _ in enumerate(test_examples))
            continue
        if task_id.count("_") >= 2:
            base_id, index_str = task_id.rsplit("_", 1)
            if base_id not in available_ids:
                continue
            try:
                index = int(index_str)
            except ValueError:
                continue
            challenge = raw_data.get(base_id, {})
            test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
            if isinstance(test_examples, list) and 0 <= index < len(test_examples):
                expanded.append(task_id)
    return sorted(dict.fromkeys(expanded))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare NVARC Qwen, ARChitects 2025, and both as an ensemble")
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each combination this many times")
    parser.add_argument(
        "--variants",
        default="qwen,architects,ensemble",
        help="Comma-separated subset of qwen, architects, ensemble",
    )
    parser.add_argument(
        "--report-prefix",
        default="nvarc_architects_model_compare_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen vs ARChitects 2025 vs Ensemble",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="Model Compare {variant} run {run_index}",
        help=(
            "Optional RUN_TITLE template. Available fields: {combo_id}, {base_combo_id}, "
            "{repeat_index}, {repeat_number}, {repeat_count}, {run_index}, {variant}"
        ),
    )
    parser.add_argument(
        "--task-ids",
        default=_default_hard_task_ids_csv(),
        help=(
            "Comma-separated base or split task ids. Defaults to the ARC 1.5 hard-task cluster. "
            "Use --sample-tasks to sample instead."
        ),
    )
    parser.add_argument("--sample-tasks", action="store_true", help="Sample TEST_MODE_NUM_TASKS instead of task ids")
    parser.add_argument("--num-tasks", type=int, default=20, help="TEST_MODE_NUM_TASKS when --sample-tasks is used")
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument("--ttt-items", type=int, default=200, help="TEST_MODE_TTT_ITEMS for NVARC generic setup")
    parser.add_argument(
        "--inference-items",
        type=int,
        default=200,
        help="TEST_MODE_INFERENCE_ITEMS for NVARC generic setup",
    )
    parser.add_argument("--nvarc-train-augs", type=int, default=8, help="NVARC notebook TTT augmentation count")
    parser.add_argument("--nvarc-eval-augs", type=int, default=2, help="NVARC notebook inference augmentation count")
    parser.add_argument(
        "--architects-train-augs",
        type=int,
        default=10,
        help="ARChitects notebook TTT augmentation count",
    )
    parser.add_argument(
        "--architects-infer-augs",
        type=int,
        default=1,
        help="ARChitects notebook inference augmentation count",
    )
    parser.add_argument("--architects-min-prob", type=float, default=0.13, help="ARChitects turbo DFS min probability")
    parser.add_argument("--qwen-max-seq-length", type=int, default=3072, help="NVARC Qwen max sequence length")
    parser.add_argument("--architects-max-seq-length", type=int, default=8192, help="ARChitects max sequence length")
    parser.add_argument("--full-run", action="store_true", help="Do not force TEST_MODE=true")
    return parser


def _selected_variants(raw: str) -> list[str]:
    aliases = {
        "qwen": "qwen",
        "nvarc": "qwen",
        "nvarc_qwen": "qwen",
        "architects": "architects",
        "architects_2025": "architects",
        "arch": "architects",
        "ensemble": "ensemble",
        "both": "ensemble",
    }
    variants: list[str] = []
    for token in str(raw or "").split(","):
        key = token.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unknown variant '{key}'. Expected qwen, architects, or ensemble.")
        value = aliases[key]
        if value not in variants:
            variants.append(value)
    if not variants:
        raise ValueError("Expected at least one variant.")
    return variants


def _resolve_task_selection(args: argparse.Namespace) -> tuple[list[str], str | None]:
    if args.sample_tasks:
        return [], None
    requested_ids = _parse_task_id_list(args.task_ids)
    data_path = _arc_1_5_data_path()
    expanded = _expand_task_keys_from_arc_json(data_path, requested_ids)
    if not expanded:
        raise RuntimeError(f"Resolved zero task keys from {data_path} using ids={requested_ids}")
    return expanded, data_path


def _apply_env_overrides(args: argparse.Namespace, selected_task_keys: list[str]) -> None:
    os.environ["MODEL_CONFIG_MODULES"] = "nvarc_qwen3_4b,architects_2025"
    os.environ["NVARC_MAX_SEQ_LENGTH"] = str(args.qwen_max_seq_length)
    os.environ["NVARC_TRAIN_AUGS"] = str(args.nvarc_train_augs)
    os.environ["NVARC_EVAL_AUGS"] = str(args.nvarc_eval_augs)
    os.environ["ARCHITECTS_MAX_SEQ_LENGTH"] = str(args.architects_max_seq_length)
    os.environ["ARCHITECTS_TRAIN_AUGS"] = str(args.architects_train_augs)
    os.environ["ARCHITECTS_INFER_AUGS"] = str(args.architects_infer_augs)
    os.environ["ARCHITECTS_MIN_PROB"] = str(args.architects_min_prob)

    if args.full_run:
        os.environ.pop("TEST_MODE", None)
        os.environ.pop("TEST_MODE_TASK_IDS", None)
        os.environ.pop("TEST_MODE_NUM_TASKS", None)
        os.environ.pop("TEST_MODE_SAMPLE_SEED", None)
        os.environ.pop("TEST_MODE_TTT_ITEMS", None)
        os.environ.pop("TEST_MODE_INFERENCE_ITEMS", None)
        return

    os.environ["TEST_MODE"] = "true"
    os.environ["TEST_MODE_SAMPLE_SEED"] = str(args.sample_seed)
    os.environ["TEST_MODE_TTT_ITEMS"] = str(args.ttt_items)
    os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(args.inference_items)
    if selected_task_keys:
        os.environ["TEST_MODE_TASK_IDS"] = ",".join(selected_task_keys)
        os.environ["TEST_MODE_NUM_TASKS"] = str(len(selected_task_keys))
    else:
        os.environ.pop("TEST_MODE_TASK_IDS", None)
        os.environ["TEST_MODE_NUM_TASKS"] = str(args.num_tasks)


def _load_modules():
    cfg = importlib.import_module("src.modules.config")
    cfg = importlib.reload(cfg)
    runner = importlib.import_module("src.main_implicit_grid_search")
    runner = importlib.reload(runner)
    reporting = importlib.import_module("src.modules.implicit_grid_reporting")
    reporting = importlib.reload(reporting)
    return cfg, runner, reporting


def _clone_model_settings(cfg, path: str) -> dict[str, Any]:
    settings = cfg.MODEL_SETTINGS.get(path)
    if not isinstance(settings, dict):
        raise RuntimeError(f"Model settings not found for path: {path}")
    return copy.deepcopy(settings)


def _mark_variant(settings: dict[str, Any], variant: str) -> dict[str, Any]:
    general = settings.setdefault("general", {})
    if isinstance(general, dict):
        general["grid_variant_name"] = variant
    ensemble = settings.setdefault("ensembling", {})
    if isinstance(ensemble, dict):
        ensemble["enable_model_ensemble"] = True
    return settings


def _build_combinations(cfg, variants: list[str]) -> list[dict[str, Any]]:
    qwen_module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    architects_module = importlib.import_module("src.modules.config.model_configs.architects_2025")
    qwen_path = qwen_module.MODEL_PATH
    architects_path = architects_module.MODEL_PATH

    qwen_settings = _mark_variant(_clone_model_settings(cfg, qwen_path), "qwen")
    architects_settings = _mark_variant(_clone_model_settings(cfg, architects_path), "architects")

    templates: dict[str, tuple[str, dict[str, dict[str, Any]]]] = {
        "qwen": ("qwen", {qwen_path: qwen_settings}),
        "architects": ("architects", {architects_path: architects_settings}),
        "ensemble": (
            "ensemble",
            {
                qwen_path: _mark_variant(_clone_model_settings(cfg, qwen_path), "qwen_in_ensemble"),
                architects_path: _mark_variant(_clone_model_settings(cfg, architects_path), "architects_in_ensemble"),
            },
        ),
    }

    combinations: list[dict[str, Any]] = []
    for variant in variants:
        label, model_settings = templates[variant]
        combinations.append(
            {
                "combination_id": len(combinations),
                "model_settings": copy.deepcopy(model_settings),
                "augmentation_config": copy.deepcopy(cfg.AUGMENTATION_CONFIG),
                "parameters_used": {
                    "model.variant": label,
                    "model.paths": list(model_settings.keys()),
                },
                "variant": label,
            }
        )
    return combinations


def _pick_best(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    successful = [row for row in results if row.get("status") == "success" and isinstance(row.get("score"), dict)]
    if not successful:
        return None
    return max(
        successful,
        key=lambda row: row["score"].get("top2_score", 0) or row["score"].get("pixel_acc_top2", 0),
    )


def main() -> None:  # noqa: PLR0912
    parser = _build_parser()
    args = parser.parse_args()
    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")

    selected_task_keys, task_data_path = _resolve_task_selection(args)
    _apply_env_overrides(args, selected_task_keys)
    cfg, runner, reporting = _load_modules()
    variants = _selected_variants(args.variants)
    combinations = _build_combinations(cfg, variants)
    if args.max_combinations is not None:
        combinations = combinations[: args.max_combinations]

    print("NVARC Qwen vs ARChitects 2025 Comparison")
    print("=" * 70)
    if args.full_run:
        print("Mode: full run")
    elif selected_task_keys:
        print(f"Mode: TEST_MODE hard/explicit task ids ({len(selected_task_keys)} split tasks) from {task_data_path}")
    else:
        print(f"Mode: TEST_MODE sampled tasks num_tasks={args.num_tasks}, sample_seed={args.sample_seed}")
    print(
        "NVARC: "
        f"max_seq={args.qwen_max_seq_length}, train_augs={args.nvarc_train_augs}, "
        f"eval_augs={args.nvarc_eval_augs}"
    )
    print(
        "ARChitects: "
        f"max_seq={args.architects_max_seq_length}, train_augs={args.architects_train_augs}, "
        f"infer_augs={args.architects_infer_augs}, min_prob={args.architects_min_prob}"
    )
    print(f"Detected {len(combinations)} combinations.")
    for combo in combinations:
        print(f"  Combination {combo['combination_id']} ({combo['variant']}): {combo['parameters_used']}")

    if args.dry_run:
        print("\nDry run complete. No runs executed.")
        return

    run_id = time.strftime("%Y%m%d_%H%M%S")
    results: list[dict[str, Any]] = []
    last_paths: dict[str, str] | None = None
    global_run_id = 0

    for combo in combinations:
        cid = int(combo["combination_id"])
        params_used = combo["parameters_used"]
        variant = combo["variant"]
        for repeat_index in range(args.repeat):
            repeat_note = f" (repeat {repeat_index + 1}/{args.repeat})" if args.repeat > 1 else ""
            print(f"\nRunning combination {cid}{repeat_note}: {params_used}")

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
                "   -> Status: "
                f"{run_meta['status']} | Score: {run_meta['score']} | Duration: {run_meta['duration_sec']:.1f}s"
            )
            if run_meta.get("error"):
                print(f"   Error: {run_meta['error']}")

            results.append(run_meta)
            global_run_id += 1
            last_paths = reporting.write_reports(args.title, run_id, results, args.report_prefix)
            if last_paths:
                print(f"   Report updated: {last_paths['html']}")

    if last_paths:
        print(f"\nReports written: {last_paths['html']} | {last_paths['json']}")

    best = _pick_best(results)
    if best:
        scores = best["score"]
        base_cid = best.get("base_combination_id", best["combination_id"])
        repeat_idx = best.get("repeat_index")
        repeat_msg = f", repeat {repeat_idx + 1}" if args.repeat > 1 and repeat_idx is not None else ""
        print(f"Best combination: run {best['combination_id']} (base {base_cid}{repeat_msg})")
        print(f"   Top-2: {scores.get('top2_score', 0):.4f} | Top-1: {scores.get('top1_score', 0):.4f}")
        print(f"   Test Cases: {scores.get('num_test_cases', 0)} | Params: {best['parameters_used']}")
        if best.get("run_title"):
            print(f"   Run Title: {best['run_title']}")
        if best.get("run_id"):
            print(f"   Run ID: {best['run_id']}")


if __name__ == "__main__":
    main()
