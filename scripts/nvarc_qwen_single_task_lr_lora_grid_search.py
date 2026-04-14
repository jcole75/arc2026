#!/usr/bin/env python3
"""
Implicit grid search for the original single-task-at-a-time NVARC Qwen notebook runner.

This forces the legacy external notebook worker by setting:
  - general.use_notebook_runner = True
  - training.task_group_size = 1

The sweep varies learning rate plus zipped LoRA r/alpha pairs. Before running,
the script scans prior JSON grid-search reports and aborts if any planned
lr/r/alpha triple already appears in an earlier report, unless
--allow-repeats is passed.

Examples:
  python scripts/nvarc_qwen_single_task_lr_lora_grid_search.py --dry-run
  python scripts/nvarc_qwen_single_task_lr_lora_grid_search.py --task-ids task_18,task_31
  python scripts/nvarc_qwen_single_task_lr_lora_grid_search.py --learning-rates 1e-5,2e-5,3e-5 --lora-pairs 16:32,32:64,64:128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.nvarc_qwen_task_clusters import ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV

DEFAULT_HARD_TASK_IDS = ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV


def _parse_csv_list(raw: str, caster: Callable[[str], Any]) -> list[Any]:
    items = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return [caster(item) for item in items]


def _parse_float_list(raw: str) -> list[float]:
    return _parse_csv_list(raw, float)


def _parse_lora_pairs(raw: str) -> list[tuple[int, float]]:
    pairs: list[tuple[int, float]] = []
    for item in _parse_csv_list(raw, str):
        left, sep, right = item.partition(":")
        if not sep:
            raise ValueError(
                f"Invalid LoRA pair '{item}'. Expected comma-separated r:alpha entries such as 16:32,32:64."
            )
        pairs.append((int(left.strip()), float(right.strip())))
    return pairs


def _value_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def _norm_float(value: Any) -> str:
    return format(float(value), ".12g")


def _lr_lora_key(*, learning_rate: Any, lora_r: Any, lora_alpha: Any) -> tuple[str, int, str]:
    return (_norm_float(learning_rate), int(lora_r), _norm_float(lora_alpha))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NVARC Qwen legacy single-task notebook LR/LoRA grid search"
    )
    parser.add_argument("--dry-run", action="store_true", help="Show combinations without running them")
    parser.add_argument("--max-combinations", type=int, default=None, help="Limit number of combinations")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count passed through to implicit runner")
    parser.add_argument(
        "--report-prefix",
        default="nvarc_qwen_single_task_lr_lora_grid_search_report",
        help="Base filename for emitted HTML/JSON reports",
    )
    parser.add_argument(
        "--title",
        default="NVARC Qwen: Legacy Single-Task Notebook LR/LoRA Sweep",
        help="Title for the generated report",
    )
    parser.add_argument(
        "--run-title",
        default="NVARC Single-Task LR/LoRA {combo_id}",
        help="Per-run RUN_TITLE template passed through to implicit runner",
    )
    parser.add_argument(
        "--task-ids",
        default="",
        help="Optional comma-separated task ids. When omitted, the ARC 1.5 hard cluster is used.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=20,
        help="TEST_MODE_NUM_TASKS override when no explicit task ids are selected.",
    )
    parser.add_argument("--sample-seed", type=int, default=42, help="TEST_MODE_SAMPLE_SEED override")
    parser.add_argument("--ttt-items", type=int, default=200, help="TEST_MODE_TTT_ITEMS override")
    parser.add_argument("--inference-items", type=int, default=200, help="TEST_MODE_INFERENCE_ITEMS override")
    parser.add_argument("--train-augs", type=int, default=8, help="Notebook-style NVARC train aug count")
    parser.add_argument("--eval-augs", type=int, default=2, help="Notebook-style NVARC eval aug count")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="NVARC max sequence length override")
    parser.add_argument(
        "--learning-rates",
        default="8e-6,2e-5,5e-5",
        help="Comma-separated learning rates to sweep",
    )
    parser.add_argument(
        "--lora-pairs",
        default="16:32,32:64,64:128",
        help="Comma-separated LoRA r:alpha pairs to sweep",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("test_reports"),
        help="Directory of prior JSON grid-search reports used for duplicate detection",
    )
    parser.add_argument(
        "--allow-repeats",
        action="store_true",
        help="Run even if an exact lr/r/alpha triple is already present in prior reports",
    )
    return parser


def _parse_task_id_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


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
    try:
        raw_data = json.loads(Path(data_path).read_text())
    except FileNotFoundError as exc:
        raise RuntimeError(f"ARC data file not found: {data_path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ARC data file is not valid JSON: {data_path}") from exc

    if not isinstance(raw_data, dict):
        raise RuntimeError(f"ARC data file must contain a JSON object at top level: {data_path}")

    expanded: list[str] = []
    available_ids = set(raw_data.keys())
    for item in requested_ids:
        tid = str(item).strip()
        if not tid:
            continue
        if tid in available_ids:
            challenge = raw_data.get(tid, {})
            test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
            if not isinstance(test_examples, list):
                test_examples = []
            expanded.extend(f"{tid}_{index}" for index, _ in enumerate(test_examples))
            continue
        if tid.count("_") >= 2:
            base_id, index_str = tid.rsplit("_", 1)
            if base_id in available_ids:
                try:
                    index = int(index_str)
                except ValueError:
                    continue
                challenge = raw_data.get(base_id, {})
                test_examples = challenge.get("test", []) if isinstance(challenge, dict) else []
                if 0 <= index < len(test_examples):
                    expanded.append(tid)
    return sorted(dict.fromkeys(expanded))


def resolve_test_mode_task_ids(
    task_ids_arg: str,
    *,
    hard_task_ids: str = DEFAULT_HARD_TASK_IDS,
    data_path: str | None = None,
) -> tuple[list[str], str, str]:
    selected_data_path = str(data_path or _arc_1_5_data_path())
    raw_ids = str(task_ids_arg or "").strip()
    if raw_ids:
        requested = _parse_task_id_list(raw_ids)
        source = "explicit"
    else:
        requested = _parse_task_id_list(hard_task_ids)
        source = "hard_cluster"
    expanded = _expand_task_keys_from_arc_json(selected_data_path, requested)
    if not expanded:
        raise RuntimeError(
            f"Resolved zero task keys from {selected_data_path} using source={source} ids={requested}"
        )
    return expanded, source, selected_data_path


ARGS, UNKNOWN = _build_parser().parse_known_args()
SELECTED_TASK_IDS, TASK_ID_SOURCE, TASK_DATA_PATH = resolve_test_mode_task_ids(ARGS.task_ids)

os.environ["MODEL_CONFIG_MODULES"] = "nvarc_qwen3_4b"
os.environ["TEST_MODE"] = "true"
os.environ["TEST_MODE_TASK_IDS"] = ",".join(SELECTED_TASK_IDS)
os.environ["TEST_MODE_NUM_TASKS"] = str(len(SELECTED_TASK_IDS) if TASK_ID_SOURCE != "sampled" else ARGS.num_tasks)
os.environ["TEST_MODE_SAMPLE_SEED"] = str(ARGS.sample_seed)
os.environ["TEST_MODE_TTT_ITEMS"] = str(ARGS.ttt_items)
os.environ["TEST_MODE_INFERENCE_ITEMS"] = str(ARGS.inference_items)

from src.modules import config as CFG
from src import main_implicit_grid_search as runner
from src.modules.config.grid_search import GRID_ZIP_KEY


def _reports_dir(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _iter_report_combo_params(reports_dir: Path):
    if not reports_dir.is_dir():
        return
    for path in sorted(reports_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        combos = data.get("combinations")
        if not isinstance(combos, list):
            continue
        for combo in combos:
            if not isinstance(combo, dict):
                continue
            params = combo.get("parameters_used")
            if isinstance(params, dict):
                yield path, params


def _combo_lr_lora_key(combo: dict[str, Any]) -> tuple[str, int, str] | None:
    params = combo.get("parameters_used", {}) if isinstance(combo, dict) else {}
    model_settings = combo.get("model_settings", {}) if isinstance(combo, dict) else {}
    concrete_model_cfg = next(iter(model_settings.values()), {}) if isinstance(model_settings, dict) else {}
    training_cfg = concrete_model_cfg.get("training", {}) if isinstance(concrete_model_cfg, dict) else {}
    lora_cfg = training_cfg.get("lora", {}) if isinstance(training_cfg, dict) else {}

    learning_rate = params.get("training.learning_rate", training_cfg.get("learning_rate"))
    lora_r = params.get("training.lora.r", lora_cfg.get("r"))
    lora_alpha = params.get("training.lora.alpha", lora_cfg.get("alpha"))
    if learning_rate is None or lora_r is None or lora_alpha is None:
        return None
    return _lr_lora_key(learning_rate=learning_rate, lora_r=lora_r, lora_alpha=lora_alpha)


def find_duplicate_lr_lora_combos(
    combos: list[dict[str, Any]],
    reports_dir: Path,
) -> dict[tuple[str, int, str], list[str]]:
    planned = {_combo_lr_lora_key(combo) for combo in combos}
    planned.discard(None)
    if not planned:
        return {}

    duplicates: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for report_path, params in _iter_report_combo_params(reports_dir):
        learning_rate = params.get("training.learning_rate")
        lora_r = params.get("training.lora.r")
        lora_alpha = params.get("training.lora.alpha")
        if learning_rate is None or lora_r is None or lora_alpha is None:
            continue
        key = _lr_lora_key(learning_rate=learning_rate, lora_r=lora_r, lora_alpha=lora_alpha)
        if key not in planned:
            continue
        duplicates[key].append(report_path.name)

    return dict(duplicates)


def setup_grid(args: argparse.Namespace) -> None:
    learning_rates = _parse_float_list(args.learning_rates)
    lora_pairs = _parse_lora_pairs(args.lora_pairs)
    lora_ranks = [rank for rank, _ in lora_pairs]
    lora_alphas = [alpha for _, alpha in lora_pairs]

    for model_path, settings in CFG.MODEL_SETTINGS.items():
        print(f"Setting up legacy single-task LR/LoRA grid for model: {model_path}")
        general = settings.get("general", {})
        training = settings.get("training", {})
        inference = settings.get("inference", {})
        if not isinstance(general, dict):
            general = {}
        if not isinstance(training, dict):
            training = {}
        if not isinstance(inference, dict):
            inference = {}

        lora = training.get("lora", {})
        if not isinstance(lora, dict):
            lora = {}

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

        training["task_group_size"] = 1
        training["self_ensemble_count"] = 1
        training["nvarc_use_notebook_aug_counts"] = True
        training["nvarc_notebook_train_augs"] = int(args.train_augs)
        training["learning_rate"] = _value_or_list(learning_rates)
        training["max_length"] = max_seq_length

        lora["enabled"] = True
        lora["r"] = _value_or_list(lora_ranks)
        lora["alpha"] = _value_or_list(lora_alphas)
        lora[GRID_ZIP_KEY] = [["r", "alpha"]]
        training["lora"] = lora

        inference["nvarc_use_notebook_aug_counts"] = True
        inference["nvarc_notebook_eval_augs"] = int(args.eval_augs)
        inference["disable_unsloth_import"] = False
        inference["max_length"] = max_seq_length

        settings["general"] = general
        settings["training"] = training
        settings["inference"] = inference
        CFG.MODEL_SETTINGS[model_path] = settings


def _combo_label(combo: dict[str, Any]) -> str:
    key = _combo_lr_lora_key(combo)
    if key is None:
        return "single_task_lr_lora"
    learning_rate, lora_r, lora_alpha = key
    return f"single_task_lr{learning_rate}_r{lora_r}_alpha{lora_alpha}"


def main() -> None:
    args = ARGS

    print("NVARC Qwen Legacy Single-Task LR/LoRA Grid Search")
    print("=" * 70)
    if TASK_ID_SOURCE == "explicit":
        print(f"Task IDs: explicit ({len(SELECTED_TASK_IDS)} task keys)")
    else:
        print(
            "Task IDs: ARC 1.5 hard cluster "
            f"({len(SELECTED_TASK_IDS)} expanded task keys from "
            f"{len(_parse_task_id_list(DEFAULT_HARD_TASK_IDS))} base challenge IDs)"
        )
    print(f"Resolved data path: {TASK_DATA_PATH}")
    if len(SELECTED_TASK_IDS) <= 20:
        print(f"Resolved task keys: {','.join(SELECTED_TASK_IDS)}")
    print(
        "Test-mode overrides: "
        f"num_tasks={args.num_tasks}, sample_seed={args.sample_seed}, "
        f"ttt_items={args.ttt_items}, inference_items={args.inference_items}, "
        f"train_augs={args.train_augs}, eval_augs={args.eval_augs}, "
        f"max_seq_length={args.max_seq_length}"
    )
    print(f"Planned learning rates: {_parse_float_list(args.learning_rates)}")
    print(f"Planned LoRA pairs: {_parse_lora_pairs(args.lora_pairs)}")

    setup_grid(args)

    from src.modules.config import expand_model_configurations

    combos = expand_model_configurations(CFG.MODEL_SETTINGS)
    if args.max_combinations is not None:
        combos = combos[: args.max_combinations]

    reports_dir = _reports_dir(args.reports_dir)
    duplicates = find_duplicate_lr_lora_combos(combos, reports_dir)
    if duplicates:
        print(f"WARNING: Found {len(duplicates)} previously seen LR/LoRA combination(s) in {reports_dir}:")
        for key, file_names in sorted(duplicates.items()):
            learning_rate, lora_r, lora_alpha = key
            print(
                f"  lr={learning_rate}, r={lora_r}, alpha={lora_alpha} "
                f"already appears in: {', '.join(sorted(set(file_names)))}"
            )
        if not args.allow_repeats:
            raise SystemExit(
                "Refusing to repeat previously seen LR/LoRA combinations. "
                "Adjust --learning-rates/--lora-pairs or pass --allow-repeats."
            )
    else:
        print(f"OK: No duplicate LR/LoRA combinations found in {reports_dir}")

    print(f"Detected {len(combos)} combinations.")
    for combo in combos:
        label = _combo_label(combo)
        print(f"  Combination {combo['combination_id']} ({label}): {combo['parameters_used']}")

    if args.dry_run:
        print("\nDry run complete. No runs executed.")
        return

    print("\nStarting legacy single-task LR/LoRA grid search...")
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
