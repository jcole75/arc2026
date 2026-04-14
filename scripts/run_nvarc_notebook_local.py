#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import time
from typing import Any

from extract_nvarc_notebook import extract_notebook_sources


def _patch_local_arc_solver(arc_solver_path: Path) -> None:
    text = arc_solver_path.read_text()
    replacements = {
        """    if rerun_mode:\n        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"\n    else:\n        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"\n""":
        """    default_test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"\n    default_eval_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"\n    test_path = os.getenv("NVARC_DATA_PATH") or (default_test_path if rerun_mode else default_eval_path)\n""",
        '    dir_outputs = "/kaggle/inference_outputs"\n':
        '    dir_outputs = os.getenv("NVARC_OUTPUT_DIR", "/kaggle/inference_outputs")\n',
    }
    for original, patched in replacements.items():
        if original not in text:
            raise RuntimeError(f"Failed to patch extracted arc_solver.py; missing block:\n{original}")
        text = text.replace(original, patched, 1)
    arc_solver_path.write_text(text)


def _import_from_dir(module_dir: Path, module_name: str):
    importlib.invalidate_caches()
    sys.path.insert(0, str(module_dir))
    try:
        return importlib.import_module(module_name)
    finally:
        if sys.path and sys.path[0] == str(module_dir):
            sys.path.pop(0)


def _subset_keys(data_path: Path, task_ids_arg: str | None, max_tasks: int) -> list[str]:
    data = json.loads(data_path.read_text())
    if task_ids_arg:
        wanted = [item.strip() for item in task_ids_arg.split(",") if item.strip()]
        missing = [key for key in wanted if key not in data]
        if missing:
            raise RuntimeError(f"Requested task ids not found in {data_path}: {missing}")
        return wanted
    return sorted(data)[:max_tasks]


def _apply_notebook_defaults(model_path: str) -> None:
    defaults = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NVARC_MAX_SEQ_LENGTH": "3072",
        "NVARC_TRAIN_AUGS": "8",
        "NVARC_EVAL_AUGS": "2",
        "NVARC_NUM_PROCS": "1",
        "NVARC_PUZZLE_TIMEOUT": "1200",
        "NVARC_OMP_NUM_THREADS": "12",
        "NVARC_MODEL_PATH": model_path,
        "NVARC_LOAD_IN_4BIT": "1",
        "NVARC_LORA_R": "64",
        "NVARC_LORA_ALPHA": "64",
        "NVARC_ENABLE_EMBED_LORA": "0",
        "NVARC_USE_GRADIENT_CHECKPOINTING": "1",
        "NVARC_USE_MIXED_PRECISION": "0",
        "NVARC_LEARNING_RATE": "2e-5",
        "NVARC_OPTIM": "adamw_torch",
        "NVARC_UNSLOTH_TEMP": "/tmp/unsloth_offload",
        "UNSLOTH_DISABLE_STATISTICS": "1",
        "OMP_NUM_THREADS": os.getenv("NVARC_OMP_NUM_THREADS", "12"),
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def _to_builtin(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def _build_submission(dataset, results: dict[str, Any]) -> dict[str, Any]:
    submission = dataset.get_submission()
    print(f"*** Generating submission for {len(results)} outputs...")
    for key, guesses in results.items():
        base_id, base_nr = key.rsplit("_", 1)
        target_dict = submission[base_id][int(base_nr)]
        for idx, guess in enumerate(guesses[: len(target_dict)]):
            target_dict[f"attempt_{idx + 1}"] = guess.tolist()
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the extracted original NVARC notebook pipeline locally.")
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/nvarc-kaggle.ipynb"))
    parser.add_argument("--extract-dir", type=Path, default=Path("external/nvarc_notebook"))
    parser.add_argument("--data-path", type=Path, default=Path("data/arc-agi-1-5_challenges.json"))
    parser.add_argument("--solutions-path", type=Path, default=Path("data/arc-agi-1-5_solutions.json"))
    parser.add_argument("--task-ids", type=str, default="task_1,task_10")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv(
            "NVARC_MODEL_PATH",
            "/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139",
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/nvarc_notebook_local"))
    parser.add_argument("--end-seconds", type=int, default=3600)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()

    extract_notebook_sources(args.notebook, args.extract_dir)
    _patch_local_arc_solver(args.extract_dir / "arc_solver.py")

    output_dir = args.output_dir.resolve()
    inference_dir = output_dir / "inference_outputs"
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    inference_dir.mkdir(parents=True, exist_ok=True)

    selected_keys = _subset_keys(args.data_path, args.task_ids, max_tasks=2)
    print(f"Selected tasks: {selected_keys}")

    os.environ["NVARC_DATA_PATH"] = str(args.data_path.resolve())
    os.environ["NVARC_OUTPUT_DIR"] = str(inference_dir)
    _apply_notebook_defaults(args.model_path)

    arc_loader = _import_from_dir(args.extract_dir, "arc_loader")
    arc_solver = _import_from_dir(args.extract_dir, "arc_solver")
    arc_decoder = _import_from_dir(args.extract_dir, "arc_decoder")

    elapsed = 0.0
    if not args.decode_only:
        task_queue: queue.Queue[str | None] = queue.Queue()
        for key in selected_keys:
            task_queue.put(key)
        task_queue.put(None)

        end_time = time.time() + int(args.end_seconds)
        start_time = time.time()
        arc_solver.worker(0, task_queue, end_time)
        elapsed = time.time() - start_time

    dataset = arc_loader.ArcDataset.from_file(str(args.data_path.resolve()), keys=selected_keys)
    if args.solutions_path:
        dataset = dataset.load_replies(str(args.solutions_path.resolve()))

    decoder = arc_decoder.ArcDecoder(dataset.split_multi_replies(), n_guesses=2)
    decoder.load_decoded_results(str(inference_dir))
    results = decoder.run_selection_algo()
    submission = _build_submission(dataset, results)
    submission_path = output_dir / "submission.json"
    submission_path.write_text(json.dumps(_to_builtin(submission)))

    summary: dict[str, Any] = {
        "task_ids": selected_keys,
        "data_path": str(args.data_path.resolve()),
        "solutions_path": str(args.solutions_path.resolve()) if args.solutions_path else None,
        "model_path": args.model_path,
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "decoded_result_keys": sorted(decoder.decoded_results),
        "result_keys": sorted(results),
        "score": dataset.validate_submission(submission) if args.solutions_path else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(_to_builtin(summary), indent=2))

    print(f"Notebook-style submission: {submission_path}")
    print(f"Notebook-style summary: {summary_path}")
    if summary["score"] is not None:
        print(f"Notebook-style score on selected tasks: {summary['score']:.6f}")


if __name__ == "__main__":
    main()
