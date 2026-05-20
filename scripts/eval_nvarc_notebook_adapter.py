#!/usr/bin/env python3
"""Evaluate a saved global LoRA adapter through the local NVARC notebook runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.nvarc_notebook_runner import run_nvarc_notebook_subset  # noqa: E402


DEFAULT_MODEL = Path("/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b")
DEFAULT_ADAPTER = Path("/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b-nvarc-evalmix10k-lora")
DEFAULT_HOLDOUT_DIR = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30")
DEFAULT_CHALLENGES = DEFAULT_HOLDOUT_DIR / "arc-agi-2_evaluation_holdout30_challenges.json"
DEFAULT_SOLUTIONS = DEFAULT_HOLDOUT_DIR / "arc-agi-2_evaluation_holdout30_solutions.json"
DEFAULT_TASK_IDS = DEFAULT_HOLDOUT_DIR / "holdout_ids.txt"
DEFAULT_OUTPUT = Path("/media/jcole75/8T/arc2026-runs/qwen35_9b_nvarc10k_eval")


def _import_external_modules():
    external_dir = PROJECT_ROOT / "external" / "nvarc_notebook"
    sys.path.insert(0, str(external_dir))
    try:
        import arc_loader  # type: ignore
    finally:
        if sys.path and sys.path[0] == str(external_dir):
            sys.path.pop(0)
    return arc_loader


def _to_builtin(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def _selected_keys(challenges: dict[str, Any], task_ids_file: Path | None, task_ids: str | None, max_tasks: int | None) -> list[str]:
    if task_ids:
        keys = [item.strip() for item in task_ids.split(",") if item.strip()]
    elif task_ids_file and task_ids_file.is_file():
        keys = [line.strip() for line in task_ids_file.read_text().splitlines() if line.strip()]
    else:
        keys = sorted(challenges)
    missing = [key for key in keys if key not in challenges]
    if missing:
        raise RuntimeError(f"Task ids missing from challenges: {missing[:10]}")
    if max_tasks is not None and max_tasks > 0:
        keys = keys[:max_tasks]
    return keys


def _fill_submission_from_raw(dataset: Any, raw_pred: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    submission = dataset.get_submission()
    for result_key, entries in raw_pred.items():
        if not entries:
            continue
        if result_key in submission:
            task_id = result_key
            test_idx = 0
        else:
            task_id, sep, idx_text = result_key.rpartition("_")
            if not sep or task_id not in submission or not idx_text.isdigit():
                continue
            test_idx = int(idx_text)
        if test_idx >= len(submission[task_id]):
            continue
        grids = entries[0].get("predecoded_grids") or []
        target = submission[task_id][test_idx]
        for guess_idx, grid in enumerate(grids[: len(target)], start=1):
            target[f"attempt_{guess_idx}"] = _to_builtin(grid)
    return submission


def _score_details(dataset: Any, submission: dict[str, Any]) -> dict[str, Any]:
    solved_outputs = 0
    total_outputs = 0
    solved_tasks: list[str] = []
    for task_id, replies in dataset.replies.items():
        task_solved = True
        for test_idx, expected in enumerate(replies):
            total_outputs += 1
            attempts = submission.get(task_id, [{}])[test_idx]
            expected_builtin = _to_builtin(expected)
            output_solved = any(attempts.get(name) == expected_builtin for name in ("attempt_1", "attempt_2"))
            solved_outputs += int(output_solved)
            task_solved = task_solved and output_solved
        if task_solved:
            solved_tasks.append(task_id)
    return {
        "solved_outputs": solved_outputs,
        "total_outputs": total_outputs,
        "solved_tasks": solved_tasks,
        "solved_task_count": len(solved_tasks),
    }


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "general": {
            "model_type": "causal_lm",
            "max_length": int(args.max_length),
            "ttt_enabled": bool(args.ttt),
            "bitsandbytes": {"load_in_4bit": True},
            "unsloth": {"temporary_location": str(args.unsloth_temp)},
        },
        "training": {
            "gradient_checkpointing": True,
            "learning_rate": float(args.ttt_learning_rate),
            "optimizer": "adamw_torch",
            "nvarc_notebook_train_augs": int(args.train_augs),
            "target_total_ttt_items": int(args.target_ttt_items) if args.target_ttt_items is not None else None,
            "max_steps": int(args.ttt_max_steps) if args.ttt_max_steps is not None else -1,
            "loss_mode": str(args.ttt_loss_mode),
            "lora": {"r": int(args.lora_r), "alpha": int(args.lora_alpha)},
        },
        "inference": {
            "nvarc_notebook_global_inference_backend": str(args.backend),
            "nvarc_notebook_eval_augs": int(args.eval_augs),
            "nvarc_notebook_num_guesses": int(args.num_guesses),
            "nvarc_notebook_rerank_enabled": bool(args.rerank),
            "nvarc_notebook_rerank_score_mode": str(args.rerank_score_mode),
            "nvarc_notebook_selection_algorithm": str(args.selection_algorithm),
            "dfs_min_prob": float(args.dfs_min_prob),
            "target_total_inference_items": int(args.target_inference_items)
            if args.target_inference_items is not None
            else None,
            "global_adapter_path": str(args.adapter_path.resolve()),
            "nvarc_notebook_force_single_task_worker": bool(args.single_task_worker),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--task-ids-file", type=Path, default=DEFAULT_TASK_IDS)
    parser.add_argument("--task-ids", type=str, default=None)
    parser.add_argument("--max-tasks", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--end-seconds", type=int, default=7200)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--backend", choices=["vllm", "unsloth"], default="vllm")
    parser.add_argument("--eval-augs", type=int, default=2)
    parser.add_argument("--train-augs", type=int, default=8)
    parser.add_argument("--num-guesses", type=int, default=2)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rerank-score-mode", type=str, default="kgmon")
    parser.add_argument("--selection-algorithm", type=str, default="score_kgmon")
    parser.add_argument("--dfs-min-prob", type=float, default=0.2)
    parser.add_argument("--target-inference-items", type=int, default=None)
    parser.add_argument("--single-task-worker", action="store_true")
    parser.add_argument("--ttt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--target-ttt-items", type=int, default=None)
    parser.add_argument("--ttt-max-steps", type=int, default=None)
    parser.add_argument("--ttt-learning-rate", type=float, default=2e-5)
    parser.add_argument("--ttt-loss-mode", choices=["selective", "standard"], default="selective")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--unsloth-temp", type=Path, default=Path("/tmp/unsloth_offload"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter path does not exist: {args.adapter_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    challenges = json.loads(args.challenges.read_text())
    selected_keys = _selected_keys(challenges, args.task_ids_file, args.task_ids, args.max_tasks)
    if len(selected_keys) < 2 and not args.single_task_worker:
        raise RuntimeError("Select at least two tasks so the causal combined runner is used with global adapter support.")

    settings = _settings(args)
    run_id = args.run_id or f"qwen35_9b_nvarc10k_adapter_{time.strftime('%Y%m%d_%H%M%S')}"
    started = time.time()
    raw_pred, runner_metrics = run_nvarc_notebook_subset(
        model_path=str(args.model_path.resolve()),
        all_task_data=challenges,
        selected_keys=selected_keys,
        settings=settings,
        run_id=run_id,
        run_num=0,
        end_time=time.time() + int(args.end_seconds),
    )

    arc_loader = _import_external_modules()
    dataset = arc_loader.ArcDataset.from_file(str(args.challenges.resolve()), keys=selected_keys)
    if args.solutions:
        dataset = dataset.load_replies(str(args.solutions.resolve()))
    submission = _fill_submission_from_raw(dataset, raw_pred)
    score = dataset.validate_submission(submission) if args.solutions else None
    score_details = _score_details(dataset, submission) if args.solutions else {}

    submission_path = args.output_dir / "submission.json"
    predictions_path = args.output_dir / "raw_predictions.json"
    summary_path = args.output_dir / "summary.json"
    submission_path.write_text(json.dumps(_to_builtin(submission)))
    predictions_path.write_text(json.dumps(_to_builtin(raw_pred), indent=2))
    summary = {
        "run_id": run_id,
        "selected_keys": selected_keys,
        "model_path": str(args.model_path.resolve()),
        "adapter_path": str(args.adapter_path.resolve()),
        "challenges": str(args.challenges.resolve()),
        "solutions": str(args.solutions.resolve()) if args.solutions else None,
        "output_dir": str(args.output_dir.resolve()),
        "submission_path": str(submission_path.resolve()),
        "predictions_path": str(predictions_path.resolve()),
        "elapsed_seconds": time.time() - started,
        "score": score,
        **score_details,
        "settings": settings,
        "runner_metrics": _to_builtin(runner_metrics),
    }
    summary_path.write_text(json.dumps(_to_builtin(summary), indent=2))
    print(f"[eval] submission: {submission_path}", flush=True)
    print(f"[eval] summary: {summary_path}", flush=True)
    if score is not None:
        print(f"[eval] score: {score}", flush=True)
        print(
            f"[eval] solved_outputs={score_details.get('solved_outputs')}/{score_details.get('total_outputs')} "
            f"solved_tasks={score_details.get('solved_task_count')}/{len(selected_keys)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
