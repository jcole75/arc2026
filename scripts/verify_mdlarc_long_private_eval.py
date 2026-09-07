#!/usr/bin/env python3
"""Independently verify the mdlARC long-run and label-safe holdout30 outputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


TASK_RNG_SCOPE = "reset torch and CUDA RNG to base seed plus sorted task index before each task"


EXPECTED_TRAIN_CONFIG = {
    "optimizer": "normuon",
    "epochs": 650,
    "batch_size": 192,
    "gradient_accumulation_steps": 1,
    "checkpoint_epochs": 10,
    "max_augments": 300,
    "normuon_lr": 0.00415,
    "adamw_lr": 0.00075,
    "warmup_pct": 0.02,
    "wsd_decay_start_pct": 0.80,
    "seed": 42,
    "train_log_mode": "10_steps",
}

REPRODUCTION_CODE = (
    "run_gh200_nvarc_v2_long_private_eval.sh",
    "research_train.py",
    "ttt_airv.py",
    "verify_mdlarc_long_private_eval.py",
    "src/build.py",
    "src/common.py",
    "src/evaluate.py",
    "src/train.py",
    "src/utils.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-run", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--ttt-run", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_training_config(config: dict[str, Any]) -> None:
    """Reject recipe drift before attaching a score to the named experiment."""
    for key, expected in EXPECTED_TRAIN_CONFIG.items():
        actual = config.get(key)
        if isinstance(expected, float):
            if actual is None or abs(float(actual) - expected) > 1e-12:
                raise ValueError(f"training config drift: {key}={actual!r}, expected {expected!r}")
        elif actual != expected:
            raise ValueError(f"training config drift: {key}={actual!r}, expected {expected!r}")


def reproduction_code_receipt(repo: Path) -> dict[str, str]:
    receipt = {}
    for relative in REPRODUCTION_CODE:
        path = repo / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing reproduction code: {path}")
        receipt[relative] = sha256(path)
    return receipt


def raw_task_id(task_id: str) -> str:
    return task_id.rsplit("::", 1)[-1]


def valid_grid(grid: Any) -> bool:
    return (
        isinstance(grid, list)
        and 1 <= len(grid) <= 30
        and all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
        and len({len(row) for row in grid}) == 1
        and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row)
    )


def cell_accuracy(candidate: Any, target: list[list[int]]) -> float:
    if not valid_grid(candidate):
        return 0.0
    if len(candidate) != len(target) or any(
        len(row) != len(expected) for row, expected in zip(candidate, target, strict=True)
    ):
        return 0.0
    total = sum(len(row) for row in target)
    correct = sum(
        int(cell == expected)
        for row, expected_row in zip(candidate, target, strict=True)
        for cell, expected in zip(row, expected_row, strict=True)
    )
    return correct / total


def score_submission(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    task_credit = 0.0
    query_hits = 0
    total_queries = 0
    fully_solved = []
    best_cells = []
    per_task = {}
    for task_id, targets in solutions.items():
        outputs = submission[task_id]
        if len(outputs) != len(targets):
            raise ValueError(f"{task_id}: output query count mismatch")
        hits = 0
        task_cells = []
        for output, target in zip(outputs, targets, strict=True):
            if set(output) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"{task_id}: each query must contain exactly two attempts")
            if not all(valid_grid(output[name]) for name in ("attempt_1", "attempt_2")):
                raise ValueError(f"{task_id}: malformed grid in finalized submission")
            exact = any(output[name] == target for name in ("attempt_1", "attempt_2"))
            hits += int(exact)
            query_hits += int(exact)
            total_queries += 1
            best = max(cell_accuracy(output[name], target) for name in ("attempt_1", "attempt_2"))
            best_cells.append(best)
            task_cells.append(best)
        credit = hits / len(targets)
        task_credit += credit
        solved = hits == len(targets)
        if solved:
            fully_solved.append(task_id)
        per_task[task_id] = {
            "query_hits": hits,
            "queries": len(targets),
            "task_credit": credit,
            "fully_solved": solved,
            "mean_best_attempt_cell_accuracy": sum(task_cells) / len(task_cells),
        }
    return {
        "score": task_credit,
        "max_score": len(solutions),
        "percentage": 100.0 * task_credit / len(solutions),
        "fully_solved_tasks": fully_solved,
        "query_hits": query_hits,
        "total_queries": total_queries,
        "macro_best_attempt_cell_accuracy": sum(best_cells) / len(best_cells),
        "per_task": per_task,
    }


def verify_task_rng_receipts(
    result: dict[str, Any], receipts: list[dict[str, Any]], task_ids: set[str]
) -> None:
    if result.get("task_rng_scope") != TASK_RNG_SCOPE:
        raise ValueError("task-local RNG reset contract is missing")
    if result.get("task_rng_base_seed") != 42:
        raise ValueError("unexpected task RNG base seed")
    by_id = {receipt.get("task_id"): receipt for receipt in receipts}
    if set(by_id) != task_ids:
        raise ValueError("task RNG receipts do not cover the expected tasks")
    for task_index, task_id in enumerate(sorted(task_ids)):
        if by_id[task_id].get("task_seed") != 42 + task_index:
            raise ValueError(f"{task_id}: task RNG seed mismatch")


def verify_eval(  # noqa: PLR0912
    run_dir: Path,
    *,
    expected_ttt_steps: int,
    checkpoint: Path,
    challenges_path: Path,
    solutions: dict[str, Any],
) -> dict[str, Any]:
    required = ["COMPLETE", "result.json", "progress.json", "submission.json"]
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {missing}")
    if (run_dir / "FAILED").exists():
        raise ValueError(f"{run_dir}: FAILED marker exists")
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    submission_path = run_dir / "submission.json"
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    expected_tasks = set(solutions)
    if set(submission) != expected_tasks:
        raise ValueError(f"{run_dir}: submission task IDs do not match holdout30")
    if result.get("status") != "complete" or result.get("evaluated_task_count") != len(expected_tasks):
        raise ValueError(f"{run_dir}: incomplete result receipt")
    if progress.get("completed") != len(expected_tasks) or progress.get("total") != len(expected_tasks):
        raise ValueError(f"{run_dir}: incomplete progress receipt")
    if result.get("ttt_steps_per_task") != expected_ttt_steps:
        raise ValueError(f"{run_dir}: unexpected TTT steps")
    if result.get("airv_views") != 128 or result.get("eval_batch_size") != 100:
        raise ValueError(f"{run_dir}: unexpected AIRV settings")
    if result.get("unseen_task_embedding_init") != "mean_pretrained_task_embedding":
        raise ValueError(f"{run_dir}: unseen task embeddings were not initialized as declared")
    if result.get("new_task_count") != len(expected_tasks):
        raise ValueError(f"{run_dir}: expected exactly 30 newly appended task IDs")
    if Path(result["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"{run_dir}: checkpoint path mismatch")
    if result["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError(f"{run_dir}: checkpoint hash mismatch")
    if Path(result["challenges"]).resolve() != challenges_path.resolve():
        raise ValueError(f"{run_dir}: challenge path mismatch")
    if result["challenges_sha256"] != sha256(challenges_path):
        raise ValueError(f"{run_dir}: challenge hash mismatch")
    receipts = result.get("task_receipts", [])
    if {receipt["task_id"] for receipt in receipts} != expected_tasks:
        raise ValueError(f"{run_dir}: task receipts do not cover holdout30 exactly")
    verify_task_rng_receipts(result, receipts, expected_tasks)
    for receipt in receipts:
        if receipt["ttt_steps"] != expected_ttt_steps:
            raise ValueError(f"{run_dir}: per-task TTT step mismatch")
        if receipt["valid_views"] > receipt["generated_views"]:
            raise ValueError(f"{run_dir}: valid AIRV count exceeds generated count")
    independent = score_submission(submission, solutions)
    reported = result.get("score")
    for field in ("score", "max_score", "percentage"):
        if abs(float(reported[field]) - float(independent[field])) > 1e-9:
            raise ValueError(f"{run_dir}: reported {field} disagrees with independent score")
    if set(reported["fully_solved_tasks"]) != set(independent["fully_solved_tasks"]):
        raise ValueError(f"{run_dir}: reported solved-task set disagrees")
    return {
        "run_dir": str(run_dir),
        "result_sha256": sha256(run_dir / "result.json"),
        "progress_sha256": sha256(run_dir / "progress.json"),
        "submission_sha256": sha256(submission_path),
        "independent_score": independent,
        "elapsed_seconds": result["elapsed_seconds"],
        "task_receipts": receipts,
    }


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    root = args.root.resolve()
    train_dir = root / "runs" / args.train_run
    baseline_dir = root / "runs" / args.baseline_run
    ttt_dir = root / "runs" / args.ttt_run
    data_dir = root / "data" / "nvarc_v2_base_privateids_holdout30"
    verification_dir = root / "verification"
    marker = verification_dir / "VERIFY_COMPLETE"
    if marker.exists():
        print(f"Already verified: {verification_dir}")
        return 0
    required_train = ["COMPLETE", "result.json", "model.pt", "config.json"]
    missing_train = [name for name in required_train if not (train_dir / name).exists()]
    if missing_train:
        raise FileNotFoundError(f"training run missing {missing_train}")
    if (train_dir / "FAILED").exists():
        raise ValueError("training FAILED marker exists")
    # Do not open labels until both prediction files and completion receipts exist.
    for run_dir in (baseline_dir, ttt_dir):
        for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
            if not (run_dir / name).exists():
                raise FileNotFoundError(f"predictions are not frozen: {run_dir / name}")

    challenges_path = data_dir / "holdout30_challenges.json"
    solutions_path = data_dir / "holdout30_solutions.json"
    manifest_path = data_dir / "manifest.json"
    train_challenges_path = data_dir / "challenges.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("dataset manifest is not complete")
    for section in ("inputs", "outputs"):
        for name, receipt in manifest[section].items():
            path = Path(receipt["path"])
            if not path.is_file() or sha256(path) != receipt["sha256"]:
                raise ValueError(f"dataset manifest hash mismatch: {section}.{name}")
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    if len(challenges) != 30:
        raise ValueError("holdout panel is not exactly 30 tasks")
    for task_id, task in challenges.items():
        if any("output" in query for query in task["test"]):
            raise ValueError(f"{task_id}: challenge file contains a held-out test output")
    if sha256(challenges_path) != manifest["outputs"]["holdout_challenges"]["sha256"]:
        raise ValueError("holdout challenge hash disagrees with dataset manifest")
    if sha256(solutions_path) != manifest["outputs"]["holdout_solutions"]["sha256"]:
        raise ValueError("holdout solution hash disagrees with dataset manifest")
    label_safety = manifest["label_safety"]
    if label_safety["holdout_support_examples_seen_in_pretraining"] != 0:
        raise ValueError("holdout support examples leaked into pretraining")
    if label_safety["holdout_task_ids_seen_in_pretraining"] != 0:
        raise ValueError("holdout task IDs leaked into pretraining")
    expected_raw = {raw_task_id(task_id) for task_id in challenges}
    if expected_raw != set(label_safety["excluded_base_holdout_ids"]):
        raise ValueError("manifest excluded-ID set differs from holdout30")
    train_challenges = json.loads(train_challenges_path.read_text(encoding="utf-8"))
    counts = manifest["counts"]
    if int(counts["mixture_tasks"]) != len(train_challenges):
        raise ValueError("manifest mixture task count disagrees with training challenges")
    if (
        int(counts["base_tasks_excluded_as_holdout"]) != len(challenges)
        or int(label_safety["evaluation_test_outputs_in_challenges"]) != 0
        or not label_safety["nvarc_test_outputs_flattened_for_pretraining"]
    ):
        raise ValueError("dataset construction or holdout-count contract drift")
    if expected_raw & {raw_task_id(task_id) for task_id in train_challenges}:
        raise ValueError("holdout task ID appears in pretraining challenges")

    train_result = json.loads((train_dir / "result.json").read_text(encoding="utf-8"))
    train_config = json.loads((train_dir / "config.json").read_text(encoding="utf-8"))
    verify_training_config(train_config)
    checkpoint = train_dir / "model.pt"
    checkpoint_sha = sha256(checkpoint)
    if train_result["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("final training checkpoint hash mismatch")
    if train_config["data_sha256"] != sha256(train_challenges_path):
        raise ValueError("training data hash mismatch")

    import torch

    checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_ids = {raw_task_id(str(task_id)) for task_id in checkpoint_payload.get("task_ids", [])}
    del checkpoint_payload
    if expected_raw & checkpoint_ids:
        raise ValueError("holdout task ID is present in the checkpoint embedding table")

    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    if set(solutions) != set(challenges):
        raise ValueError("holdout challenge and solution task IDs differ")
    baseline = verify_eval(
        baseline_dir,
        expected_ttt_steps=0,
        checkpoint=checkpoint,
        challenges_path=challenges_path,
        solutions=solutions,
    )
    ttt = verify_eval(
        ttt_dir,
        expected_ttt_steps=1000,
        checkpoint=checkpoint,
        challenges_path=challenges_path,
        solutions=solutions,
    )
    repo = root / "repo"
    code_receipt = reproduction_code_receipt(repo)
    report = {
        "status": "verified_complete",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "training": {
            "run_dir": str(train_dir),
            "result_sha256": sha256(train_dir / "result.json"),
            "config_sha256": sha256(train_dir / "config.json"),
            "checkpoint_sha256": checkpoint_sha,
            "elapsed_seconds": train_result["elapsed_seconds"],
            "training_elapsed_seconds": train_result["training_elapsed_seconds"],
            "peak_gpu_allocated_bytes": train_result["peak_gpu_allocated_bytes"],
            "peak_gpu_reserved_bytes": train_result["peak_gpu_reserved_bytes"],
            "epochs": train_config["epochs"],
            "batch_size": train_config["batch_size"],
            "gradient_accumulation_steps": train_config["gradient_accumulation_steps"],
            "checkpoint_every_epochs": train_config["checkpoint_epochs"],
            "max_augments": train_config["max_augments"],
            "optimizer": train_config["optimizer"],
            "normuon_lr": train_config["normuon_lr"],
            "adamw_lr": train_config["adamw_lr"],
            "warmup_pct": train_config["warmup_pct"],
            "decay_start_pct": train_config["wsd_decay_start_pct"],
            "seed": train_config["seed"],
        },
        "data_safety": {
            "manifest_sha256": sha256(manifest_path),
            "train_challenges_sha256": sha256(train_challenges_path),
            "holdout_challenges_sha256": sha256(challenges_path),
            "holdout_solutions_sha256": sha256(solutions_path),
            "holdout_tasks": len(challenges),
            "holdout_test_outputs_in_challenges": 0,
            "checkpoint_holdout_id_overlap": 0,
            "training_challenge_holdout_id_overlap": 0,
            "manifest_label_safety": label_safety,
            "manifest_counts": counts,
            "all_manifest_input_output_hashes_verified": True,
        },
        "baseline_airv128": baseline,
        "ttt1000_airv128": ttt,
        "reproduction": {
            "code_sha256": code_receipt,
            "private_submission": {
                "solutions_argument_omitted": True,
                "checkpoint": str(checkpoint),
                "fresh_embedding_initialization": "one appended mean-pretrained row per unseen task",
                "state_reset": "reload the frozen checkpoint before every task",
                "task_rng_reset": TASK_RNG_SCOPE,
                "baseline_arguments": [
                    "--ttt-steps", "0", "--airv-views", "128", "--eval-batch-size", "100",
                    "--seed", "42",
                ],
                "ttt_arguments": [
                    "--ttt-steps", "1000", "--ttt-batch-size", "32",
                    "--ttt-max-augments", "300", "--ttt-normuon-lr", "0.0001",
                    "--ttt-adamw-lr", "0.0001", "--ttt-ema-rate", "0.999",
                    "--airv-views", "128", "--eval-batch-size", "100", "--seed", "42",
                ],
            },
        },
    }
    atomic_json(verification_dir / "final_verification.json", report)
    markdown = [
        "# mdlARC NVARC-v2 long-run verification",
        "",
        f"- Status: `{report['status']}`",
        f"- Checkpoint SHA256: `{checkpoint_sha}`",
        f"- AIRV128 baseline: `{baseline['independent_score']['score']}/30`",
        f"- TTT1000 + AIRV128: `{ttt['independent_score']['score']}/30`",
        "- Baseline macro best-attempt cell accuracy: "
        f"`{baseline['independent_score']['macro_best_attempt_cell_accuracy']:.6f}`",
        "- TTT macro best-attempt cell accuracy: "
        f"`{ttt['independent_score']['macro_best_attempt_cell_accuracy']:.6f}`",
        "- Holdout IDs in training challenges/checkpoint: `0/0`",
        "- Held-out test outputs in challenge prompts: `0`",
        "",
    ]
    report_path = verification_dir / "REPORT.md"
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text("\n".join(markdown), encoding="utf-8")
    temporary.replace(report_path)
    private_recipe = verification_dir / "PRIVATE_SUBMISSION_RECIPE.md"
    private_temporary = private_recipe.with_name(private_recipe.name + ".tmp")
    private_temporary.write_text(
        "\n".join(
            [
                "# Private submission recipe",
                "",
                "Use the frozen `model.pt` and the verified `ttt_airv.py`. For a private",
                "challenge file, omit `--solutions` completely. The evaluator appends one",
                "fresh mean-initialized embedding row per unseen task, reloads the frozen",
                "checkpoint before each task, adapts only on that task's demonstrations,",
                "and writes `submission.json` before any optional host-side scoring.",
                "",
                "Baseline flags: `--ttt-steps 0 --airv-views 128 --eval-batch-size 100 --seed 42`",
                "",
                "TTT flags: `--ttt-steps 1000 --ttt-batch-size 32 --ttt-max-augments 300 "
                "--ttt-normuon-lr 0.0001 --ttt-adamw-lr 0.0001 --ttt-ema-rate 0.999 "
                "--airv-views 128 --eval-batch-size 100 --seed 42`",
                "",
                "Supply only `--checkpoint`, `--challenges`, and `--run-dir` in addition",
                "to the relevant flags above.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    private_temporary.replace(private_recipe)
    marker.touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
