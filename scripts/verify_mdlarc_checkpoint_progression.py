#!/usr/bin/env python3
"""Verify the local mdlARC checkpoint AIRV/TTT learning curve and receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from verify_mdlarc_long_private_eval import score_submission, valid_grid


EPOCHS = (50, 100, 200, 300, 400, 500, 600, 650)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_eval(
    run: Path,
    checkpoint: Path,
    challenges: Path,
    solutions: dict[str, Any],
    task_ids: list[str],
    ttt_steps: int,
    airv_views: int = 32,
) -> dict[str, Any]:
    for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
        if not (run / name).exists():
            raise FileNotFoundError(run / name)
    if (run / "FAILED").exists():
        raise ValueError(f"FAILED marker exists: {run}")
    result = load(run / "result.json")
    progress = load(run / "progress.json")
    submission = load(run / "submission.json")
    if set(submission) != set(task_ids):
        raise ValueError(f"task panel drift: {run}")
    if result["status"] != "complete" or int(result["evaluated_task_count"]) != len(task_ids):
        raise ValueError(f"incomplete result: {run}")
    if progress["completed"] != len(task_ids) or progress["total"] != len(task_ids):
        raise ValueError(f"incomplete progress: {run}")
    if int(result["ttt_steps_per_task"]) != ttt_steps:
        raise ValueError(f"TTT horizon drift: {run}")
    if ttt_steps > 0 and result.get("ttt_attention_backend") != "padded_sdpa":
        raise ValueError(f"unverified local TTT attention backend: {run}")
    if int(result["airv_views"]) != airv_views or int(result["eval_batch_size"]) != 32:
        raise ValueError(f"AIRV recipe drift: {run}")
    if result["unseen_task_embedding_init"] != "mean_pretrained_task_embedding":
        raise ValueError(f"unseen embedding initialization drift: {run}")
    if int(result["new_task_count"]) != 30:
        raise ValueError(f"fresh holdout embedding count drift: {run}")
    if Path(result["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"checkpoint path drift: {run}")
    if result["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError(f"checkpoint hash mismatch: {run}")
    if Path(result["challenges"]).resolve() != challenges.resolve():
        raise ValueError(f"challenge path drift: {run}")
    if result["challenges_sha256"] != digest(challenges):
        raise ValueError(f"challenge hash mismatch: {run}")
    if {row["task_id"] for row in result["task_receipts"]} != set(task_ids):
        raise ValueError(f"task receipt coverage mismatch: {run}")
    for task_id, outputs in submission.items():
        if len(outputs) != len(solutions[task_id]):
            raise ValueError(f"query count mismatch: {run} {task_id}")
        if any(
            set(output) != {"attempt_1", "attempt_2"}
            or not all(valid_grid(output[name]) for name in ("attempt_1", "attempt_2"))
            for output in outputs
        ):
            raise ValueError(f"invalid finalized submission grid: {run} {task_id}")
    independent = score_submission(submission, {task_id: solutions[task_id] for task_id in task_ids})
    embedded = result["score"]
    # ttt_airv's host scorer receives the full holdout solution file even when
    # generation is restricted to a diagnostic subset. Its numerator and
    # solved-task list must match the canonical panel score, while its
    # denominator/percentage intentionally remain relative to the full file.
    if abs(float(independent["score"]) - float(embedded["score"])) > 1e-9:
        raise ValueError(f"independent score mismatch: {run} score")
    if set(independent["fully_solved_tasks"]) != set(embedded["fully_solved_tasks"]):
        raise ValueError(f"independent solved-task mismatch: {run}")
    if int(embedded["max_score"]) != len(solutions):
        raise ValueError(f"embedded full-file denominator mismatch: {run}")
    expected_embedded_percentage = 100.0 * float(embedded["score"]) / len(solutions)
    if abs(expected_embedded_percentage - float(embedded["percentage"])) > 1e-9:
        raise ValueError(f"embedded full-file percentage mismatch: {run}")
    return {
        "run": run.name,
        "result_sha256": digest(run / "result.json"),
        "progress_sha256": digest(run / "progress.json"),
        "submission_sha256": digest(run / "submission.json"),
        "elapsed_seconds": result["elapsed_seconds"],
        "embedded_full_file_score_receipt": embedded,
        "independent_score": independent,
    }


def main() -> int:
    root = parse_args().root.resolve()
    checkpoints = root / "checkpoints"
    runs = root / "runs"
    data = root / "data"
    challenges_path = data / "holdout30_challenges.json"
    solutions_path = data / "holdout30_solutions.json"
    manifest = load(data / "manifest.json")
    challenges = load(challenges_path)
    if len(challenges) != 30 or any("output" in query for task in challenges.values() for query in task["test"]):
        raise ValueError("holdout30 challenge is not label-safe")
    if digest(challenges_path) != manifest["outputs"]["holdout_challenges"]["sha256"]:
        raise ValueError("challenge manifest mismatch")
    # Freeze/validate every prediction artifact before opening labels.
    expected_runs = []
    for epoch in EPOCHS:
        checkpoint = checkpoints / f"model.epoch{epoch:03d}.pt"
        receipt = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
        if not checkpoint.is_file() or not receipt.is_file():
            raise FileNotFoundError(checkpoint)
        if receipt.read_text(encoding="utf-8").split()[0] != digest(checkpoint):
            raise ValueError(f"checkpoint receipt mismatch: epoch {epoch}")
        expected_runs.extend(
            [
                runs / f"epoch{epoch}_holdout30_airv32",
                runs / f"epoch{epoch}_first10_ttt100_airv32",
            ]
        )
    for run in expected_runs:
        for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
            if not (run / name).is_file():
                raise FileNotFoundError(run / name)

    if digest(solutions_path) != manifest["outputs"]["holdout_solutions"]["sha256"]:
        raise ValueError("solution manifest mismatch")
    solutions = load(solutions_path)
    if set(solutions) != set(challenges):
        raise ValueError("challenge/solution ID mismatch")
    first10 = sorted(challenges)[:10]
    rows = []
    for epoch in EPOCHS:
        checkpoint = checkpoints / f"model.epoch{epoch:03d}.pt"
        baseline = verify_eval(
            runs / f"epoch{epoch}_holdout30_airv32",
            checkpoint,
            challenges_path,
            solutions,
            sorted(challenges),
            0,
            32,
        )
        ttt = verify_eval(
            runs / f"epoch{epoch}_first10_ttt100_airv32",
            checkpoint,
            challenges_path,
            solutions,
            first10,
            100,
            32,
        )
        rows.append(
            {
                "epoch": epoch,
                "checkpoint_sha256": digest(checkpoint),
                "airv32_holdout30": baseline,
                "ttt100_airv32_first10": ttt,
            }
        )
    summary = {
        "status": "verified_complete",
        "protocol": "diagnostic mdlARC checkpoint learning curve",
        "challenge_sha256": digest(challenges_path),
        "solution_sha256": digest(solutions_path),
        "epochs": rows,
    }
    atomic_json(root / "summary.json", summary)
    lines = [
        "# Verified mdlARC checkpoint progression",
        "",
        "| Epoch | AIRV32 exact | AIRV32 macro cell | TTT100 exact | TTT100 macro cell |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        baseline = row["airv32_holdout30"]["independent_score"]
        ttt = row["ttt100_airv32_first10"]["independent_score"]
        lines.append(
            f"| {row['epoch']} | {baseline['score']:.2f}/30 | "
            f"{100 * baseline['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{ttt['score']:.2f}/10 | "
            f"{100 * ttt['macro_best_attempt_cell_accuracy']:.2f}% |"
        )
    report = root / "REPORT.md"
    temporary = report.with_name(report.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report)
    (root / "VERIFY_COMPLETE").touch()
    (root / "COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
