#!/usr/bin/env python3
"""Run four independent label-safe LLaDA TTT shards after a primary solver.

The coordinator never accepts a solutions file.  It begins by publishing the
primary submission byte-for-byte, assigns tasks using only visible challenge
geometry and a frozen label-free eligibility map, and atomically refreshes
``submission.json`` after every newly completed LLaDA task. Primary attempt 1
is immutable; a preregistered LLaDA candidate can fill attempt-2 slots.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any


FIXED_SECOND = "primary_1_llada_1"
FIXED_SECOND_LLADA2 = "primary_1_llada_2"
ELIGIBLE_SLOTS_ONLY = "eligible_primary_slots_from_llada"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def publish_submission(output_path: Path, scored_path: Path | None, payload: Any) -> None:
    atomic_json(output_path, payload)
    if scored_path is not None and scored_path.resolve() != output_path.resolve():
        atomic_json(scored_path, payload)


def normalize_grid(value: Any) -> list[list[int]] | None:
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        return None
    width = len(value[0])
    if width < 1 or any(len(row) != width for row in value):
        return None
    output: list[list[int]] = []
    for row in value:
        if not all(isinstance(cell, int) and not isinstance(cell, bool) for cell in row):
            return None
        output.append([int(cell) for cell in row])
    return output


def visible_task_cost(task: dict[str, Any]) -> tuple[int, int, int]:
    def cells(grid: Any) -> int:
        normalized = normalize_grid(grid)
        return sum(len(row) for row in normalized) if normalized is not None else 0

    train = task.get("train") or []
    test = task.get("test") or []
    cell_count = sum(
        cells(pair.get("input")) + cells(pair.get("output")) for pair in train if isinstance(pair, dict)
    ) + sum(cells(pair.get("input")) for pair in test if isinstance(pair, dict))
    return cell_count, len(train) + len(test), len(test)


def validate_inputs(challenges: dict[str, Any], primary: dict[str, Any]) -> list[str]:
    if sorted(challenges) != sorted(primary):
        raise ValueError("primary submission task set does not match challenges")
    for task_id, task in challenges.items():
        test = task.get("test") or []
        if not test or any(set(row) != {"input"} for row in test):
            raise ValueError(f"{task_id}: generator challenge contains a test label or malformed row")
        rows = primary[task_id]
        if not isinstance(rows, list) or len(rows) != len(test):
            raise ValueError(f"{task_id}: primary query-count mismatch")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"{task_id}: malformed primary attempt row")
            if normalize_grid(row["attempt_1"]) is None or normalize_grid(row["attempt_2"]) is None:
                raise ValueError(f"{task_id}: invalid primary grid")
    return sorted(challenges, key=lambda task_id: (*visible_task_cost(challenges[task_id]), task_id))


def round_robin_shards(task_ids: list[str], worker_count: int) -> list[list[str]]:
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    shards = [[] for _ in range(worker_count)]
    for index, task_id in enumerate(task_ids):
        shards[index % worker_count].append(task_id)
    return shards


def balanced_sjf_shards(
    task_ids: list[str], challenges: dict[str, Any], worker_count: int
) -> list[list[str]]:
    """Greedily balance visible cells, then keep each GPU's queue shortest-first."""
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    shards = [[] for _ in range(worker_count)]
    loads = [0 for _ in range(worker_count)]
    descending = sorted(
        task_ids,
        key=lambda task_id: (*visible_task_cost(challenges[task_id]), task_id),
        reverse=True,
    )
    for task_id in descending:
        worker = min(range(worker_count), key=lambda index: (loads[index], index))
        shards[worker].append(task_id)
        loads[worker] += visible_task_cost(challenges[task_id])[0]
    for shard in shards:
        shard.sort(key=lambda task_id: (*visible_task_cost(challenges[task_id]), task_id))
    return shards


def validate_eligible_slots(value: Any, challenges: dict[str, Any]) -> dict[str, list[dict[str, bool]]]:
    if not isinstance(value, dict) or sorted(value) != sorted(challenges):
        raise ValueError("eligible-slot task set does not match challenges")
    output: dict[str, list[dict[str, bool]]] = {}
    for task_id, task in challenges.items():
        rows = value[task_id]
        if (
            not isinstance(rows, list)
            or len(rows) != len(task["test"])
            or not all(
                isinstance(row, dict)
                and set(row) == {"attempt_1", "attempt_2"}
                and all(isinstance(row[name], bool) for name in ("attempt_1", "attempt_2"))
                for row in rows
            )
        ):
            raise ValueError(f"{task_id}: malformed eligible-slot rows")
        output[task_id] = rows
    return output


def shard_plan(template: dict[str, Any], task_ids: list[str], worker: int) -> dict[str, Any]:
    plan = copy.deepcopy(template)
    plan["run_id"] = f"{template['run_id']}_worker{worker}"
    plan["protocol"] = f"{template['protocol']}-worker{worker}"
    plan["panel"] = {
        **dict(template.get("panel") or {}),
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": None,
        "selection": "visible-SJF round-robin shard; no query labels",
    }
    plan.setdefault("interpretation", {})["live_training_uses_query_labels"] = False
    plan["interpretation"]["live_generation_uses_query_labels"] = False
    return plan


def valid_llada_rows(value: Any, challenges: dict[str, Any], allowed: set[str]) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, dict):
        return {}
    output: dict[str, list[dict[str, Any]]] = {}
    for task_id, rows in value.items():
        if task_id not in allowed or not isinstance(rows, list):
            continue
        if len(rows) != len(challenges[task_id]["test"]):
            continue
        normalized_rows: list[dict[str, Any]] = []
        valid = True
        for row in rows:
            if not isinstance(row, dict):
                valid = False
                break
            first = normalize_grid(row.get("attempt_1"))
            second = normalize_grid(row.get("attempt_2"))
            if first is None or second is None:
                valid = False
                break
            normalized_rows.append({"attempt_1": first, "attempt_2": second})
        if valid:
            output[task_id] = normalized_rows
    return output


def collect_predictions(
    shard_roots: list[Path], checkpoint: int, challenges: dict[str, Any]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    source_hashes: dict[str, str] = {}
    for index, root in enumerate(shard_roots):
        path = root / f"submission_step_{checkpoint}.json"
        if not path.is_file():
            continue
        value = valid_llada_rows(load(path), challenges, set(challenges))
        overlap = set(predictions).intersection(value)
        if overlap:
            raise ValueError(f"duplicate LLaDA task predictions: {sorted(overlap)}")
        predictions.update(value)
        source_hashes[str(index)] = sha256(path)
    return predictions, source_hashes


def merge_submission(
    primary: dict[str, list[dict[str, Any]]],
    llada: dict[str, list[dict[str, Any]]],
    eligible_slots: dict[str, list[dict[str, bool]]] | None = None,
    *,
    fixed_second_llada_attempt: str = "attempt_1",
) -> dict[str, list[dict[str, Any]]]:
    if fixed_second_llada_attempt not in {"attempt_1", "attempt_2"}:
        raise ValueError(f"invalid fixed-second LLaDA attempt: {fixed_second_llada_attempt}")
    merged = copy.deepcopy(primary)
    for task_id, rows in llada.items():
        merged_rows = []
        for index, (primary_row, llada_row) in enumerate(zip(primary[task_id], rows, strict=True)):
            if eligible_slots is None:
                first = primary_row["attempt_1"]
                second = llada_row[fixed_second_llada_attempt]
            else:
                eligible = eligible_slots[task_id][index]
                first = llada_row["attempt_1"] if eligible["attempt_1"] else primary_row["attempt_1"]
                if eligible["attempt_2"]:
                    second = (
                        llada_row["attempt_2"]
                        if eligible["attempt_1"]
                        else llada_row[fixed_second_llada_attempt]
                    )
                    if second == first:
                        second = primary_row["attempt_2"]
                else:
                    second = primary_row["attempt_2"]
            merged_rows.append(
                {
                    "attempt_1": first,
                    "attempt_2": second,
                }
            )
        merged[task_id] = merged_rows
    return merged


def stop_processes(processes: list[subprocess.Popen[Any]]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.time() + 30
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            process.wait(timeout=max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            process.kill()
    for process in processes:
        if process.poll() is None:
            process.wait(timeout=10)


def main() -> int:  # noqa: PLR0912,PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-template", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--primary-submission", type=Path, required=True)
    parser.add_argument("--eligible-slots", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--pythonpath", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--submission-path",
        type=Path,
        help="Optional externally scored submission path updated after every checkpoint.",
    )
    parser.add_argument("--gpu-indices", default="0,1,2,3")
    parser.add_argument("--checkpoint", type=int, default=64)
    parser.add_argument(
        "--fixed-second-llada-attempt",
        choices=("attempt_1", "attempt_2"),
        default="attempt_1",
        help="Frozen LLaDA candidate used when no eligible-slot map is supplied.",
    )
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--final-buffer-seconds", type=float, default=600)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--launch-stagger-seconds", type=float, default=10)
    args = parser.parse_args()
    if any(action.dest == "solutions" for action in parser._actions):
        raise SystemExit("production coordinator must not accept solutions")

    gpu_indices = [int(value) for value in args.gpu_indices.split(",") if value.strip()]
    if not gpu_indices or len(set(gpu_indices)) != len(gpu_indices):
        raise SystemExit("gpu indices must be a non-empty unique list")
    template = load(args.plan_template)
    challenges = load(args.challenges)
    primary = load(args.primary_submission)
    ordered_all = validate_inputs(challenges, primary)
    eligible_slots = (
        validate_eligible_slots(load(args.eligible_slots), challenges) if args.eligible_slots is not None else None
    )
    if eligible_slots is not None:
        policy = ELIGIBLE_SLOTS_ONLY
    else:
        policy = (
            FIXED_SECOND_LLADA2
            if args.fixed_second_llada_attempt == "attempt_2"
            else FIXED_SECOND
        )
    ordered = (
        [task_id for task_id in ordered_all if any(any(row.values()) for row in eligible_slots[task_id])]
        if eligible_slots is not None
        else ordered_all
    )
    checkpoints = [int(value) for value in template["ttt"]["evaluation_checkpoints"]]
    if args.checkpoint not in checkpoints:
        raise SystemExit("selected checkpoint is not present in the plan template")
    if template["label_safety"]["generator_solution_argument_supported"] is not False:
        raise SystemExit("plan template does not forbid solution arguments")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    publish_submission(output / "submission.json", args.submission_path, primary)
    active_gpu_indices = gpu_indices[: min(len(gpu_indices), len(ordered))]
    shards = (
        balanced_sjf_shards(ordered, challenges, len(active_gpu_indices))
        if active_gpu_indices
        else []
    )
    atomic_json(
        output / "schedule.json",
        {
            "policy": policy,
            "visible_task_order": ordered,
            "requested_gpu_indices": gpu_indices,
            "active_gpu_indices": active_gpu_indices,
            "shards": shards,
            "shard_policy": "visible-cell greedy balance; visible-SJF within each worker",
            "checkpoint": args.checkpoint,
            "fixed_second_llada_attempt": args.fixed_second_llada_attempt,
            "deadline_unix": args.deadline_unix,
            "final_buffer_seconds": args.final_buffer_seconds,
            "challenge_sha256": sha256(args.challenges),
            "primary_submission_sha256": sha256(args.primary_submission),
            "eligible_slots_sha256": (sha256(args.eligible_slots) if args.eligible_slots is not None else None),
            "plan_template_sha256": sha256(args.plan_template),
            "runner_sha256": sha256(args.runner),
            "solutions_argument_supported": False,
        },
    )

    processes: list[subprocess.Popen[Any]] = []
    log_handles: list[Any] = []
    shard_roots: list[Path] = []
    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_term = signal.signal(signal.SIGTERM, request_stop)
    previous_int = signal.signal(signal.SIGINT, request_stop)
    started = time.time()
    try:
        for worker, (gpu, task_ids) in enumerate(zip(active_gpu_indices, shards, strict=True)):
            if time.time() >= args.deadline_unix - args.final_buffer_seconds:
                break
            shard_root = output / f"worker_{worker}"
            shard_root.mkdir()
            shard_roots.append(shard_root)
            plan_path = output / f"worker_{worker}_plan.json"
            atomic_json(plan_path, shard_plan(template, task_ids, worker))
            log_handle = (output / f"worker_{worker}.log").open("w", encoding="utf-8")
            log_handles.append(log_handle)
            environment = dict(os.environ)
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            environment["PYTHONPATH"] = args.pythonpath
            process = subprocess.Popen(
                [
                    str(args.python),
                    "-u",
                    str(args.runner),
                    "--plan",
                    str(plan_path),
                    "--challenges",
                    str(args.challenges),
                    "--model",
                    str(args.model),
                    "--initial-adapter",
                    str(args.initial_adapter),
                    "--output-dir",
                    str(shard_root),
                ],
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            processes.append(process)
            atomic_json(output / "pids.json", {str(i): p.pid for i, p in enumerate(processes)})
            if worker + 1 < len(active_gpu_indices) and args.launch_stagger_seconds > 0:
                time.sleep(args.launch_stagger_seconds)

        last_completed: set[str] = set()
        checkpoint_sequence = 0
        while processes and not stop_requested:
            predictions, source_hashes = collect_predictions(shard_roots, args.checkpoint, challenges)
            completed = set(predictions)
            if completed != last_completed:
                if not last_completed.issubset(completed):
                    raise RuntimeError("completed LLaDA task set regressed")
                merged = merge_submission(
                    primary,
                    predictions,
                    eligible_slots,
                    fixed_second_llada_attempt=args.fixed_second_llada_attempt,
                )
                publish_submission(output / "submission.json", args.submission_path, merged)
                checkpoint_sequence += 1
                atomic_json(
                    output / "progress.json",
                    {
                        "checkpoint_sequence": checkpoint_sequence,
                        "completed_task_count": len(completed),
                        "completed_task_ids": sorted(completed),
                        "remaining_task_count": len(ordered) - len(completed),
                        "source_submission_sha256": source_hashes,
                        "published_submission_sha256": sha256(output / "submission.json"),
                        "updated_unix": time.time(),
                    },
                )
                print(
                    f"published checkpoint={checkpoint_sequence} completed={len(completed)}",
                    flush=True,
                )
                last_completed = completed
            if all(process.poll() is not None for process in processes):
                break
            if time.time() >= args.deadline_unix - args.final_buffer_seconds:
                stop_requested = True
                break
            time.sleep(max(1.0, args.poll_seconds))
    finally:
        stop_processes(processes)
        for handle in log_handles:
            handle.close()
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)

    predictions, source_hashes = collect_predictions(shard_roots, args.checkpoint, challenges)
    publish_submission(
        output / "submission.json",
        args.submission_path,
        merge_submission(
            primary,
            predictions,
            eligible_slots,
            fixed_second_llada_attempt=args.fixed_second_llada_attempt,
        ),
    )
    returncodes = {str(index): process.returncode for index, process in enumerate(processes)}
    complete = len(predictions) == len(ordered)
    atomic_json(
        output / "run.json",
        {
            "status": "complete" if complete else "deadline_partial",
            "policy": policy,
            "task_count": len(challenges),
            "scheduled_task_count": len(ordered),
            "query_count": sum(len(task["test"]) for task in challenges.values()),
            "completed_task_count": len(predictions),
            "completed_task_ids": sorted(predictions),
            "selected_checkpoint": args.checkpoint,
            "fixed_second_llada_attempt": args.fixed_second_llada_attempt,
            "source_submission_sha256": source_hashes,
            "submission_sha256": sha256(output / "submission.json"),
            "scored_submission_path": (
                str(args.submission_path.resolve())
                if args.submission_path is not None
                else str((output / "submission.json").resolve())
            ),
            "worker_returncodes": returncodes,
            "wall_seconds": time.time() - started,
            "query_labels_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "solutions_argument_supported": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
