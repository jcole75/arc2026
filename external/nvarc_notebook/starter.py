import os
import time
import json
import torch
import argparse
import torch.multiprocessing as mp
from functools import partial


print = partial(print, flush=True)


def parse_public_keys(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def is_competition_rerun():
    value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
    return value in {"1", "true", "t", "yes", "y", "on"}


def grid_area(grid):
    if not isinstance(grid, list) or not grid:
        return 0
    width = len(grid[0]) if isinstance(grid[0], list) else 0
    return len(grid) * width


def estimate_puzzle_cost(task):
    """Estimate hidden-safe relative runtime from challenge contents only.

    Test solutions are unavailable in hidden reruns, so this intentionally uses
    train input/output grids and test input grids. The score is only for queue
    ordering; it is not used to skip tasks.
    """
    if not isinstance(task, dict):
        return {
            "cost": 0,
            "train_pairs": 0,
            "test_items": 0,
            "train_cells": 0,
            "test_input_cells": 0,
            "estimated_output_cells": 0,
        }

    train = list(task.get("train") or [])
    tests = list(task.get("test") or [])
    train_input_cells = sum(grid_area(pair.get("input")) for pair in train if isinstance(pair, dict))
    train_output_cells = sum(grid_area(pair.get("output")) for pair in train if isinstance(pair, dict))
    test_input_cells = sum(grid_area(item.get("input")) for item in tests if isinstance(item, dict))

    train_pairs = max(1, len(train))
    test_items = max(1, len(tests))
    avg_train_input = train_input_cells / train_pairs
    avg_train_output = train_output_cells / train_pairs
    output_ratio = avg_train_output / max(1.0, avg_train_input)
    estimated_output_cells = int(round(test_input_cells * max(0.25, min(4.0, output_ratio))))

    train_aug = int(os.getenv("NVARC_TRAIN_AUGS", os.getenv("TRAIN_AUG_PERMUTE_N", "16")) or 16)
    eval_aug = int(os.getenv("NVARC_EVAL_AUGS", os.getenv("INFERENCE_AUG_PERMUTE_N", "2")) or 2)
    rescore_aug = int(os.getenv("RESCORE_AUG_PERMUTE_N", "1") or 1)

    support_cells = train_input_cells + train_output_cells
    train_cost = train_aug * (support_cells + avg_train_input + avg_train_output)
    inference_cost = eval_aug * test_items * (support_cells + test_input_cells + estimated_output_cells)
    rescore_cost = rescore_aug * test_items * (support_cells + estimated_output_cells)
    multi_item_penalty = max(0, test_items - 1) * support_cells

    return {
        "cost": float(train_cost + inference_cost + rescore_cost + multi_item_penalty),
        "train_pairs": len(train),
        "test_items": len(tests),
        "train_cells": int(support_cells),
        "test_input_cells": int(test_input_cells),
        "estimated_output_cells": int(estimated_output_cells),
    }


def order_selected_keys(data, selected_keys):
    order = str(os.getenv("NVARC_QUEUE_ORDER", "cost_desc") or "cost_desc").strip().lower()
    if order in {"key", "key_asc", "sorted", "lex"}:
        ordered = sorted(selected_keys)
    elif order in {"input", "original", "none", "off"}:
        ordered = list(selected_keys)
    elif order in {"cost_asc", "small_first"}:
        ordered = sorted(selected_keys, key=lambda key: (estimate_puzzle_cost(data.get(key))["cost"], key))
    else:
        order = "cost_desc"
        ordered = sorted(selected_keys, key=lambda key: (-estimate_puzzle_cost(data.get(key))["cost"], key))

    if env_bool("NVARC_QUEUE_PRINT_COSTS", True):
        estimates = [(key, estimate_puzzle_cost(data.get(key))) for key in ordered]
        print(f"[NVARC scheduler] queue_order={order}; puzzle_count={len(estimates)}")
        for key, est in estimates[:20]:
            print(
                "[NVARC scheduler] "
                f"{key}: cost={est['cost']:.0f} train_pairs={est['train_pairs']} "
                f"test_items={est['test_items']} train_cells={est['train_cells']} "
                f"test_input_cells={est['test_input_cells']} "
                f"estimated_output_cells={est['estimated_output_cells']}"
            )
        if len(estimates) > 20:
            print(f"[NVARC scheduler] ... {len(estimates) - 20} more queued puzzle(s)")
    return ordered


def device_for_rank(rank):
    raw_devices = os.getenv("NVARC_CUDA_DEVICE_IDS") or os.getenv("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in raw_devices.split(",") if item.strip()]
    if rank < len(devices):
        return devices[rank]
    return str(rank)


def local_worker(rank, queue, end_time):
    os.environ["CUDA_VISIBLE_DEVICES"] = device_for_rank(rank)

    torch.set_default_device("cpu")

    # Fix Unsloth patching issue
    if rank > 0:
        while not os.path.exists(f"/kaggle/worker{rank-1}"):
            time.sleep(5)

    from arc_solver import worker

    with open(f"/kaggle/worker{rank}", "w") as f:
        f.write("Ok")

    print(f"[Rank {rank}] start!")

    worker(rank, queue, end_time)

    print(f"[Rank {rank}] done!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    args = parser.parse_args()

    rerun_mode = is_competition_rerun()

    data_path_override = os.getenv("NVARC_DATA_PATH", "").strip()
    if data_path_override:
        test_path = data_path_override
    elif rerun_mode:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
    else:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"

    with open(test_path, "r") as f:
        data = json.load(f)

    visible_gpu_count = torch.cuda.device_count()
    requested_procs = int(os.getenv("NVARC_NUM_PROCS", "0"))
    if visible_gpu_count <= 0:
        raise RuntimeError("No CUDA devices available for NVARC.")
    if requested_procs <= 0:
        requested_procs = visible_gpu_count
    nprocs = min(requested_procs, visible_gpu_count)

    public_keys = parse_public_keys(os.getenv("NVARC_PUBLIC_KEYS", ""))
    max_public_default = "0" if data_path_override else "1"
    max_public_puzzles = int(os.getenv("NVARC_MAX_PUBLIC_PUZZLES", max_public_default))

    selected_keys = []
    for key in sorted(data.keys()):
        if not rerun_mode and public_keys and key not in public_keys:
            continue
        selected_keys.append(key)

    if not rerun_mode and max_public_puzzles > 0:
        selected_keys = selected_keys[:max_public_puzzles]

    if not selected_keys:
        raise RuntimeError("No puzzles selected for the current NVARC run.")

    selected_keys = order_selected_keys(data, selected_keys)

    nprocs = min(nprocs, len(selected_keys))

    print(f"Launching {nprocs} worker(s) for {len(selected_keys)} puzzle(s): {selected_keys}")

    queue = mp.Manager().Queue()
    for key in selected_keys:
        queue.put(key)
    for _ in range(nprocs):
        queue.put(None)

    mp.spawn(local_worker, args=(queue, args.end_time), nprocs=nprocs)
