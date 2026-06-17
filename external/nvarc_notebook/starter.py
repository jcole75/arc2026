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


def is_competition_rerun():
    value = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
    return value in {"1", "true", "t", "yes", "y", "on"}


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

    nprocs = min(nprocs, len(selected_keys))

    print(f"Launching {nprocs} worker(s) for {len(selected_keys)} puzzle(s): {selected_keys}")

    queue = mp.Manager().Queue()
    for key in selected_keys:
        queue.put(key)
    for _ in range(nprocs):
        queue.put(None)

    mp.spawn(local_worker, args=(queue, args.end_time), nprocs=nprocs)
