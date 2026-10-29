#!/usr/bin/env python3
"""Host-RAM KV tier feasibility, part 1 (Son, 28-Oct): how fast can GPUs gather QSA's selected KV rows straight from
pinned host memory (UVA, no copy engine)?

FN's QSA reads, per decode query and layer, 512 selected groups of 4 tokens (indexer_budget 2048, compress ratio 4);
one group's INT4 main K/V on a TP rank is 4 x 264 B = 1,056 B. A decode step on one engine is ~32 lanes x 2 queries
(MTP-1) x 13 layers x 512 groups = 426k group reads, 450 MB per GPU if none is cached on the GPU.

Each GPU (all of them at once, as in serving, plus GPU 0 alone) gathers that many random 1,056 B groups out of a
pinned host table of --host-gib GiB through a UVA view, and the same from a GPU-resident table; prints GB/s and ms per
decode step's worth of reads. stdout JSON; argv[1]: output file.
"""
import json
import sys
import threading
import time

import torch

GROUP_BYTES = 1056
STEP_GROUPS = 32 * 2 * 13 * 512


def bench(dev: int, host_gib: float, iters: int, out: dict, barrier: threading.Barrier | None) -> None:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    torch.cuda.set_device(dev)
    rows = int(host_gib * (1 << 30)) // GROUP_BYTES
    host = torch.empty((rows, GROUP_BYTES // 4), dtype=torch.int32, pin_memory=True)
    host.random_(0, 1 << 20)
    uva = get_accelerator_view_from_cpu_tensor(host)
    gpu_rows = min(rows, int(4 * (1 << 30)) // GROUP_BYTES)
    gpu = torch.randint(0, 1 << 20, (gpu_rows, GROUP_BYTES // 4), dtype=torch.int32, device=f"cuda:{dev}")
    res = {}
    for name, table, n in (("host_uva", uva, rows), ("gpu", gpu, gpu_rows)):
        idx = torch.randint(0, n, (STEP_GROUPS,), device=f"cuda:{dev}")
        dst = torch.empty((STEP_GROUPS, GROUP_BYTES // 4), dtype=torch.int32, device=f"cuda:{dev}")
        torch.index_select(table, 0, idx, out=dst)
        torch.cuda.synchronize()
        if barrier is not None:
            barrier.wait()
        t = time.perf_counter()
        for _ in range(iters):
            torch.index_select(table, 0, idx, out=dst)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / iters
        res[name] = {"ms_per_step": round(dt * 1000, 2), "GBps": round(STEP_GROUPS * GROUP_BYTES / dt / 1e9, 1)}
        if barrier is not None:
            barrier.wait()
    out[dev] = res


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    n = torch.cuda.device_count()
    result = {"gpus": n, "step_groups": STEP_GROUPS, "group_bytes": GROUP_BYTES, "step_MB": STEP_GROUPS * GROUP_BYTES / 1e6}
    alone: dict = {}
    bench(0, 4.0, 10, alone, None)
    result["gpu0_alone"] = alone[0]
    together: dict = {}
    barrier = threading.Barrier(n)
    threads = [threading.Thread(target=bench, args=(d, 4.0, 10, together, barrier)) for d in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    result["all_at_once"] = together
    print(json.dumps(result), flush=True)
    if path:
        open(path, "w").write(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
