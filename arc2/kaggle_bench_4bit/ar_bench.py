"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: All-reduce microbenchmark for the 4xL4 Kaggle box, run with torchrun before the vLLM server starts. The
    bench8 profile put NCCL all-reduce at 62 of about 155 ms a step at 16 lanes (140 calls of 128 rows x 5120 bf16,
    441 us each), so this times bf16 all-reduces of the sizes vLLM sends under the NCCL settings in effect: across
    all four cards at 16, 64, 128 and 224 rows, and (since bench10) across two pairs of cards, the TP2 x DP2 layout,
    with both pairs reducing at once ("pairs", the real case) and with one pair alone (contention check). It prints
    one JSON line. Usage: torchrun --nproc_per_node 4 ar_bench.py LABEL
    AR_BENCH_CPU=1 runs the same logic on CPU with gloo (a laptop check that the pair groups cannot deadlock).
SRP/DRY check: Pass - measurement only.
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

CPU = os.environ.get("AR_BENCH_CPU") == "1"


def sync():
    if not CPU:
        torch.cuda.synchronize()


def timed(x, group, iters=200):
    for _ in range(20):
        dist.all_reduce(x, group=group)
    sync()
    t0 = time.time()
    for _ in range(iters):
        dist.all_reduce(x, group=group)
    sync()
    return round((time.time() - t0) / iters * 1e6, 1)


def main():
    dist.init_process_group("gloo" if CPU else "nccl")
    rank = dist.get_rank()
    if not CPU:
        torch.cuda.set_device(rank % torch.cuda.device_count())
    kw = {"dtype": torch.float32, "device": "cpu"} if CPU else {"dtype": torch.bfloat16, "device": "cuda"}
    out = {"label": sys.argv[1] if len(sys.argv) > 1 else "", "env": {k: v for k, v in os.environ.items()
                                                                       if k.startswith("NCCL_")}}
    if rank == 0 and not CPU:
        n = torch.cuda.device_count()
        out["p2p"] = {f"{i}-{j}": torch.cuda.can_device_access_peer(i, j) for i in range(n) for j in range(n) if i != j}
    for rows in (16, 64, 128, 224):
        x = torch.randn(rows, 5120, **kw)
        dist.barrier()
        out[f"us_{rows}x5120"] = timed(x, None)
    # TP2 x DP2: each pair holds half the lanes, so a pair reduces half the rows of the four-card case.
    pair = [dist.new_group([0, 1]), dist.new_group([2, 3])][rank // 2]
    for rows in (8, 32, 64, 112):
        x = torch.randn(rows, 5120, **kw)
        dist.barrier()
        out[f"pairs_us_{rows}x5120"] = timed(x, pair)
        dist.barrier()
        if rank < 2:                                   # pair 0-1 alone while 2-3 wait at the barrier
            out[f"pair_alone_us_{rows}x5120"] = timed(x, pair)
        dist.barrier()
    if rank == 0:
        print("AR_BENCH " + json.dumps(out), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
