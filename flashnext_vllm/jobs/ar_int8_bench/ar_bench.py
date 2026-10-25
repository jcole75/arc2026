#!/usr/bin/env python3
"""INT8 all-reduce microbenchmark on 4x L4 (the 27B's TP4 all-reduce, research loop 10-25 00:47 P2).

Per call, at the 27B decode shapes (rows x 5120 bf16; rows = 56 no-MTP lanes, 168 = 56 lanes x 3 MTP-2 tokens, 80 / 240
for 80 lanes): (a) NCCL bf16 all_reduce (what vLLM's PyNccl runs), (b) two-step INT8: per-row-group-128 absmax quantize ->
all_to_all of each rank's quarter -> dequant + local fp32 sum -> quantize -> all_gather -> dequant, (c) the same with the
four bf16 collectives only (no quantize, to separate the algorithm from the compression). Times are CUDA-event medians over
ITERS calls after WARM, eager and inside one CUDA graph (vLLM captures decode). Also the numerical error of (b) vs (a).
Run: torchrun --nproc_per_node 4 ar_bench.py"""
import json, os, time
import torch
import torch.distributed as dist

ITERS, WARM, G = int(os.environ.get("ITERS", "200")), 20, 128


def qint8(x):  # x [R, H] bf16 -> int8 [R, H], scale [R, H/G] fp16
    R, H = x.shape
    g = x.float().view(R, H // G, G)
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(g / s).clamp(-127, 127).to(torch.int8)
    return q.view(R, H), s.squeeze(-1).half()


def dqint8(q, s):
    R, H = q.shape
    return (q.view(R, H // G, G).float() * s.float().unsqueeze(-1)).view(R, H)


def ar_int8(x, world):
    R, H = x.shape
    q, s = qint8(x)
    # all_to_all along rows: rank r receives every rank's rows [r*R/w, (r+1)*R/w)
    qi, si = torch.empty_like(q), torch.empty_like(s)
    dist.all_to_all_single(qi, q)
    dist.all_to_all_single(si, s)
    part = dqint8(qi, si).view(world, R // world, H).sum(0)  # fp32 partial sum of this rank's row slice
    q2, s2 = qint8(part.to(torch.bfloat16))
    qo = torch.empty((R, H), dtype=torch.int8, device=x.device)
    so = torch.empty((R, H // G), dtype=torch.float16, device=x.device)
    dist.all_gather_into_tensor(qo, q2)
    dist.all_gather_into_tensor(so, s2)
    return dqint8(qo, so).to(torch.bfloat16)


def ar_twostep_bf16(x, world):
    R, H = x.shape
    xi = torch.empty_like(x)
    dist.all_to_all_single(xi, x)
    part = xi.view(world, R // world, H).float().sum(0).to(torch.bfloat16)
    out = torch.empty_like(x)
    dist.all_gather_into_tensor(out, part)
    return out


def timeit(fn, graph=False):
    torch.cuda.synchronize()
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        run = g.replay
    else:
        run = fn
    for _ in range(WARM):
        run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); run(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    torch.manual_seed(1234 + rank)
    out = []
    for rows in (56, 80, 168, 240):
        H = 5120
        x = (torch.randn(rows, H, device=dev) * 0.05).to(torch.bfloat16)
        buf = x.clone()
        def ref():
            buf.copy_(x); dist.all_reduce(buf)
        res = {"rows": rows, "mb": round(rows * H * 2 / 1e6, 2)}
        for name, fn in (("bf16_allreduce", ref), ("twostep_bf16", lambda: ar_twostep_bf16(x, world)),
                         ("int8_twostep", lambda: ar_int8(x, world))):
            for graph in (False, True):
                try:
                    med, p90 = timeit(fn, graph)
                    res[f"{name}{'_graph' if graph else ''}_ms"] = round(med, 4)
                    res[f"{name}{'_graph' if graph else ''}_p90"] = round(p90, 4)
                except Exception as exc:  # noqa: BLE001
                    res[f"{name}{'_graph' if graph else ''}_err"] = repr(exc)[:160]
        buf.copy_(x); dist.all_reduce(buf)
        y = ar_int8(x, world)
        err = (y.float() - buf.float())
        res["int8_rel_err"] = round((err.norm() / buf.float().norm()).item(), 5)
        res["int8_max_abs_err"] = round(err.abs().max().item(), 5)
        out.append(res)
        if rank == 0:
            print(json.dumps(res), flush=True)
    if rank == 0:
        os.makedirs("/kaggle/working", exist_ok=True)
        with open("/kaggle/working/ar_bench.json", "w") as fh:
            json.dump({"world": world, "torch": torch.__version__, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
                       "results": out}, fh, indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
