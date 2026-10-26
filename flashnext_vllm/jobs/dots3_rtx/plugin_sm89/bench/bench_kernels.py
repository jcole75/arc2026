"""Kernel timings for the dots3_sm89 plugin (indexer logits + sparse decode).

  /home/jcole75/venv-vllm030/bin/python bench/bench_kernels.py [--json out.json]

Per-layer, per-call times at decode batch 1/8/24 (dots3 DSA shapes: 128
heads, 576/512, indexer 64x128, top-k 2048, block 64):
  * indexer decode logits at context 16k / 64k
  * sparse decode (page-size-1 Triton MLA) for BLOCK_H in {16,32,64}
  * indexer prefill logits for a 2048-token chunk against 16k gathered K
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tests"))

from conftest import DSA, pack_indexer_cache, quant_fp8_rows  # noqa: E402
from dots3_sm89 import indexer_kernels as ik  # noqa: E402
from dots3_sm89 import sparse_decode as sd  # noqa: E402

dev = torch.device("cuda")
H, D, TOPK, BS = DSA["index_n_heads"], DSA["index_head_dim"], DSA["index_topk"], DSA["block_size"]
AH, L, QK, ROW = DSA["num_heads"], DSA["kv_lora_rank"], DSA["qk_head_dim"], DSA["swa_row"]


def timeit(fn, iters=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def bench_indexer_decode(B, ctx, max_model_len, pages):
    max_blocks = (ctx + BS - 1) // BS
    num_blocks = B * max_blocks + 1
    k = torch.randn(num_blocks * BS, D, device=dev) * 0.5
    k_fp8, k_scale = quant_fp8_rows(k)
    # padded block stride (correctness of large NOTE strides is covered by the
    # tests; keep the bench buffer small enough for 24 x 64k contexts)
    kv, keep = pack_indexer_cache(k_fp8, k_scale, num_blocks, BS, pad_bytes=4096)
    bt = torch.randperm(num_blocks, device=dev)[: B * max_blocks].reshape(B, max_blocks).int().contiguous()
    q = torch.randn(B, 1, H, D, device=dev).to(torch.float8_e4m3fn)
    w = torch.rand(B, H, device=dev) * 0.1
    ctx_t = torch.full((B, 1), ctx, dtype=torch.int32, device=dev)
    return timeit(lambda: ik.fp8_paged_mqa_logits((q, None), kv, w, ctx_t, bt, None, max_model_len, pages_per_tile=pages))


def bench_indexer_prefill(M, N, bm, bn):
    k = torch.randn(N, D, device=dev) * 0.5
    k_fp8, k_scale = quant_fp8_rows(k)
    q = torch.randn(M, H, D, device=dev).to(torch.float8_e4m3fn)
    w = torch.rand(M, H, device=dev) * 0.1
    ks = torch.zeros(M, dtype=torch.int32, device=dev)
    ke = torch.arange(N - M + 1, N + 1, dtype=torch.int32, device=dev)
    return timeit(lambda: ik.fp8_mqa_logits((q, None), (k_fp8, k_scale), w, ks, ke, block_m=bm, block_n=bn), iters=5)


def bench_sparse_decode(T, block_h, block_n, splits, num_rows=400_000, num_warps=4):
    kv = torch.randn(num_rows, ROW, device=dev, dtype=torch.bfloat16)
    q = torch.randn(T, AH, QK, device=dev, dtype=torch.bfloat16)
    topk = torch.randint(0, num_rows, (T, TOPK), device=dev, dtype=torch.int32)
    cnt = torch.full((T,), TOPK, dtype=torch.int32, device=dev)
    o = torch.empty(T, AH, L, device=dev, dtype=torch.bfloat16)
    lse = torch.empty(T, AH, device=dev, dtype=torch.float32)
    logits = torch.empty(T, AH, splits, L + 1, device=dev, dtype=torch.float32)
    one = torch.tensor(1.0, device=dev)
    return timeit(lambda: sd.sparse_mla_decode(q, kv, topk, cnt, logits, o, lse, QK ** -0.5, one, L,
                                               num_kv_splits=splits, block_h=block_h, block_n=block_n,
                                               num_warps=num_warps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    res = {"gpu": torch.cuda.get_device_name(), "rows": []}
    print(res["gpu"])
    for B in (1, 8, 24):
        for ctx in (16384, 65536):
            for pages in (1, 2, 4):
                ms = bench_indexer_decode(B, ctx, 98304, pages)
                print(f"indexer decode  B={B:2d} ctx={ctx:6d} pages/tile={pages}: {ms:7.3f} ms")
                res["rows"].append(dict(kernel="indexer_decode", B=B, ctx=ctx, pages=pages, ms=ms))
    for bm, bn in ((4, 128), (8, 128), (4, 64), (2, 128)):
        ms = bench_indexer_prefill(2048, 16384, bm, bn)
        print(f"indexer prefill M=2048 N=16384 BLOCK_M={bm} BLOCK_N={bn}: {ms:7.3f} ms")
        res["rows"].append(dict(kernel="indexer_prefill", M=2048, N=16384, bm=bm, bn=bn, ms=ms))
    for T in (1, 8, 24):
        for block_h, warps in ((16, 4), (32, 4), (32, 8), (64, 8)):
            for block_n in (32, 64):
                splits = sd.choose_num_splits(T)
                try:
                    ms = bench_sparse_decode(T, block_h, block_n, splits, num_warps=warps)
                except Exception as e:  # shared-memory overflow etc.
                    print(f"sparse decode T={T:2d} BLOCK_H={block_h} BLOCK_N={block_n} warps={warps}: FAILED {type(e).__name__}")
                    continue
                print(f"sparse decode   T={T:2d} BLOCK_H={block_h} BLOCK_N={block_n} warps={warps} splits={splits}: {ms:7.3f} ms")
                res["rows"].append(dict(kernel="sparse_decode", T=T, block_h=block_h, block_n=block_n, warps=warps, splits=splits, ms=ms))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
