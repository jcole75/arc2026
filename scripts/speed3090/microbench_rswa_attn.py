#!/usr/bin/env python3
"""Micro-benchmark of vLLM's Triton unified attention under R-SWA (3090 speed study, 2026-10-04).

7 sequences, MTP verify shape (3 query tokens each), 24 q heads / 4 kv heads / head 256, bf16 KV, prefix 5,500,
window 4,096; times the kernel at several context depths with and without R-SWA. If the gap-skip patch is active,
the R-SWA time stays flat with depth.
"""
import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention

torch.manual_seed(0)
dev = "cuda"
NS, QL, HQ, HK, D, BS = 7, 3, 24, 4, 256, 816
PREFIX, WIN = 5500, 4096


def run(depth, rswa):
    nblk = (depth + BS - 1) // BS
    k = torch.randn(NS * nblk + 1, BS, HK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(NS * QL, HQ, D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.arange(0, NS * QL + 1, QL, device=dev, dtype=torch.int32)
    seqused = torch.full((NS,), depth, device=dev, dtype=torch.int32)
    bt = torch.arange(NS * nblk, device=dev, dtype=torch.int32).view(NS, nblk)
    pl = torch.full((NS,), PREFIX, device=dev, dtype=torch.int32)
    kw = dict(rswa_prefix_lens=pl, rswa_window=WIN) if rswa else {}
    args = (q, k, v, out, cu, QL, seqused, depth, D ** -0.5, True, (-1, -1), bt, 0, None, None, None)

    def f():
        unified_attention(*args, **kw)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(20):
        f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / 20


for depth in (9000, 16000, 32000, 48000):
    print(f"depth {depth:>6}: full {run(depth, False):7.3f} ms   rswa {run(depth, True):7.3f} ms  (per layer call)",
          flush=True)
