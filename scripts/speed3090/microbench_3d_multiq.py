#!/usr/bin/env python3
"""2D vs split-KV 3D Triton attention for MTP-verify-shaped batches (3090 speed study, 2026-10-05).

7 sequences x 3 query tokens, 24 q heads / 4 kv heads / head 256, bf16 KV. Checks that the 3D path (enabled by
ARC_TRITON_3D_MAXQ, patch 7) gives the same output as 2D, with and without R-SWA, and times both.
usage: ARC_TRITON_3D_MAXQ=4 microbench_3d_multiq.py
"""
import os

import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention

assert os.environ.get("ARC_TRITON_3D_MAXQ"), "set ARC_TRITON_3D_MAXQ=4 to allow the 3D path"
torch.manual_seed(0)
dev = "cuda"
NS, QL, HQ, HK, D, BS, SEG, ROWS = 7, 3, 24, 4, 256, 816, 16, 32
PREFIX, WIN = 5500, 4096
segm_out = torch.empty(ROWS, HQ, SEG, D, device=dev, dtype=torch.float32)
segm_max = torch.empty(ROWS, HQ, SEG, device=dev, dtype=torch.float32)
segm_sum = torch.empty(ROWS, HQ, SEG, device=dev, dtype=torch.float32)


def make(depth):
    nblk = (depth + BS - 1) // BS
    k = torch.randn(NS * nblk + 1, BS, HK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(NS * QL, HQ, D, device=dev, dtype=torch.bfloat16)
    cu = torch.arange(0, NS * QL + 1, QL, device=dev, dtype=torch.int32)
    seqused = torch.full((NS,), depth, device=dev, dtype=torch.int32)
    bt = torch.arange(NS * nblk, device=dev, dtype=torch.int32).view(NS, nblk)
    return q, k, v, cu, seqused, bt


def call(t, depth, threed, rswa):
    q, k, v, cu, seqused, bt = t
    out = torch.empty_like(q)
    kw = dict(rswa_prefix_lens=torch.full((NS,), PREFIX, device=dev, dtype=torch.int32), rswa_window=WIN) if rswa else {}
    if threed:
        kw.update(seq_threshold_3D=ROWS, num_par_softmax_segments=SEG, softmax_segm_output=segm_out,
                  softmax_segm_max=segm_max, softmax_segm_expsum=segm_sum)
    unified_attention(q, k, v, out, cu, QL, seqused, depth, D ** -0.5, True, (-1, -1), bt, 0, None, None, None, **kw)
    return out


def timed(f):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(20):
        f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / 20


for depth in (4000, 9000, 16000):
    t = make(depth)
    for rswa in (False, True):
        a, b = call(t, depth, False, rswa), call(t, depth, True, rswa)
        err = (a.float() - b.float()).abs().max().item()
        t2 = timed(lambda: call(t, depth, False, rswa)); t3 = timed(lambda: call(t, depth, True, rswa))
        print(f"depth {depth:>6} rswa={rswa!s:5}: 2D {t2:6.3f} ms  3D {t3:6.3f} ms  ({t2 / t3:4.1f}x)  max|diff| {err:.2e}",
              flush=True)
    del t; torch.cuda.empty_cache()
