#!/usr/bin/env python3
"""Triton unified attention cost by KV dtype for MTP-verify batches (3090 speed study, 2026-10-05).
7 seqs x 3 query tokens, 24 q / 4 kv heads, head 256; bf16 KV vs int8_per_token_head KV, full vs R-SWA
(prefix 5.5k, window 4k), 2D kernel (stock behaviour for q_len > 1). Block size 816 as in the R-SWA servers."""
import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

torch.manual_seed(0)
dev = "cuda"
NS, QL, HQ, HK, D, BS = 7, 3, 24, 4, 256, 816
PREFIX, WIN = 5500, 4096


def run(depth, int8, rswa):
    nblk = (depth + BS - 1) // BS
    if int8:
        k = torch.randint(-127, 127, (NS * nblk + 1, BS, HK, D), device=dev, dtype=torch.int8)
        v = torch.randint_like(k, -127, 127)
        ks = torch.rand(NS * nblk + 1, BS, HK, device=dev, dtype=torch.float32) / 64
        vs = torch.rand_like(ks) / 64
        kw = dict(kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD, k_scale_cache=ks, v_scale_cache=vs)
    else:
        k = torch.randn(NS * nblk + 1, BS, HK, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        kw = {}
    q = torch.randn(NS * QL, HQ, D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.arange(0, NS * QL + 1, QL, device=dev, dtype=torch.int32)
    seqused = torch.full((NS,), depth, device=dev, dtype=torch.int32)
    bt = torch.arange(NS * nblk, device=dev, dtype=torch.int32).view(NS, nblk)
    if rswa:
        kw.update(rswa_prefix_lens=torch.full((NS,), PREFIX, device=dev, dtype=torch.int32), rswa_window=WIN)

    def f():
        unified_attention(q, k, v, out, cu, QL, seqused, depth, D ** -0.5, True, (-1, -1), bt, 0, None, None, None, **kw)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(20):
        f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / 20


for depth in (4000, 9000, 16000, 32000):
    r = {(i8, rs): run(depth, i8, rs) for i8 in (False, True) for rs in (False, True)}
    print(f"depth {depth:>6}: bf16 full {r[(False, False)]:6.3f}  bf16 rswa {r[(False, True)]:6.3f}  "
          f"int8pth full {r[(True, False)]:6.3f}  int8pth rswa {r[(True, True)]:6.3f}  ms/call", flush=True)
