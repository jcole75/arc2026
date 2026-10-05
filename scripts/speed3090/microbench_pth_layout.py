#!/usr/bin/env python3
"""Is the int8_per_token_head packed cache layout what makes server attention 3x slower than the micro-benchmark?
Server layout (TritonAttentionBackend._pth_key_value_caches): physical [blocks, block_size, kv_heads, 2*(256+4)] int8,
K = [..., :260], V = [..., 260:], fp32 scales inline at byte 256 of each half. Compare with separate aligned tensors,
and with an aligned packing (2*(256+16): V starts at byte 272). 7 seqs x 3 verify tokens, R-SWA 5.5k + 4k, 2D."""
import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

torch.manual_seed(0)
dev = "cuda"
NS, QL, HQ, HK, D, BS = 7, 3, 24, 4, 256, 816
PREFIX, WIN = 5500, 4096


def caches(nb, layout):
    if layout == "separate":
        k = torch.randint(-127, 127, (nb, BS, HK, D), device=dev, dtype=torch.int8); v = torch.randint_like(k, -127, 127)
        ks = torch.rand(nb, BS, HK, device=dev) / 64; vs = torch.rand_like(ks) / 64
        return k, v, ks, vs
    pad = 4 if layout == "packed260" else 16
    half = D + pad
    kv = torch.randint(-127, 127, (nb, BS, HK, 2 * half), device=dev, dtype=torch.int8)
    k, v = kv[..., :half], kv[..., half:]
    base = torch.tensor([], dtype=torch.float32, device=dev).set_(kv.untyped_storage())
    st = kv.stride()  # in bytes (int8)
    mk = lambda off: torch.as_strided(base, (nb, BS, HK), (st[0] // 4, st[1] // 4, st[2] // 4), off // 4)  # noqa: E731
    ks, vs = mk(D), mk(half + D)
    ks.fill_(1 / 64); vs.fill_(1 / 64)
    return k, v, ks, vs


def run(depth, layout):
    nblk = (depth + BS - 1) // BS
    k, v, ks, vs = caches(NS * nblk + 1, layout)
    q = torch.randn(NS * QL, HQ, D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.arange(0, NS * QL + 1, QL, device=dev, dtype=torch.int32)
    seqused = torch.full((NS,), depth, device=dev, dtype=torch.int32)
    bt = torch.arange(NS * nblk, device=dev, dtype=torch.int32).view(NS, nblk)
    kw = dict(kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD, k_scale_cache=ks, v_scale_cache=vs,
              rswa_prefix_lens=torch.full((NS,), PREFIX, device=dev, dtype=torch.int32), rswa_window=WIN)

    def f():
        unified_attention(q, k, v, out, cu, QL, seqused, depth, D ** -0.5, True, (-1, -1), bt, 0, None, None, None, **kw)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        f()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / 20


for depth in (9000, 16000):
    print(f"depth {depth}: " + "  ".join(f"{lay} {run(depth, lay):6.3f} ms" for lay in ("separate", "packed260", "packed272")),
          flush=True)
