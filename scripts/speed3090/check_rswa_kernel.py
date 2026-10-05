#!/usr/bin/env python3
"""Exactness check of the patched Triton R-SWA attention (2D gap-skip, and 3D multi-query) against an fp32 PyTorch
reference of the R-SWA mask: key visible iff key <= query and (key < prefix_len or query - key < window).
Small shapes so it can run beside a live server. usage: ARC_TRITON_3D_MAXQ=4 check_rswa_kernel.py
"""
import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention

torch.manual_seed(1)
dev = "cuda"
NS, QL, HQ, HK, D, BS, SEG, ROWS = 2, 3, 24, 4, 256, 816, 16, 32
segm = (torch.empty(ROWS, HQ, SEG, D, device=dev), torch.empty(ROWS, HQ, SEG, device=dev),
        torch.empty(ROWS, HQ, SEG, device=dev))


def reference(q, k, v, depth, prefix, win, rswa):
    out = torch.empty(NS * QL, HQ, D, dtype=torch.float32, device=dev)
    keys = torch.arange(depth, device=dev)
    for s in range(NS):
        kk = k[s].float(); vv = v[s].float()              # [depth, HK, D]
        for t in range(QL):
            qpos = depth - QL + t
            vis = keys <= qpos
            if rswa:
                vis &= (keys < prefix) | ((qpos - keys) < win)
            qq = q[s * QL + t].float()                     # [HQ, D]
            kh = kk.repeat_interleave(HQ // HK, dim=1)     # [depth, HQ, D]
            vh = vv.repeat_interleave(HQ // HK, dim=1)
            sc = torch.einsum("hd,nhd->hn", qq, kh) * D ** -0.5
            sc[:, ~vis] = float("-inf")
            out[s * QL + t] = torch.einsum("hn,nhd->hd", sc.softmax(-1), vh)
    return out


for depth, prefix, win in ((9000, 5500, 4096), (16000, 5500, 4096), (30000, 3000, 8192)):
    nblk = (depth + BS - 1) // BS
    kc = torch.randn(NS * nblk, BS, HK, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn_like(kc)
    q = torch.randn(NS * QL, HQ, D, device=dev, dtype=torch.bfloat16)
    bt = torch.arange(NS * nblk, device=dev, dtype=torch.int32).view(NS, nblk)
    k = kc.view(NS, nblk * BS, HK, D)[:, :depth]; v = vc.view(NS, nblk * BS, HK, D)[:, :depth]
    cu = torch.arange(0, NS * QL + 1, QL, device=dev, dtype=torch.int32)
    seqused = torch.full((NS,), depth, device=dev, dtype=torch.int32)
    for rswa in (False, True):
        ref = reference(q, k, v, depth, prefix, win, rswa)
        for threed in (False, True):
            out = torch.empty_like(q)
            kw = dict(rswa_prefix_lens=torch.full((NS,), prefix, device=dev, dtype=torch.int32), rswa_window=win) if rswa else {}
            if threed:
                kw.update(seq_threshold_3D=ROWS, num_par_softmax_segments=SEG, softmax_segm_output=segm[0],
                          softmax_segm_max=segm[1], softmax_segm_expsum=segm[2])
            unified_attention(q, kc, vc, out, cu, QL, seqused, depth, D ** -0.5, True, (-1, -1), bt, 0, None, None,
                              None, **kw)
            err = (out.float() - ref).abs().max().item(); scale = ref.abs().max().item()
            print(f"depth {depth:>6} prefix {prefix} win {win} rswa={rswa!s:5} {'3D' if threed else '2D'}: "
                  f"max|err| {err:.2e} (ref max {scale:.2e})", flush=True)
