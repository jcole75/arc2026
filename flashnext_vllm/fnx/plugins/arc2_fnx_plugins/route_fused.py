"""MoE router in two Triton kernels for decode batches (ARC2_FNX_ROUTE_FUSED=1; with ARC2_FNX_SKIP_EXPERTS).

The router sits on every MoE layer's critical path, between the HC mix and the dispatch all-gather. In lev-f
(stack_ft, 17 rows per engine) it took ~48 us per layer, 48 layers per step:
  gate GEMM (bf16 2560 -> 340)   cuBLAS split-K 8 + splitKreduce   11.9 + 12.1 us   (the weights read in ~6.5 us)
  vLLM topk_softmax              moeSoftmax + moeTopK              2.5 + 11.3 us
  skip-4 refill (fused)          fill + _own_kernel + _refill      3.0 + 1.3 + 5.7 us
Here:
  gate      a split-K GEMM: each CTA writes its fp32 partial tile, the last CTA of a column tile (atomic ticket) adds
            the partials in split order and stores bf16, so one launch and a fixed summation order. The logits
            differ from cuBLAS's at the rounding level (a different fp32 order before the bf16 rounding).
            ARC2_FNX_ROUTE_GEMM=0 keeps cuBLAS.
  route     one CTA per row: the softmax, the row's top-k in vLLM's order (descending, ties to the lower expert
            id), its own top-<keep> marked in the batch's loaded set, a grid barrier, then the refill exactly as
            skip_experts._refill_kernel (same softmax expression, same candidate rule, same weights). Given the
            same logits it selects the same experts as topk_softmax + the fused refill; weights agree to fp32
            rounding (route_bench.py checks both).
Only for softmax routers without EPLB, bias or capture, at ARC2_FNX_SKIP_MIN_ROWS..64 rows (the grid barrier needs
every row's CTA resident; decode is <= 24 rows per engine); everything else takes the existing path.
"""
from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

log = logging.getLogger("vllm.arc2_fnx_plugins")
MAX_ROWS = 64


@triton.jit
def _gate_gemm_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, ticket_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    """out[M, N] (bf16) = x[M, K] @ w[N, K]^T; grid (cdiv(N, BN), SPLIT)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_per = K // SPLIT
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(pid_k * k_per, (pid_k + 1) * k_per, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(w_ptr + rn[:, None] * stride_wn + rk[None, :], mask=rn[:, None] < N, other=0.0,
                    eviction_policy="evict_first")
        acc += tl.dot(a, tl.trans(b))
    tile = ws_ptr + ((pid_k * tl.num_programs(0) + pid_n) * BM + rm[:, None]) * BN + tl.arange(0, BN)[None, :]
    tl.store(tile, acc)
    tl.debug_barrier()
    seen = tl.atomic_add(ticket_ptr + pid_n, 1, sem="acq_rel")
    if seen == SPLIT - 1:  # the last split of this column tile: add the partials in split order
        total = tl.zeros([BM, BN], dtype=tl.float32)
        for s in tl.static_range(SPLIT):
            part = ws_ptr + ((s * tl.num_programs(0) + pid_n) * BM + rm[:, None]) * BN + tl.arange(0, BN)[None, :]
            total += tl.load(part, cache_modifier=".cg")
        tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :], total.to(tl.bfloat16),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))
        tl.atomic_xchg(ticket_ptr + pid_n, 0)


@triton.jit
def _route_kernel(logits_ptr, stride_l, out_w_ptr, out_ids_ptr, loaded_ptr, bar_ptr, n_exp,
                  K: tl.constexpr, KEEP: tl.constexpr, T: tl.constexpr, BK: tl.constexpr, BE: tl.constexpr,
                  RENORM: tl.constexpr):
    """One program per row; grid = rows (all resident). bar_ptr: [count, generation]; loaded_ptr: 2 x BE int32,
    the half for this call's generation parity is all zeros on entry, this call zeroes the other half."""
    r = tl.program_id(0)
    n_rows = tl.num_programs(0)
    e = tl.arange(0, BE)
    em = e < n_exp
    x = tl.load(logits_ptr + r * stride_l + e, mask=em, other=float("-inf")).to(tl.float32)
    p = tl.where(em, tl.exp(x - tl.max(x, axis=0)), 0.0)
    s = p / tl.sum(p, axis=0)
    offs = tl.arange(0, BK)
    m = offs < K
    # vLLM's top-k order: the largest score first, ties to the lower expert id
    ids = tl.zeros([BK], dtype=tl.int32)
    work = tl.where(em, s, -1.0)
    for j in tl.static_range(K):
        best = tl.max(work, axis=0)
        pick = tl.min(tl.where(work == best, e, BE), axis=0)
        ids = tl.where(offs == j, pick, ids)
        work = tl.where(e == pick, -2.0, work)
    gen = tl.atomic_add(bar_ptr + 1, 0)
    cur = loaded_ptr + (gen & 1) * BE
    nxt = loaded_ptr + ((gen + 1) & 1) * BE
    tl.store(cur + ids, tl.full([BK], 1, tl.int32), mask=offs < KEEP)  # own picks join the loaded set
    span = (BE + n_rows - 1) // n_rows  # zero the other half for the next call (it served the previous one)
    z = r * span + tl.arange(0, BE)
    tl.store(nxt + z, tl.zeros([BE], dtype=tl.int32), mask=(z < (r + 1) * span) & (z < BE))
    tl.debug_barrier()
    arrived = tl.atomic_add(bar_ptr, 1, sem="acq_rel")
    if arrived == n_rows - 1:
        tl.atomic_xchg(bar_ptr, 0)
        tl.atomic_add(bar_ptr + 1, 1, sem="release")
    else:
        g = tl.atomic_add(bar_ptr + 1, 0, sem="acquire")
        while g == gen:
            g = tl.atomic_add(bar_ptr + 1, 0, sem="acquire")
    tl.debug_barrier()
    # skip_experts._refill_kernel with rank = slot (ids are already in rank order)
    loaded = tl.load(cur + e, mask=em, other=0, cache_modifier=".cg")
    own_slot = (m & (offs < KEEP)).to(tl.int32)
    own_hits = tl.sum(tl.where(ids[:, None] == e[None, :], own_slot[:, None], 0), axis=0)
    cand = tl.where((loaded > 0) & (own_hits == 0) & em, s, -1.0)
    out = tl.where(offs < KEEP, ids, 0)
    for j in tl.static_range(T - KEEP):  # the best loaded candidate, else the original pick in that place
        best = tl.max(cand, axis=0)
        pick = tl.min(tl.where(cand == best, e, BE), axis=0)
        tail = tl.sum(tl.where(offs == KEEP + j, ids, 0), axis=0)
        out = tl.where(offs == KEEP + j, tl.where(best >= 0.0, pick, tail), out)
        cand = tl.where(e == pick, -3.0, cand)
    out = tl.where(offs >= T, tl.sum(tl.where(offs == 0, ids, 0), axis=0), out)  # dropped slots: own top-1
    nw = tl.where(m & (offs < T), tl.sum(tl.where(out[:, None] == e[None, :], s[None, :], 0.0), axis=1), 0.0)
    if RENORM:
        nw = nw / tl.sum(nw, axis=0)
    tl.store(out_ids_ptr + r * K + offs, out.to(out_ids_ptr.dtype.element_ty), mask=m)
    tl.store(out_w_ptr + r * K + offs, nw.to(out_w_ptr.dtype.element_ty), mask=m)


class GateGemm:
    """The split-K gate GEMM with its workspace and tickets (one per device; calls are stream-ordered)."""
    BM, BN, BK, SPLIT = 32, 32, 128, 5

    def __init__(self):
        self.ws, self.tickets = {}, {}

    def supports(self, x: torch.Tensor, w: torch.Tensor) -> bool:
        return (x.dim() == 2 and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_cuda
                and 0 < x.shape[0] <= self.BM and x.shape[1] % (self.SPLIT * self.BK) == 0
                and x.stride(1) == 1 and w.stride(1) == 1)

    def __call__(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        n, k = w.shape
        tiles = triton.cdiv(n, self.BN)
        key = (x.device, tiles)
        if key not in self.ws:
            self.ws[key] = torch.empty(self.SPLIT * tiles * self.BM * self.BN, dtype=torch.float32, device=x.device)
            self.tickets[key] = torch.zeros(tiles, dtype=torch.int32, device=x.device)
        out = torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=x.device)
        _gate_gemm_kernel[(tiles, self.SPLIT)](x, w, out, self.ws[key], self.tickets[key], x.shape[0], n, k,
                                               x.stride(0), w.stride(0), out.stride(0), BM=self.BM, BN=self.BN,
                                               BK=self.BK, SPLIT=self.SPLIT, num_warps=4)
        return out


class Router:
    """The fused route for one device: barrier words and the double loaded set."""

    def __init__(self):
        self.state = {}

    def __call__(self, logits: torch.Tensor, k: int, keep: int, cap: int, renormalize: bool, ids_dtype):
        rows, n_exp = logits.shape
        be, bk = triton.next_power_of_2(n_exp), triton.next_power_of_2(k)
        key = (logits.device, be)
        if key not in self.state:
            self.state[key] = (torch.zeros(2, dtype=torch.int32, device=logits.device),
                               torch.zeros(2 * be, dtype=torch.int32, device=logits.device))
        bar, loaded = self.state[key]
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        out_w = torch.empty(rows, k, dtype=torch.float32, device=logits.device)
        out_ids = torch.empty(rows, k, dtype=ids_dtype or torch.int32, device=logits.device)
        _route_kernel[(rows,)](logits, logits.stride(0), out_w, out_ids, loaded, bar, n_exp, K=k, KEEP=keep, T=cap,
                               BK=bk, BE=be, RENORM=renormalize, num_warps=4)
        return out_w, out_ids


def install() -> None:
    from vllm.model_executor.layers.fused_moe.router import base_router as br
    from vllm.model_executor.models import qwen3_next

    from .skip_experts import capped

    if getattr(br.BaseRouter, "_arc2_route_fused", False):
        return
    if not os.environ.get("ARC2_FNX_SKIP_EXPERTS"):
        raise ValueError("ARC2_FNX_ROUTE_FUSED needs ARC2_FNX_SKIP_EXPERTS (it fuses the refill)")
    keep = int(os.environ["ARC2_FNX_SKIP_EXPERTS"])
    lo = int(os.environ.get("ARC2_FNX_SKIP_MIN_ROWS", "24"))
    hi = min(MAX_ROWS, int(os.environ.get("ARC2_FNX_SKIP_MAX_ROWS", "1024")))
    topk = int(os.environ.get("ARC2_FNX_SKIP_TOPK", "0")) or None
    router, gemm = Router(), GateGemm()
    prev = br.BaseRouter._select_experts

    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, **kw):
        rows = router_logits.shape[0] if router_logits.dim() == 2 else -1
        k = getattr(self, "top_k", 0)
        if (type(self).__name__ == "FusedTopKRouter" and keep < k and lo <= rows <= hi
                and getattr(self, "scoring_func", "softmax") == "softmax" and getattr(self, "capture_fn", None) is None
                and getattr(self, "eplb_state", None) is None and hidden_states.shape[0] == rows):
            return router(router_logits, k, keep, capped(k, keep, topk), getattr(self, "renormalize", True),
                          topk_indices_dtype)
        return prev(self, hidden_states, router_logits, topk_indices_dtype, **kw)

    br.BaseRouter._select_experts = _select_experts
    br.BaseRouter._arc2_route_fused = True
    if os.environ.get("ARC2_FNX_ROUTE_GEMM", "1") == "1":
        init = qwen3_next.Qwen3NextSparseMoeBlock.__init__

        def __init__(self, *args, **kwargs):
            init(self, *args, **kwargs)
            gate = getattr(self, "gate", None)
            if gate is None or getattr(gate, "quant_method", None) is None:
                return
            stock = gate.forward

            def forward(x):
                if gemm.supports(x, gate.weight) and getattr(gate, "bias", None) is None:
                    return gemm(x, gate.weight), None
                return stock(x)

            gate.forward = forward

        init_wrapped = getattr(init, "__wrapped__", None)
        __init__.__wrapped__ = init_wrapped or init
        qwen3_next.Qwen3NextSparseMoeBlock.__init__ = __init__
    log.warning("arc2_fnx_plugins: fused MoE route (keep %d, cap %s, rows %d..%d), gate GEMM %s (pid %d)", keep,
                topk or "off", lo, hi, "split-K Triton" if os.environ.get("ARC2_FNX_ROUTE_GEMM", "1") == "1"
                else "stock", os.getpid())
