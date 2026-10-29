"""HC down + inject projection and hc_silu in one Triton kernel (ARC2_FNX_HC_FUSED=1; with the INT8 HC down, `hcd`).

Each hyper-connection mix (96 per step) runs, after the combine + RMSNorm:
  input_mix_weight_down_block_inject  INT8 [10240 -> 336] through w8a16's Triton kernel, split-K 8 with fp32 atomics:
                                      a zero fill, the GEMM, a bf16 copy (lev-f: 1.0 + 18.6 + 1.2 us at 17 rows)
  hc_silu on the first 320 columns    1.2 us
The weights are 3.4 MB, ~13 us at the L4's DRAM rate. Here one kernel: each CTA writes the fp32 partial of its
(column tile, K split), the last CTA of a column tile (atomic ticket) adds the partials in split order, stores the
bf16 projection and, for the lora columns, silu(x / hc) as hc_silu does (bf16 in, fp32 math, bf16 out). The sum
order is fixed (the atomics' is not), so the projection matches today's up to fp32 rounding (hc_bench.py).
Applies when the layer runs on w8a16's Triton kernel (int8 [K, N] + fp32 scales) and rows <= 64; else stock.
"""
from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

log = logging.getLogger("vllm.arc2_fnx_plugins")


@triton.jit
def _hcd_kernel(a_ptr, w_ptr, s_ptr, out_ptr, act_ptr, ws_ptr, ticket_ptr, M, N, K, G, LORA, stride_am, stride_wk,
                stride_sg, stride_om, stride_actm, HC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, SPLIT: tl.constexpr):
    """out[M, N] = a[M, K] @ (w[K, N] * s[k // G, N]) as bf16; act[M, :LORA] = silu(out[:, :LORA] / HC).
    grid (cdiv(N, BN), cdiv(M, BM), SPLIT); G % BK == 0."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    n_ok = offs_n < N
    tiles = K // BK
    per = tl.cdiv(tiles, SPLIT)
    t0 = pid_k * per
    t1 = tl.minimum(t0 + per, tiles)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + (t0 * BK + offs_k)[None, :]
    w_ptrs = w_ptr + (t0 * BK + offs_k)[:, None] * stride_wk + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for t in range(t0, t1):
        a = tl.load(a_ptrs, mask=m_ok[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_ok[None, :], other=0, eviction_policy="evict_first")
        part = tl.dot(a, w.to(a.dtype))
        s = tl.load(s_ptr + ((t * BK) // G) * stride_sg + offs_n, mask=n_ok, other=0.0)
        acc += part * s[None, :]
        a_ptrs += BK
        w_ptrs += BK * stride_wk
    tile_id = pid_m * tl.num_programs(0) + pid_n
    n_tiles = tl.num_programs(0) * tl.num_programs(1)
    rows = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    tl.store(ws_ptr + (pid_k * n_tiles + tile_id) * BM * BN + rows, acc)
    tl.debug_barrier()
    seen = tl.atomic_add(ticket_ptr + tile_id, 1, sem="acq_rel")
    if seen == SPLIT - 1:  # the last split of this tile: add the partials in split order, then the epilogue
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for sp in tl.static_range(SPLIT):
            total += tl.load(ws_ptr + (sp * n_tiles + tile_id) * BM * BN + rows, cache_modifier=".cg")
        y = total.to(tl.bfloat16)
        ok = m_ok[:, None] & n_ok[None, :]
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], y, mask=ok)
        x = y.to(tl.float32) / HC
        tl.store(act_ptr + offs_m[:, None] * stride_actm + offs_n[None, :], (x * tl.sigmoid(x)).to(tl.bfloat16),
                 mask=ok & (offs_n[None, :] < LORA))
        tl.atomic_xchg(ticket_ptr + tile_id, 0)


class HcDown:
    BM, BN, BK = 32, 64, 128

    def __init__(self, split: int):
        self.split = split
        self.ws, self.tickets = {}, {}

    def __call__(self, a, w, s, g, lora, hc):
        m, k = a.shape
        n = w.shape[1]
        if a.stride(1) != 1:
            a = a.contiguous()
        grid = (triton.cdiv(n, self.BN), triton.cdiv(m, self.BM), self.split)
        key = (a.device, grid[0], grid[1])
        if key not in self.ws:
            self.ws[key] = torch.empty(self.split * grid[0] * grid[1] * self.BM * self.BN, dtype=torch.float32,
                                       device=a.device)
            self.tickets[key] = torch.zeros(grid[0] * grid[1], dtype=torch.int32, device=a.device)
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
        act = torch.empty(m, lora, dtype=a.dtype, device=a.device)
        _hcd_kernel[grid](a, w, s, out, act, self.ws[key], self.tickets[key], m, n, k, g, lora, a.stride(0),
                          w.stride(0), s.stride(0), out.stride(0), act.stride(0), HC=hc, BM=self.BM, BN=self.BN,
                          BK=self.BK, SPLIT=self.split, num_warps=4, num_stages=3)
        return out, act


def int8_parts(layer):
    """(w int8 [K, N], s fp32 [K/G, N], G) if the layer runs on w8a16's Triton kernel, else None."""
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if kernel is None or type(kernel).__name__ != "Arc2W8A16Kernel":
        return None
    w, s = getattr(layer, kernel.w_q_name, None), getattr(layer, kernel.w_s_name, None)
    if w is None or s is None or w.dtype != torch.int8 or s.dtype != torch.float32:
        return None
    return w, s, kernel.g


def install() -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc_mod

    gr = hc_mod.GatedResidual
    if getattr(gr, "_arc2_hc_fused", False):
        return
    fused = HcDown(int(os.environ.get("ARC2_FNX_HC_SPLIT", "8")))
    max_rows = int(os.environ.get("ARC2_FNX_HC_MAX_ROWS", "64"))

    def down_silu(self, xn):
        """(lora after hc_silu, injection) as the stock mix computes them."""
        layer = self.input_mix_weight_down_block_inject
        parts = int8_parts(layer) if xn.dim() == 2 and 0 < xn.shape[0] <= max_rows else None
        g = parts[2] if parts else 0
        if parts is None or g % HcDown.BK or xn.shape[1] % HcDown.BK:
            down = layer(xn)
            lora, injection, _ = down.split([self.lora_rank, self.hc_count, self.pad_size], dim=-1)
            return hc_mod.hc_silu(lora, self.hc_count), injection
        down, lora = fused(xn, parts[0], parts[1], g, self.lora_rank, self.hc_count)
        return lora, down[:, self.lora_rank:self.lora_rank + self.hc_count]

    def mix(self, hidden_states):
        if not self.use_combine:
            return stock_mix(self, hidden_states)
        xn = hc_mod.grouped_gemma_rmsnorm(hidden_states, self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
        lora, injection = down_silu(self, xn)
        gate = self.input_mix_weight_up(lora)
        return hidden_states, hc_mod.hc_gate_mix(xn, gate, self.hc_count), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not self.use_combine:
            return stock_combine_and_mix(self, hidden_states, prev_block_output, prev_injection)
        hidden_states, xn = hc_mod.hc_combine_norm(hidden_states, prev_block_output, prev_injection,
                                                   self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
        lora, injection = down_silu(self, xn)
        gate = self.input_mix_weight_up(lora)
        return hidden_states, hc_mod.hc_gate_mix(xn, gate, self.hc_count), injection

    stock_mix, stock_combine_and_mix = gr.mix, gr.combine_and_mix
    gr.mix, gr.combine_and_mix = mix, combine_and_mix
    gr._arc2_hc_fused = True
    log.warning("arc2_fnx_plugins: HC down + silu fused (split %d, rows <= %d) (pid %d)", fused.split, max_rows,
                os.getpid())
