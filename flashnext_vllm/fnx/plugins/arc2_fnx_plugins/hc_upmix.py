"""HC silu + up projection + gate mix in one Triton kernel (ARC2_FNX_HC_UPMIX=BN,warps,stages; INT8 HC up).

Each hyper-connection mix (96 per step) ends with three launches after the down + inject projection:
  hc_silu           lora [M, 320] -> silu(lora / 4) as bf16                                   1.2 us
  up projection     INT8 [320 -> 10240] on w8a16's Triton kernel, bf16 gate [M, 10240] out  17 us at 24 rows
  hc_gate_mix       block_input[m, j] = sum_s sigmoid(gate[m, s*2560+j]) * xn[m, s*2560+j] / 4   2.3 us
The up weights are 3.3 MB (~11 us at the L4's DRAM rate); the gate makes a 0.5 MB round trip through memory.
Here one program owns a block of the 2,560 mixed columns for a block of rows: it applies silu to the lora tile as it
loads it, runs the up GEMM for the four streams' matching gate columns, rounds each gate tile to bf16 as the stock
kernel stores it, and mixes it with xn in stream order. Same math in the same order as the three stock kernels
(silu in fp32 rounded to bf16; per-K-tile dot * group scale in fp32 with the K tile w8a16's table serves for these
rows; bf16 gate; fp32 sigmoid mix in stream order, / 4), so the output is expected to be bitwise equal
(hc_upmix_bench.py checks it). Applies when input_mix_weight_up holds w8a16's int8 [K, N] + fp32 scales and rows <= 72
(the bench's range); else the stock path.
"""
from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

log = logging.getLogger("vllm.arc2_fnx_plugins")


@triton.jit
def _hc_upmix_kernel(lora_ptr, xn_ptr, w_ptr, s_ptr, out_ptr, M, K, G, HC_DIM, stride_lm, stride_xm, stride_wk,
                     stride_sg, stride_om, HC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[M, HC_DIM] = sum_s sigmoid(bf16(silu_bf16(lora) @ (w * s))[:, s*HC_DIM + j]) * xn[:, s*HC_DIM + j] / HC.
    grid (cdiv(HC_DIM, BN), cdiv(M, BM)); G % BK == 0, K % BK == 0."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    j_ok = offs_j < HC_DIM
    mix = tl.zeros((BM, BN), dtype=tl.float32)
    for stream in tl.static_range(HC):
        cols = stream * HC_DIM + offs_j
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for t in range(0, K // BK):
            a = tl.load(lora_ptr + offs_m[:, None] * stride_lm + (t * BK + offs_k)[None, :], mask=m_ok[:, None],
                        other=0.0).to(tl.float32) / HC
            y = (a * tl.sigmoid(a)).to(tl.bfloat16)  # hc_silu: fp32 math, bf16 store
            w = tl.load(w_ptr + (t * BK + offs_k)[:, None] * stride_wk + cols[None, :], mask=j_ok[None, :], other=0)
            part = tl.dot(y, w.to(tl.bfloat16))
            sc = tl.load(s_ptr + ((t * BK) // G) * stride_sg + cols, mask=j_ok, other=0.0)
            acc += part * sc[None, :]
        g = acc.to(tl.bfloat16).to(tl.float32)  # the up projection's bf16 output
        x = tl.load(xn_ptr + offs_m[:, None] * stride_xm + cols[None, :], mask=m_ok[:, None] & j_ok[None, :],
                    other=0.0).to(tl.float32)
        mix += tl.sigmoid(g) * x
    mix /= HC
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_j[None, :], mix.to(out_ptr.dtype.element_ty),
             mask=m_ok[:, None] & j_ok[None, :])


def parse(spec: str) -> tuple[int, int, int]:
    bn, warps, stages = (int(x) for x in spec.split(","))
    return bn, warps, stages


def upmix(lora: torch.Tensor, xn: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: int, hc: int,
          cfg: tuple[int, int, int]) -> torch.Tensor:
    """lora [M, K] bf16 (pre-silu, rows strided), xn [M, hc * D] bf16, w int8 [K, hc * D], s fp32 [K / g, hc * D].
    Row tile: the smallest power of two >= M, 16 to 128 (the weights are read once per row tile). K tile: the one
    w8a16's table serves the up projection at these rows, so the dots sum in the same order."""
    from .w8a16 import pick

    bn, warps, stages = cfg
    m, k = lora.shape
    bk = pick(m, k, w.shape[1], g)[2]
    bm = min(128, max(16, triton.next_power_of_2(m)))
    d = xn.shape[1] // hc
    out = torch.empty((m, d), dtype=xn.dtype, device=xn.device)
    grid = (triton.cdiv(d, bn), triton.cdiv(m, bm))
    _hc_upmix_kernel[grid](lora, xn, w, s, out, m, k, g, d, lora.stride(0), xn.stride(0), w.stride(0), s.stride(0),
                           out.stride(0), HC=hc, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages)
    return out


def int8_weights(layer):
    """(w int8 [K, N], s fp32 [K/G, N], G) when the layer runs on w8a16's Triton kernel (its processed tensors sit
    on the layer as qweight / scales), else None."""
    w, s = getattr(layer, "qweight", None), getattr(layer, "scales", None)
    if not isinstance(w, torch.Tensor) or not isinstance(s, torch.Tensor):
        return None
    if w.dtype != torch.int8 or s.dtype != torch.float32 or w.dim() != 2 or s.dim() != 2 or s.shape[1] != w.shape[1]:
        return None
    if w.shape[0] % s.shape[0]:
        return None
    return w, s, w.shape[0] // s.shape[0]


def install(spec: str) -> None:
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc_mod

    gr = hc_mod.GatedResidual
    if getattr(gr, "_arc2_hc_upmix", False):
        return
    cfg = parse(spec)
    max_rows = int(os.environ.get("ARC2_FNX_HC_UPMIX_MAX_ROWS", "72"))
    seen = {"fused": 0, "stock": 0}

    def tail(self, xn):
        """(block_input, injection) from xn as the stock mix computes them."""
        down = self.input_mix_weight_down_block_inject(xn)
        lora, injection, _ = down.split([self.lora_rank, self.hc_count, self.pad_size], dim=-1)
        parts = int8_weights(self.input_mix_weight_up) if xn.dim() == 2 and 0 < xn.shape[0] <= max_rows else None
        if parts is not None and parts[0].shape[0] == lora.shape[1] and parts[0].shape[1] == xn.shape[1]:
            if not seen["fused"]:
                log.warning("arc2_fnx_plugins: HC up + silu + gate mix fused (rows %d, K %d, N %d, G %d, cfg %s)",
                            xn.shape[0], parts[0].shape[0], parts[0].shape[1], parts[2], cfg)
            seen["fused"] += 1
            return upmix(lora, xn, parts[0], parts[1], parts[2], self.hc_count, cfg), injection
        if not seen["stock"] and xn.shape[0] <= max_rows:
            log.warning("arc2_fnx_plugins: HC upmix not applicable here (rows %d): stock path", xn.shape[0])
        seen["stock"] += 1
        gate = self.input_mix_weight_up(hc_mod.hc_silu(lora, self.hc_count))
        return hc_mod.hc_gate_mix(xn, gate, self.hc_count), injection

    def mix(self, hidden_states):
        if not self.use_combine:
            return stock_mix(self, hidden_states)
        xn = hc_mod.grouped_gemma_rmsnorm(hidden_states, self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
        block_input, injection = tail(self, xn)
        return hidden_states, block_input, injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not self.use_combine:
            return stock_combine_and_mix(self, hidden_states, prev_block_output, prev_injection)
        hidden_states, xn = hc_mod.hc_combine_norm(hidden_states, prev_block_output, prev_injection,
                                                   self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count)
        block_input, injection = tail(self, xn)
        return hidden_states, block_input, injection

    stock_mix, stock_combine_and_mix = gr.mix, gr.combine_and_mix
    gr.mix, gr.combine_and_mix = mix, combine_and_mix
    gr._arc2_hc_upmix = True
    log.warning("arc2_fnx_plugins: HC upmix installed (cfg %s, rows <= %d) (pid %d)", cfg, max_rows, os.getpid())
