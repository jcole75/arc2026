"""8-bit GDN recurrent state (ARC2_FNX_GDN_STATE=int8row): each state row stored as int8 with its own fp32 scale.

FN's 36 GDN layers keep a [24, 128, 128] recurrent state ([heads, V, K]) per lane per GPU under TP2. In bf16 that is
786,432 B. Every decode step reads and writes all of it (3.8 of 54.7 ms at 56 lanes, 7.3 of 85.6 ms in an MTP-1 verify
step), and with the conv state it takes 817,152 B of the lane's pool per layer. Here each row (head, v) is its K=128
int8 values followed by 4 bytes holding the row's fp32 scale (absmax / 127): [24, 128, 132] int8, 405,504 B (436,224
with the conv state, -47%). Rounding is the same as gdn_fakequant.py's int8row probe, from the fp32 state instead of
the bf16 one the stock kernel stores.

Kernels: vLLM's FLA Triton kernels with the state load and store changed. Load dequantizes, the math stays fp32 as
before, and the store re-quantizes each row (row absmax, round half to even):
  packed non-spec decode          fused_recurrent_gated_delta_rule_packed_decode
  spec (MTP) and split decode     fused_sigmoid_gating_delta_rule_update (per-token states into the spec slots)
Prefill keeps vLLM's chunk kernel: the gathered int8 states are dequantized to fp32 before it. Its final states come
back already quantized, so the caller's ssm_state[idx] = state.to(int8) stores the bytes. vLLM sends MTP to the Triton
path by itself, since the fused CUDA MTP kernel takes only bf16 / fp32 states. The wrappers pass any non-int8 state to
the stock kernels.
"""
from __future__ import annotations

import logging
import os

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice

log = logging.getLogger("vllm.arc2_fnx_plugins")
PAD = 4  # bytes after each row's K int8 values: its fp32 scale
MODES = ("int8row",)
BV_DECODE = int(os.environ.get("ARC2_FNX_GDN_INT8_BV", "32"))
WARPS_DECODE = int(os.environ.get("ARC2_FNX_GDN_INT8_WARPS", "1"))


@triton.jit
def _load_rows(p_row, o_k, mask_v, mask_h, K: tl.constexpr):
    """[BV] int8 row pointers -> the rows' fp32 values [BV, BK]."""
    b_q = tl.load(p_row[:, None] + o_k[None, :], mask=mask_h, other=0).to(tl.float32)
    b_s = tl.load((p_row + K).to(tl.pointer_type(tl.float32)), mask=mask_v, other=0.0)
    return b_q * b_s[:, None]


@triton.jit
def _store_rows(p_row, b_h, o_k, mask_v, mask_h, K: tl.constexpr):
    amax = tl.max(tl.abs(b_h), axis=1)
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    tl.store(p_row[:, None] + o_k[None, :], libdevice.rint(b_h * inv[:, None]).to(tl.int8), mask=mask_h)
    tl.store((p_row + K).to(tl.pointer_type(tl.float32)), amax / 127.0, mask=mask_v)


@triton.jit
def packed_decode_int8_kernel(mixed_qkv, a, b, A_log, dt_bias, o, h, ssm_state_indices, scale,
                              stride_mixed_qkv_tok: tl.constexpr, stride_a_tok: tl.constexpr,
                              stride_b_tok: tl.constexpr, stride_state: tl.constexpr,
                              stride_indices_seq: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                              V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, SOFTPLUS_THRESHOLD: tl.constexpr,
                              USE_QK_L2NORM_IN_KERNEL: tl.constexpr):
    """vLLM's packed decode kernel (one token per sequence, q/k/v packed in mixed_qkv) on int8 rows."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v
    if state_idx <= 0:  # padding / null block
        tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        return
    p_row = h + state_idx * stride_state + (i_hv * V + o_v).to(tl.int64) * (K + 4)
    b_h = _load_rows(p_row, o_k, mask_v, mask_h, K)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    b_q = tl.load(p_mixed + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_mixed + H * K + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_mixed + 2 * H * K + i_hv * V + o_v, mask=mask_v, other=0).to(tl.float32)
    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    x = a_val + tl.load(dt_bias + i_hv).to(tl.float32)
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_val = -tl.exp(tl.load(A_log + i_hv).to(tl.float32)) * softplus_x
    beta_val = tl.sigmoid(b_val)

    b_h *= exp(g_val)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
    _store_rows(p_row, b_h, o_k, mask_v, mask_h, K)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
                    "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None})
@triton.jit(do_not_specialize=["N", "T"])
def sigmoid_gating_int8_kernel(A_log, a, b, dt_bias, beta, threshold, q, k, v, o, h, cu_seqlens, ssm_state_indices,
                               num_accepted_tokens, scale, N: tl.int64, T: tl.int64, B: tl.constexpr,
                               H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                               BK: tl.constexpr, BV: tl.constexpr, stride_state: tl.constexpr,
                               stride_indices_seq: tl.constexpr, USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
                               IS_VARLEN: tl.constexpr, IS_SPEC_DECODING: tl.constexpr):
    """vLLM's fused sigmoid-gating delta-rule update (continuous batching, states in place) on int8 rows. Under spec
    decoding it starts from the slot of the last accepted token and stores the state after each token in its slot."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    if T == 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_a = a + bos * HV + i_hv
    p_b = b + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v
    b_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_dt = tl.load(dt_bias + i_hv).to(tl.float32)

    if IS_SPEC_DECODING:
        i_t0 = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    else:
        i_t0 = 0
    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t0).to(tl.int64)
    if state_idx <= 0:  # padding / null block
        return
    row = (i_hv * V + o_v).to(tl.int64) * (K + 4)
    b_h = _load_rows(h + state_idx * stride_state + row, o_k, mask_v, mask_h, K)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)
        x = tl.load(p_a).to(tl.float32) + b_dt
        softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
        b_g = b_A * softplus_x
        b_beta = tl.sigmoid(b_b)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        final_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
        if final_idx > 0:
            _store_rows(h + final_idx * stride_state + row, b_h, o_k, mask_v, mask_h, K)
        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_b += HV
        p_a += HV


def _check_state(h: torch.Tensor) -> tuple[int, int, int]:
    """The int8 state view [slots, HV, V, K + PAD]: rows contiguous within a slot. -> (HV, V, K)."""
    if h.ndim != 4 or h.stride(-1) != 1 or h.stride(-2) != h.shape[-1] or h.stride(-3) != h.shape[-2] * h.shape[-1]:
        raise ValueError(f"int8 GDN state must be [slots, HV, V, K+{PAD}] with rows contiguous "
                         f"(got {tuple(h.shape)} strides {h.stride()})")
    return h.shape[1], h.shape[2], h.shape[3] - PAD


def packed_decode_int8(mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out, ssm_state_indices,
                       use_qk_l2norm_in_kernel=False):
    HV, V, K = _check_state(initial_state)
    B = mixed_qkv.shape[0]
    H = (mixed_qkv.shape[1] - HV * V) // 2 // K
    if out.shape != (B, 1, HV, V) or not out.is_contiguous() or ssm_state_indices.ndim != 1:
        raise ValueError(f"packed int8 decode: out {tuple(out.shape)}, indices {tuple(ssm_state_indices.shape)}")
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), BV_DECODE)
    packed_decode_int8_kernel[(triton.cdiv(V, BV), B * HV)](
        mixed_qkv, a, b, A_log, dt_bias, out, initial_state, ssm_state_indices, scale,
        stride_mixed_qkv_tok=mixed_qkv.stride(0), stride_a_tok=a.stride(0), stride_b_tok=b.stride(0),
        stride_state=initial_state.stride(0), stride_indices_seq=ssm_state_indices.stride(0), H=H, HV=HV, K=K, V=V,
        BK=BK, BV=BV, SOFTPLUS_THRESHOLD=20.0, USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        num_warps=WARPS_DECODE, num_stages=3)
    return out, initial_state


def sigmoid_gating_int8(A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None, initial_state=None,
                        inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None, num_accepted_tokens=None,
                        use_qk_l2norm_in_kernel=False, is_kda=False):
    if not inplace_final_state or ssm_state_indices is None or is_kda:
        raise ValueError("int8 GDN state: only the in-place, slot-indexed, non-KDA update is supported")
    if ssm_state_indices.stride(-1) != 1:
        raise ValueError("int8 GDN state: state indices must be contiguous per sequence")
    HV, V, K = _check_state(initial_state)
    B, T, H, Kq = k.shape
    if Kq != K or v.shape[2] != HV or v.shape[-1] != V:
        raise ValueError(f"int8 GDN state {tuple(initial_state.shape)} vs k {tuple(k.shape)} v {tuple(v.shape)}")
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError("cu_seqlens needs batch size 1")
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    scale = K ** -0.5 if scale is None else scale
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    o = q.new_empty(*v.shape)
    sigmoid_gating_int8_kernel[(triton.cdiv(V, BV), N * HV)](
        A_log=A_log, a=a.contiguous(), b=b.contiguous(), dt_bias=dt_bias, beta=beta, threshold=threshold,
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), o=o, h=initial_state, cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens, scale=scale, N=N, T=T, B=B,
        H=H, HV=HV, K=K, V=V, BK=BK, BV=BV, stride_state=initial_state.stride(0),
        stride_indices_seq=ssm_state_indices.stride(0), USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel, num_warps=4,
        num_stages=3)
    return o, initial_state


def dequant(s8: torch.Tensor) -> torch.Tensor:
    """[..., K + PAD] int8 rows -> [..., K] fp32."""
    K = s8.shape[-1] - PAD
    return s8[..., :K].float() * s8[..., K:].contiguous().view(torch.float32)


def quant(h: torch.Tensor) -> torch.Tensor:
    """[..., K] float -> [..., K + PAD] int8 rows (the kernels' rounding)."""
    h = h.float()
    amax = h.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    out = torch.empty(*h.shape[:-1], h.shape[-1] + PAD, dtype=torch.int8, device=h.device)
    out[..., :h.shape[-1]] = torch.round(h * inv).to(torch.int8)
    out[..., h.shape[-1]:] = (amax / 127.0).view(torch.int8)
    return out


def install(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"ARC2_FNX_GDN_STATE={mode!r}: expected one of {MODES}")
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g

    cls = g.QwenGatedDeltaNetAttention
    if getattr(cls, "_arc2_gdn_int8", False):
        return
    stock_shape, stock_dtype = cls.get_state_shape, cls.get_state_dtype

    def get_state_shape(self):
        conv, ssm = stock_shape(self)
        return conv, (*ssm[:-1], ssm[-1] + PAD)

    def get_state_dtype(self):
        conv, _ = stock_dtype(self)
        return conv, torch.int8

    cls.get_state_shape, cls.get_state_dtype = get_state_shape, get_state_dtype
    stock_reason = cls._fused_gdn_decode_unsupported_reason

    def _fused_gdn_decode_unsupported_reason(self, vllm_config):
        # Judged on the stock state dtype: the fused-norm packed forward around the core works with any state, and the
        # fused CUDA MTP kernel is gated per call on the state dtype (_can_use_fused_gdn_mtp_decode), so int8 states
        # take the Triton core inside the fused forward instead of vLLM's unfused fallback (separate qkvz split, norm)
        cls.get_state_dtype = stock_dtype
        try:
            return stock_reason(self, vllm_config)
        finally:
            cls.get_state_dtype = get_state_dtype

    cls._fused_gdn_decode_unsupported_reason = _fused_gdn_decode_unsupported_reason

    stock_packed = g.fused_recurrent_gated_delta_rule_packed_decode
    stock_gating = g.fused_sigmoid_gating_delta_rule_update
    seen = set()

    def first(what: str, state: torch.Tensor) -> None:
        if what not in seen:
            seen.add(what)
            log.warning("arc2_fnx_plugins: int8 GDN state: %s on %s (pid %d)", what, tuple(state.shape), os.getpid())

    def packed(*args, **kwargs):
        state = kwargs.get("initial_state", args[6] if len(args) > 6 else None)
        if state is None or state.dtype != torch.int8:
            return stock_packed(*args, **kwargs)
        first("packed decode", state)
        return packed_decode_int8(*args, **kwargs)

    def gating(*args, **kwargs):
        state = kwargs.get("initial_state")
        if state is None or state.dtype != torch.int8:
            return stock_gating(*args, **kwargs)
        first("spec decode" if kwargs.get("num_accepted_tokens") is not None else "decode", state)
        return sigmoid_gating_int8(*args, **kwargs)

    g.fused_recurrent_gated_delta_rule_packed_decode = packed
    g.fused_sigmoid_gating_delta_rule_update = gating

    chunk_cls = g.ChunkGatedDeltaRule
    stock_call = chunk_cls.__call__

    def chunk_call(self, *args, **kwargs):
        state = kwargs.get("initial_state")
        if state is None or state.dtype != torch.int8:
            return stock_call(self, *args, **kwargs)
        K = kwargs["q"].shape[-1]
        if state.shape[-1] == K + PAD:
            first("prefill", state)
            kwargs["initial_state"] = dequant(state)
        else:  # the prefill warmup's zero state, [.., K] in the state dtype
            kwargs["initial_state"] = state.float()
        o, ht = stock_call(self, *args, **kwargs)
        return o, (quant(ht) if ht is not None else None)

    chunk_cls.__call__ = chunk_call
    cls._arc2_gdn_int8 = True
    log.warning("arc2_fnx_plugins: int8 GDN state %s installed (rows: K int8 + %d-byte fp32 scale) (pid %d)", mode,
                PAD, os.getpid())
