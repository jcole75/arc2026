"""Triton replacements for DeepGEMM's DSA indexer logits kernels (sm80+).

vLLM 0.30 computes the DeepSeek-V3.2 / dots3 "lightning indexer" scores with
two DeepGEMM kernels that only exist for sm90/sm100/sm120:

* ``fp8_fp4_mqa_logits``        prefill: q [M,H,D] fp8 x gathered K [N,D] fp8
* ``fp8_fp4_paged_mqa_logits``  decode:  q [B,next_n,H,D] fp8 x paged K cache

Both return fp32 logits ``sum_h relu(q_h . k_n) * w[m,h]`` scaled by the
per-token K scale; the top-k kernels then pick ``index_topk`` positions.

The kernels here reproduce DeepGEMM's call signatures (as used by
vllm/model_executor/layers/sparse_attn_indexer.py) with Triton and bf16 tensor
cores.  FP8 e4m3 values convert exactly to bf16, so the only numerical
difference from DeepGEMM is fp32 accumulation order.  Q (tiny) is converted
to bf16 by torch before the launch; K is decoded in-kernel.  Triton's
``float8e4nv`` conversion needs sm89+, so on sm86 (RTX 3090) the K bytes are
decoded by hand with integer ops (``MANUAL_FP8``), which costs extra ALU work
there; the L4 (sm89) takes the native path.

Torch references (copied from vLLM's ROCm path, which took them from the
DeepGEMM test-suite) live next to the kernels for the tests.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# ----------------------------------------------------------------------------
# tunables (env-overridable for the bench)
# ----------------------------------------------------------------------------
PREFILL_BLOCK_M = int(os.environ.get("DOTS3_SM89_IDX_BLOCK_M", "4"))
PREFILL_BLOCK_N = int(os.environ.get("DOTS3_SM89_IDX_BLOCK_N", "128"))
DECODE_PAGES_PER_TILE = int(os.environ.get("DOTS3_SM89_IDX_PAGES", "2"))
DECODE_PROGRAMS_PER_SM = int(os.environ.get("DOTS3_SM89_IDX_PROGS_PER_SM", "4"))
NUM_WARPS = int(os.environ.get("DOTS3_SM89_IDX_WARPS", "4"))
# "auto": native Triton fp8 cast on sm89+, manual bit decode below; "manual"/"native" force.
FP8_DECODE = os.environ.get("DOTS3_SM89_FP8_DECODE", "auto")


def manual_fp8_decode_needed() -> bool:
    if FP8_DECODE == "manual":
        return True
    if FP8_DECODE == "native":
        return False
    cap = current_platform.get_device_capability()
    return cap is None or cap.to_int() < 89


@triton.jit
def _fp8_bytes_to_bf16(x_u8, MANUAL: tl.constexpr):
    if MANUAL:
        # e4m3fn -> bf16 with integer ops.  normal: exponent + 120, mantissa << 4
        # (bias 7 -> 127); subnormal (exp == 0): man * 2^-9 via fp32.
        x = x_u8.to(tl.int32)
        mag = x & 0x7F
        normal = ((mag << 4) + 0x3C00).to(tl.int16).to(tl.bfloat16, bitcast=True)
        sub = (mag.to(tl.float32) * 0.001953125).to(tl.bfloat16)
        val = tl.where(mag < 8, sub, normal)
        return tl.where((x & 0x80) != 0, -val, val)
    else:
        return x_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)


@triton.jit
def _mqa_logits_prefill_kernel(
    q_ptr,  # bf16 [M, H, D]
    k_ptr,  # uint8 [N, D]
    kscale_ptr,  # fp32 [N]
    w_ptr,  # fp32 [M, H]
    ks_ptr,  # int32 [M]
    ke_ptr,  # int32 [M]
    out_ptr,  # fp32 [M, N]
    M,
    N,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_wm,
    stride_om,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MANUAL_FP8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    offs_m = m0 + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    ks_blk = tl.load(ks_ptr + offs_m, mask=m_mask, other=2147483647)
    ke_blk = tl.load(ke_ptr + offs_m, mask=m_mask, other=0)
    lo = tl.min(ks_blk, 0)
    hi = tl.max(ke_blk, 0)
    if (hi <= n0) | (lo >= n0 + BLOCK_N):
        # No row of this program touches this K tile (causal skip).  The
        # consumer (top_k_per_row_prefill) only reads [ks, ke), as DeepGEMM's
        # clean_logits=False contract allows.
        return

    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, H)
    n_mask = offs_n < N
    k_u8 = tl.load(
        k_ptr + offs_n[:, None] * stride_kn + offs_d[None, :],
        mask=n_mask[:, None],
        other=0,
    )
    kt = tl.trans(_fp8_bytes_to_bf16(k_u8, MANUAL_FP8))  # [D, BN]
    kscale = tl.load(kscale_ptr + offs_n, mask=n_mask, other=0.0)

    for i in tl.static_range(BLOCK_M):
        m = m0 + i
        if m < M:
            q = tl.load(
                q_ptr + m * stride_qm + offs_h[:, None] * stride_qh + offs_d[None, :]
            )  # [H, D] bf16
            s = tl.dot(q, kt)  # [H, BN] fp32
            w = tl.load(w_ptr + m * stride_wm + offs_h)
            s = tl.maximum(s, 0.0) * w[:, None]
            row = tl.sum(s, 0) * kscale
            ks_i = tl.load(ks_ptr + m)
            ke_i = tl.load(ke_ptr + m)
            valid = (offs_n >= ks_i) & (offs_n < ke_i)
            row = tl.where(valid, row, float("-inf"))
            tl.store(out_ptr + m * stride_om + offs_n, row, mask=n_mask)


@triton.jit
def _paged_mqa_logits_kernel(
    q_ptr,  # bf16 [B, NEXT_N, H, D]
    kv_ptr,  # uint8 paged cache, token row = D fp8 bytes + 4 scale bytes
    kvs_ptr,  # same memory viewed as fp32
    w_ptr,  # fp32 [B*NEXT_N, H]
    ctx_ptr,  # int32 [B, NEXT_N] effective length per row
    bt_ptr,  # int32 [B, max_blocks]
    out_ptr,  # fp32 [B*NEXT_N, out_cols]
    tiles_per_req,
    total_items,
    out_cols,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_kv_blk,
    stride_kv_tok,
    stride_kvs_blk,
    stride_kvs_tok,
    stride_wm,
    stride_ctx_b,
    stride_bt_b,
    stride_om,
    SCALE_OFF: tl.constexpr,  # fp32 index of the scale inside a token row
    H: tl.constexpr,
    D: tl.constexpr,
    NEXT_N: tl.constexpr,
    NEXT_N_P2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGES: tl.constexpr,
    MANUAL_FP8: tl.constexpr,
):
    BLOCK_N: tl.constexpr = PAGES * BLOCK_SIZE
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, H)
    offs_j = tl.arange(0, NEXT_N_P2)
    for item in range(pid, total_items, nprog):
        b = item // tiles_per_req
        t = item % tiles_per_req
        n0 = t * BLOCK_N
        ctx_rows = tl.load(
            ctx_ptr + b * stride_ctx_b + offs_j, mask=offs_j < NEXT_N, other=0
        )
        ctx_max = tl.max(ctx_rows, 0)
        if n0 < ctx_max:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            in_ctx = offs_n < ctx_max
            page = offs_n // BLOCK_SIZE
            tok = offs_n % BLOCK_SIZE
            blk = tl.load(bt_ptr + b * stride_bt_b + page, mask=in_ctx, other=0).to(
                tl.int64
            )
            k_u8 = tl.load(
                kv_ptr
                + blk[:, None] * stride_kv_blk
                + tok[:, None] * stride_kv_tok
                + offs_d[None, :],
                mask=in_ctx[:, None],
                other=0,
            )
            kscale = tl.load(
                kvs_ptr + blk * stride_kvs_blk + tok * stride_kvs_tok + SCALE_OFF,
                mask=in_ctx,
                other=0.0,
            )
            kt = tl.trans(_fp8_bytes_to_bf16(k_u8, MANUAL_FP8))
            out_mask = offs_n < out_cols
            for j in tl.static_range(NEXT_N):
                q = tl.load(
                    q_ptr
                    + b * stride_qb
                    + j * stride_qn
                    + offs_h[:, None] * stride_qh
                    + offs_d[None, :]
                )  # [H, D] bf16
                s = tl.dot(q, kt)
                w = tl.load(w_ptr + (b * NEXT_N + j) * stride_wm + offs_h)
                s = tl.maximum(s, 0.0) * w[:, None]
                row = tl.sum(s, 0) * kscale
                ctx_j = tl.load(ctx_ptr + b * stride_ctx_b + j)
                row = tl.where(offs_n < ctx_j, row, float("-inf"))
                tl.store(
                    out_ptr + (b * NEXT_N + j) * stride_om + offs_n, row, mask=out_mask
                )


def _as_u8(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.uint8 else x.view(torch.uint8)


def _q_bf16(q: torch.Tensor) -> torch.Tensor:
    if q.dtype == torch.uint8:
        q = q.view(torch.float8_e4m3fn)
    return q.to(torch.bfloat16)


def fp8_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = False,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Drop-in for ``vllm.utils.deep_gemm.fp8_fp4_mqa_logits`` (FP8 Q only).

    q: [M, H, D] float8_e4m3fn (or its uint8 view); kv: (k [N, D] fp8, scale
    [N] or [N, 1] fp32); weights: [M, H] fp32 (per-token Q scale already
    folded in); cu_seqlen_ks/ke: [M] int32 valid K range per query row.
    Returns logits [M, N] fp32 (-inf outside [ks, ke); columns in tiles that
    no row of the program touches are left unwritten, as DeepGEMM does with
    clean_logits=False).
    """
    del clean_logits
    if isinstance(q, tuple):
        q, q_scale = q
        assert q_scale is None, "FP4 Q is not supported by the sm89 indexer"
    k, k_scale = kv
    M, H, D = q.shape
    N = k.shape[0]
    assert k.shape[1] == D
    assert weights.shape == (M, H) and weights.dtype == torch.float32
    assert cu_seqlen_ks.dtype == torch.int32 and cu_seqlen_ke.dtype == torch.int32
    qb = _q_bf16(q)
    k8 = _as_u8(k)
    assert k8.stride(-1) == 1
    k_scale = k_scale.reshape(-1)
    if k_scale.dtype != torch.float32:
        k_scale = k_scale.view(torch.float32).reshape(-1)
    assert k_scale.numel() == N
    out = torch.empty((M, N), dtype=torch.float32, device=q.device)
    if M == 0 or N == 0:
        return out
    bm = block_m or PREFILL_BLOCK_M
    bn = block_n or PREFILL_BLOCK_N
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _mqa_logits_prefill_kernel[grid](
        qb,
        k8,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        M,
        N,
        qb.stride(0),
        qb.stride(1),
        k8.stride(0),
        weights.stride(0),
        out.stride(0),
        H=H,
        D=D,
        BLOCK_M=bm,
        BLOCK_N=bn,
        MANUAL_FP8=manual_fp8_decode_needed(),
        num_warps=num_warps or NUM_WARPS,
    )
    return out


def fp8_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor | None,
    max_model_len: int,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
    *,
    pages_per_tile: int | None = None,
    programs_per_sm: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Drop-in for ``vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits``.

    q: [B, next_n, H, D] fp8; kv_cache: uint8 [num_blocks, block_size, 1, D+4]
    (block stride may be padded, as in NOTE's packed KV layout); weights:
    [B*next_n, H] fp32; context_lens: [B, next_n] int32 (effective length per
    row, as vLLM's indexer builder emits) or [B] int32 for next_n == 1.
    Returns logits [B*next_n, max_model_len] fp32; columns >= the row's
    effective length inside computed tiles are -inf, later columns unwritten.
    """
    del schedule_metadata, clean_logits
    assert indices is None, "varlen/flattened indexer decode is not supported"
    if isinstance(q, tuple):
        q, q_scale = q
        assert q_scale is None, "FP4 Q is not supported by the sm89 indexer"
    B, next_n, H, D = q.shape
    if kv_cache.ndim == 3:
        kv_cache = kv_cache.unsqueeze(-2)
    assert kv_cache.ndim == 4 and kv_cache.dtype == torch.uint8
    num_blocks, block_size, kv_heads, row_bytes = kv_cache.shape
    assert kv_heads == 1 and row_bytes == D + 4, kv_cache.shape
    assert kv_cache.stride(-1) == 1 and kv_cache.stride(1) == row_bytes
    assert kv_cache.stride(0) % 4 == 0, "block stride must be fp32-aligned"
    if context_lens.dim() == 1:
        assert next_n == 1
        context_lens = context_lens.unsqueeze(-1)
    assert context_lens.shape == (B, next_n) and context_lens.dtype == torch.int32
    assert block_tables.dtype == torch.int32 and block_tables.shape[0] >= B
    assert weights.shape == (B * next_n, H) and weights.dtype == torch.float32
    qb = _q_bf16(q)
    # fp32 alias of the same bytes for the per-token scale
    kv_f32 = kv_cache.view(torch.float32)
    out = torch.empty((B * next_n, max_model_len), dtype=torch.float32, device=q.device)
    if B == 0:
        return out
    pages = pages_per_tile or DECODE_PAGES_PER_TILE
    block_n = pages * block_size
    tiles_per_req = triton.cdiv(max_model_len, block_n)
    total_items = B * tiles_per_req
    sms = current_platform.num_compute_units()
    grid = (min(total_items, sms * (programs_per_sm or DECODE_PROGRAMS_PER_SM)),)
    ctx = context_lens if context_lens.stride(-1) == 1 else context_lens.contiguous()
    _paged_mqa_logits_kernel[grid](
        qb,
        kv_cache,
        kv_f32,
        weights,
        ctx,
        block_tables,
        out,
        tiles_per_req,
        total_items,
        max_model_len,
        qb.stride(0),
        qb.stride(1),
        qb.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_f32.stride(0),
        kv_f32.stride(1),
        weights.stride(0),
        ctx.stride(0),
        block_tables.stride(0),
        out.stride(0),
        SCALE_OFF=D // 4,
        H=H,
        D=D,
        NEXT_N=next_n,
        NEXT_N_P2=triton.next_power_of_2(next_n),
        BLOCK_SIZE=block_size,
        PAGES=pages,
        MANUAL_FP8=manual_fp8_decode_needed(),
        num_warps=num_warps or NUM_WARPS,
    )
    return out


# ----------------------------------------------------------------------------
# Torch references (vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:509,717;
# originally DeepGEMM tests/test_attention.py).  Used by the tests only.
# ----------------------------------------------------------------------------
def ref_fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    k_fp8, scale = kv
    seq_len_kv = k_fp8.shape[0]
    k = k_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)
    device = q.device
    mask_lo = (
        torch.arange(0, seq_len_kv, device=device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi
    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf"))


def ref_fp8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """next_n == 1 branch of the vLLM reference, generalised to a 2-D
    ``context_lens`` [B, next_n] holding each row's effective length."""
    fp8_dtype = current_platform.fp8_dtype()
    batch_size, next_n, _, dim = q.size()
    if context_lens.dim() == 1:
        context_lens = context_lens.unsqueeze(-1)
    block_size = kv_cache.shape[1]
    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    for i in range(batch_size):
        seq_len = int(context_lens[i].max().item())
        num_pages = (seq_len + block_size - 1) // block_size
        pages = block_tables[i, :num_pages].long()
        cache = kv_cache[pages]  # [P, bs, 1, dim+4]
        cache = cache.reshape(num_pages * block_size, dim + 4)
        values = cache[:, :dim].contiguous().view(fp8_dtype).to(torch.float32)
        scales = cache[:, dim:].contiguous().view(torch.float32).reshape(-1)
        for j in range(next_n):
            row = i * next_n + j
            q_r = q[i, j].to(torch.float32)  # [H, D]
            score = F.linear(values, q_r)  # [P*bs, H]
            score = F.relu(score) * weights[row][None, :]
            score = score.sum(dim=1) * scales
            L = int(context_lens[i, j].item())
            logits[row, :L] = score[:L]
    return logits
