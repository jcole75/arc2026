# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM 0.30.0 vllm/models/qwen4_exp/nvidia/ops/qsa.py (split-K sparse paged GQA + merge), Copyright
# contributors to the vLLM project; cache format from vllm/v1/attention/ops/int4_per_token_head.py.
"""Sparse paged GQA for Qwen4Exp QSA over vLLM's `int4_per_token_head` main K/V cache (K4V4).

Cache format (written by vLLM's own reshape_and_cache_int4): per (block, slot, head) the K and V vectors are first
rotated by one randomized Hadamard transform (RHT = H . D, unnormalized), then stored as 128 bytes of nibble pairs
(element 2j in the low nibble, 2j+1 in the high one) plus one float32 scale whose low 4 mantissa bits carry the
zero-point: x' = (nibble - zp) * scale.

Read path here: the caller rotates Q the same way; the kernel dequantizes the even and odd nibble lanes to BF16 and
runs two half-width dots (scores) and two half-width accumulators (values); the softmax scale is divided by
head_size because the rotated dot product is head_size times the plain one; the caller applies the inverse RHT
(/ head_size) and then the output gate. Lossy by design (4-bit K/V); judged by replay drift, not bitwise.
"""
from __future__ import annotations

import os

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa import _select_config
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.int4_per_token_head import _get_rht_signs, single_rht

from .qsa_fp8_kernel import launch_with_stage_fallback
from .qsa_int4_views import int4_cache_views


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_int4_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, ks_ptr, vs_ptr, indices_ptr, block_table_ptr, token_to_req_ptr,
    partial_output_ptr, partial_lse_ptr, output_ptr,
    stride_q_row, stride_q_head,
    stride_k_block, stride_k_token, stride_k_head,
    stride_v_block, stride_v_token, stride_v_head,
    stride_ks_block, stride_ks_token, stride_ks_head,
    stride_vs_block, stride_vs_token, stride_vs_head,
    stride_indices_row, stride_table_req, stride_output_row, stride_output_head,
    num_rows, num_cache_blocks, num_requests,
    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FOLD: tl.constexpr = False,
) -> None:
    HALF: tl.constexpr = HEAD_DIM // 2
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)  # trailing count column

    head_offsets = tl.arange(0, BLOCK_M)
    half_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    q_rows = q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_even = tl.load(q_rows + 2 * half_offsets[None, :], mask=head_mask, other=0.0)
    q_odd = tl.load(q_rows + 2 * half_offsets[None, :] + 1, mask=head_mask, other=0.0)

    # FOLD: scale and zero-point are per token, so they factor out of both products and the tiles only unpack
    # nibbles (exact small integers in BF16):
    #   q . k_t = scale_t * (q . n_t - zp_t * sum(q)),   sum_t p_t v_t = (p * scale) @ n - (p * scale) . zp
    q_sum = tl.sum(q_even.to(tl.float32) + q_odd.to(tl.float32), axis=1)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    # rotated q.k = HEAD_DIM * (q.k), hence the extra 1 / HEAD_DIM
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) / HEAD_DIM * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0) & (logical_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(
            block_table_ptr + safe_request * stride_table_req + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid, other=-1)
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)

        ks_raw = tl.load(ks_ptr + safe_page * stride_ks_block + page_offset * stride_ks_token + kv_head * stride_ks_head,
                         mask=valid, other=0.0)
        vs_raw = tl.load(vs_ptr + safe_page * stride_vs_block + page_offset * stride_vs_token + kv_head * stride_vs_head,
                         mask=valid, other=0.0)
        ks_bits = ks_raw.to(tl.int32, bitcast=True)
        vs_bits = vs_raw.to(tl.int32, bitcast=True)
        k_zp = (ks_bits & 0xF).to(tl.float32)
        v_zp = (vs_bits & 0xF).to(tl.float32)
        k_scale = (ks_bits & -16).to(tl.float32, bitcast=True)
        v_scale = (vs_bits & -16).to(tl.float32, bitcast=True)

        k_packed = tl.load(  # [HALF, BLOCK_N]
            k_cache_ptr + safe_page[None, :] * stride_k_block + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head + half_offsets[:, None],
            mask=valid[None, :], other=0)
        v_packed = tl.load(  # [BLOCK_N, HALF]
            v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head + half_offsets[None, :],
            mask=valid[:, None], other=0)
        if FOLD:
            kn_even = (k_packed & 0xF).to(tl.bfloat16)
            kn_odd = ((k_packed >> 4) & 0xF).to(tl.bfloat16)
            raw = tl.dot(q_even, kn_even) + tl.dot(q_odd, kn_odd)
            scores = (raw - q_sum[:, None] * k_zp[None, :]) * k_scale[None, :]
        else:
            k_even = (((k_packed & 0xF).to(tl.float32) - k_zp[None, :]) * k_scale[None, :]).to(tl.bfloat16)
            k_odd = ((((k_packed >> 4) & 0xF).to(tl.float32) - k_zp[None, :]) * k_scale[None, :]).to(tl.bfloat16)
            scores = tl.dot(q_even, k_even) + tl.dot(q_odd, k_odd)
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        if FOLD:
            p16 = (probabilities * v_scale[None, :]).to(tl.bfloat16)
            zp_term = tl.sum(p16.to(tl.float32) * v_zp[None, :], axis=1)
            vn_even = (v_packed & 0xF).to(tl.bfloat16)
            vn_odd = ((v_packed >> 4) & 0xF).to(tl.bfloat16)
            acc_even = tl.dot(p16, vn_even, acc=acc_even * alpha[:, None]) - zp_term[:, None]
            acc_odd = tl.dot(p16, vn_odd, acc=acc_odd * alpha[:, None]) - zp_term[:, None]
        else:
            v_even = (((v_packed & 0xF).to(tl.float32) - v_zp[:, None]) * v_scale[:, None]).to(tl.bfloat16)
            v_odd = ((((v_packed >> 4) & 0xF).to(tl.float32) - v_zp[:, None]) * v_scale[:, None]).to(tl.bfloat16)
            p16 = probabilities.to(tl.bfloat16)
            acc_even = tl.dot(p16, v_even, acc=acc_even * alpha[:, None])
            acc_odd = tl.dot(p16, v_odd, acc=acc_odd * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    denom = tl.maximum(normalizer[:, None], 1.0e-20)
    out_even = tl.where(has_values[:, None], acc_even / denom, 0.0)
    out_odd = tl.where(has_values[:, None], acc_odd / denom, 0.0)
    if NUM_SPLITS == 1:
        o_rows = output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head
        tl.store(o_rows + 2 * half_offsets[None, :], out_even, mask=head_mask)
        tl.store(o_rows + 2 * half_offsets[None, :] + 1, out_odd, mask=head_mask)
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial_row = (split_id * num_rows + row).to(tl.int64)
        p_rows = partial_output_ptr + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
        tl.store(p_rows + 2 * half_offsets[None, :], out_even, mask=head_mask)
        tl.store(p_rows + 2 * half_offsets[None, :] + 1, out_odd, mask=head_mask)
        tl.store(partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse,
                 mask=head_offsets < GROUP_SIZE)


@triton.jit(do_not_specialize=["num_rows"])
def _merge_splits_kernel(  # vLLM's split merge without the output gate (applied after the inverse RHT)
    partial_output_ptr, partial_lse_ptr, output_ptr, stride_output_row, stride_output_head, num_rows,
    HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head, mask=split_mask,
                  other=-float("inf"))
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    weights = tl.math.exp2(tl.where(split_mask & has_values, lse - lse_max, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial = tl.load(partial_output_ptr + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
                      + dim_offsets[None, :], mask=split_mask[:, None], other=0.0)
    merged = tl.sum(partial * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets, merged)


@triton.jit
def _rht_rows_kernel(
    x_ptr, signs_ptr, h_ptr, gate_ptr, out_ptr, n_rows, stride_x, stride_gate, stride_out,
    HALF: tl.constexpr, BLOCK_M: tl.constexpr, INVERSE: tl.constexpr, GATE: tl.constexpr, SCALE: tl.constexpr,
) -> None:
    """One launch for what single_rht + casts + gate took ~10 torch ops each:
    forward  out = H_D (signs * x)                         (the Q rotation, BF16 out)
    inverse  out = bf16(signs * (H_D x) * SCALE) [* sigmoid(gate)]   (the output un-rotation + gate)
    with H_D = [[H, H], [H, -H]] (Sylvester, H = H_{D/2}), so x @ H_D = [(x0 + x1) @ H | (x0 - x1) @ H] and only
    the D/2 x D/2 block (32 KB at D=256) sits in shared memory. Dots take a hi + lo BF16 split of their fp32
    input, so the transform is exact to ~fp32 rather than rounding the sums to BF16."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < n_rows
    cols = tl.arange(0, HALF)
    x_rows = x_ptr + rows[:, None].to(tl.int64) * stride_x
    x0 = tl.load(x_rows + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(x_rows + HALF + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(signs_ptr + cols).to(tl.float32)
    s1 = tl.load(signs_ptr + HALF + cols).to(tl.float32)
    if not INVERSE:
        x0 = x0 * s0[None, :]
        x1 = x1 * s1[None, :]
    h = tl.load(h_ptr + cols[:, None] * HALF + cols[None, :])
    a = x0 + x1
    b = x0 - x1
    a_hi = a.to(tl.bfloat16)
    b_hi = b.to(tl.bfloat16)
    y0 = tl.dot(a_hi, h) + tl.dot((a - a_hi.to(tl.float32)).to(tl.bfloat16), h)
    y1 = tl.dot(b_hi, h) + tl.dot((b - b_hi.to(tl.float32)).to(tl.bfloat16), h)
    if INVERSE:
        y0 = y0 * (s0[None, :] * SCALE)
        y1 = y1 * (s1[None, :] * SCALE)
    y0 = y0.to(tl.bfloat16)
    y1 = y1.to(tl.bfloat16)
    if GATE:  # the stock path rounds the attention output to BF16 before the gate
        g_rows = gate_ptr + rows[:, None].to(tl.int64) * stride_gate
        g0 = tl.load(g_rows + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        g1 = tl.load(g_rows + HALF + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        y0 = (y0.to(tl.float32) * tl.sigmoid(g0)).to(tl.bfloat16)
        y1 = (y1.to(tl.float32) * tl.sigmoid(g1)).to(tl.bfloat16)
    o_rows = out_ptr + rows[:, None].to(tl.int64) * stride_out
    tl.store(o_rows + cols[None, :], y0, mask=rmask[:, None])
    tl.store(o_rows + HALF + cols[None, :], y1, mask=rmask[:, None])


_HALF_HADAMARD: dict = {}


def _half_hadamard(d: int, device) -> torch.Tensor:
    key = (d, str(device))
    if key not in _HALF_HADAMARD:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < d // 2:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HALF_HADAMARD[key] = h.to(torch.bfloat16).contiguous().to(device)
    return _HALF_HADAMARD[key]


def rht_rows(x2d: torch.Tensor, *, inverse: bool, scale: float = 1.0, gate2d: torch.Tensor | None = None,
             out2d: torch.Tensor | None = None) -> torch.Tensor:
    """Fused single_rht over rows of x2d [n, D] (D power of 2, 32..256), BF16 out (see _rht_rows_kernel)."""
    n, d = x2d.shape
    signs = _get_rht_signs(d, 0, x2d.device)
    if out2d is None:
        out2d = torch.empty((n, d), dtype=torch.bfloat16, device=x2d.device)
    if n:
        _rht_rows_kernel[(triton.cdiv(n, 16),)](
            x2d, signs, _half_hadamard(d, x2d.device), gate2d if gate2d is not None else x2d, out2d, n,
            x2d.stride(0), gate2d.stride(0) if gate2d is not None else 0, out2d.stride(0),
            HALF=d // 2, BLOCK_M=16, INVERSE=inverse, GATE=gate2d is not None, SCALE=scale, num_warps=4, num_stages=1)
    return out2d


FUSED_RHT = os.environ.get("ARC2_FNX_INT4_FUSED_RHT", "1") == "1"
FOLD_DEQUANT = os.environ.get("ARC2_FNX_INT4_FOLD", "1") == "1"


def qsa_sparse_paged_attention_int4(q, kv_cache, logical_indices, block_table, token_to_req, use_prefill_config,
                                    out, *, output_gate, fused: bool | None = None, fold: bool | None = None):
    """QSA over the int4_per_token_head cache. q, out: [rows, heads, hd] BF16; output_gate: [rows, heads * hd].
    fused (default ARC2_FNX_INT4_FUSED_RHT=1): the Q rotation and the output un-rotation + gate run as one Triton
    launch each instead of ~10 torch ops each."""
    rows, nheads, hd = q.shape
    if not rows:
        return out
    fused = FUSED_RHT if fused is None else fused
    fold = FOLD_DEQUANT if fold is None else fold
    key_cache, value_cache, k_scales, v_scales = int4_cache_views(kv_cache, hd)
    if fused:
        q_rot = rht_rows(q.reshape(-1, hd), inverse=False).view(rows, nheads, hd)
    else:
        q_rot = single_rht(q.float()).to(torch.bfloat16).contiguous()
    rot = torch.empty_like(q_rot)
    nkv = key_cache.shape[2]
    group_size = nheads // nkv
    selection_width = logical_indices.shape[1] - 1
    block_n, warps, num_tiles, num_splits = _select_config(rows, nkv, use_prefill_config, selection_width)
    if num_splits == 1:
        partial_output = partial_lse = rot
    else:
        partial_output = torch.empty((num_splits, rows, nheads, hd), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((num_splits, rows, nheads), dtype=torch.float32, device=q.device)
    launch_with_stage_fallback(
        _qsa_sparse_paged_gqa_int4_kernel, (rows, nkv, num_splits),
        ("int4", block_n, warps, num_splits, group_size, hd, fold),
        q_rot, key_cache, value_cache, k_scales, v_scales, logical_indices, block_table, token_to_req,
        partial_output, partial_lse, rot,
        q_rot.stride(0), q_rot.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        v_scales.stride(0), v_scales.stride(1), v_scales.stride(2),
        logical_indices.stride(0), block_table.stride(0), rot.stride(0), rot.stride(1),
        rows, key_cache.shape[0], block_table.shape[0],
        TOPK=selection_width, PAGE_SIZE=key_cache.shape[1], PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size, HEAD_DIM=hd, NUM_QUERY_HEADS=nheads, NUM_SPLITS=num_splits, NUM_TILES=num_tiles,
        BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n, FOLD=fold, num_warps=warps,
    )
    if num_splits > 1:
        _merge_splits_kernel[(rows, nheads)](
            partial_output, partial_lse, rot, rot.stride(0), rot.stride(1), rows,
            HEAD_DIM=hd, NUM_QUERY_HEADS=nheads, NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits), num_warps=2, num_stages=1,
        )
    if fused and out.dtype == torch.bfloat16:
        gate2d = output_gate.reshape(-1, hd)
        if out.is_contiguous():
            rht_rows(rot.view(-1, hd), inverse=True, scale=1.0 / hd, gate2d=gate2d, out2d=out.view(-1, hd))
        else:
            out.copy_(rht_rows(rot.view(-1, hd), inverse=True, scale=1.0 / hd, gate2d=gate2d).view_as(out))
        return out
    attn = (single_rht(rot.float(), inverse=True) / hd).to(torch.bfloat16)  # BF16 rounding as the stock path
    gated = attn.float() * torch.sigmoid(output_gate.view_as(q).float())
    out.copy_(gated.to(out.dtype))
    return out
