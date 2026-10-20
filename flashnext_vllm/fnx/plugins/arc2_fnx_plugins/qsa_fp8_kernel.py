# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM 0.30.0 vllm/models/qwen4_exp/nvidia/ops/qsa.py (_qsa_sparse_paged_gqa_splitk_kernel,
# qsa_sparse_paged_attention, warmup_qsa_sparse_paged_attention), Copyright contributors to the vLLM project.
"""Sparse paged GQA for Qwen4Exp QSA over an FP8 (e4m3) main K/V cache.

The only change from vLLM's BF16 kernel is the K/V load: e4m3 bytes are widened to FP32, multiplied by the layer's
per-tensor scale and rounded to BF16, then fed to the same dots. e4m3 values are exact in BF16, so with scale 1.0
(and for any scale, against a BF16 cache filled with the same dequantized values) the output is bit-identical to
the stock kernel's. The merge kernel and the config table are vLLM's own.
"""
from __future__ import annotations

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa import _qsa_merge_splitk_kernel, _select_config
from vllm.triton_utils import tl, triton

FP8 = torch.float8_e4m3fn


_STAGES: dict = {}


def _max_shared_bytes(device) -> int:
    try:
        return int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin)
    except Exception:  # noqa: BLE001 - older torch: never force the fallback from warmup
        return 1 << 30


def launch_with_stage_fallback(kernel, grid, key, *args, **kwargs):
    """Launch with num_stages=2; if the tile needs more than L4's 99 KiB of shared memory, retry (and remember) 1."""
    try:
        from triton.runtime.errors import OutOfResources
    except ImportError:  # pragma: no cover
        OutOfResources = RuntimeError
    stages = _STAGES.get(key, 2)
    try:
        kernel[grid](*args, num_stages=stages, **kwargs)
    except OutOfResources:
        if stages == 1:
            raise
        _STAGES[key] = 1
        kernel[grid](*args, num_stages=1, **kwargs)


@triton.jit(do_not_specialize=["num_rows", "num_requests", "k_scale", "v_scale"])
def _qsa_sparse_paged_gqa_fp8_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    k_scale,
    v_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # trailing count column of the packed selection buffer (never a token index)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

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
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # e4m3 -> fp32 is exact; one rounding to bf16 after the scale (none at all when the scale is 1.0)
        keys = (keys.to(tl.float32) * k_scale).to(tl.bfloat16)
        values = (values.to(tl.float32) * v_scale).to(tl.bfloat16)
        scores = tl.dot(query, keys)
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1.0e-20), 0.0)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse,
                 mask=head_offsets < GROUP_SIZE)


def qsa_sparse_paged_attention_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: float,
    v_scale: float,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """vLLM's qsa_sparse_paged_attention with e4m3 K/V caches (views of the uint8 cache) and per-tensor scales."""
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0] or logical_indices.shape[1] < 2:
        raise ValueError("QSA indices must have one packed row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16 and k_cache.dtype == v_cache.dtype == FP8
    assert logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1 and token_to_req.stride(0) == 1
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    selection_width = logical_indices.shape[1] - 1
    block_n, warps, num_tiles, num_splits = _select_config(q.shape[0], k_cache.shape[2], use_prefill_config,
                                                           selection_width)
    if num_splits == 1:
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty((num_splits, *q.shape), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((num_splits, q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
    launch_with_stage_fallback(
        _qsa_sparse_paged_gqa_fp8_kernel, (q.shape[0], k_cache.shape[2], num_splits),
        ("fp8", block_n, warps, num_splits, group_size, head_dim),
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, partial_output, partial_lse, out,
        output_gate_view,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), logical_indices.stride(0), block_table.stride(0),
        out.stride(0), out.stride(1), output_gate_view.stride(0), output_gate_view.stride(1),
        q.shape[0], k_cache.shape[0], block_table.shape[0], float(k_scale), float(v_scale),
        TOPK=selection_width, PAGE_SIZE=k_cache.shape[1], PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1], NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles, BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n,
        num_warps=warps,
    )
    if num_splits == 1:
        return out
    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output, partial_lse, out, output_gate_view, out.stride(0), out.stride(1),
        output_gate_view.stride(0), output_gate_view.stride(1), q.shape[0],
        HEAD_DIM=head_dim, NUM_QUERY_HEADS=q.shape[1], NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits), num_warps=2, num_stages=1,
    )
    return out


def warmup_qsa_sparse_paged_attention_fp8(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
) -> tuple[tuple[int, int, int], ...]:
    """Compile every production-reachable FP8 split-K/merge specialization (mirrors vLLM's BF16 warmup)."""
    head_dim = kv_cache.shape[-1] // 2
    key_cache, value_cache = kv_cache.view(FP8).transpose(1, 2).split(head_dim, dim=-1)
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    profiles = {_select_config(rows, num_kv_heads, pf, selection_width) for rows in range(1, 8193) for pf in (False, True)}
    num_rows, num_requests = 16, 16
    q_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    k_ptr = TritonWarmupTensor(FP8, shape=tuple(key_cache.shape), strides=tuple(key_cache.stride()))
    v_ptr = TritonWarmupTensor(FP8, shape=tuple(value_cache.shape), strides=tuple(value_cache.stride()))
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, selection_width + 1))
    table_ptr = TritonWarmupTensor(block_table.dtype, shape=tuple(block_table.shape), strides=tuple(block_table.stride()))
    token_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    gate_ptr = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    head_stride, row_stride = head_dim, num_query_heads * head_dim
    num_cache_blocks = triton_scalar_specialization_rep(kv_cache.shape[0])
    warmed = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            part_out = part_lse = output_ptr
        else:
            part_out = TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads, head_dim))
            part_lse = TritonWarmupTensor(torch.float32, shape=(num_splits, num_rows, num_query_heads))
        def compile_main(stages):
            return _qsa_sparse_paged_gqa_fp8_kernel.warmup(
                q_ptr, k_ptr, v_ptr, indices_ptr, table_ptr, token_ptr, part_out, part_lse, output_ptr, gate_ptr,
                row_stride, head_stride, key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), selection_width + 1,
                block_table.stride(0), row_stride, head_stride, row_stride, head_stride,
                num_rows, num_cache_blocks, num_requests, 1.0, 1.0,
                TOPK=selection_width, PAGE_SIZE=key_cache.shape[1], PAGE_TABLE_WIDTH=block_table.shape[1],
                GROUP_SIZE=group_size, HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_query_heads, NUM_SPLITS=num_splits,
                NUM_TILES=num_tiles, BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n,
                num_warps=warps, num_stages=stages, grid=(num_rows, num_kv_heads, num_splits),
            )

        compiled = compile_main(2)
        if getattr(getattr(compiled, "metadata", None), "shared", 0) > _max_shared_bytes(kv_cache.device):
            _STAGES[("fp8", block_n, warps, num_splits, group_size, head_dim)] = 1  # FP8 tiles at 2 stages overflow L4
            compile_main(1)
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                part_out, part_lse, output_ptr, gate_ptr, row_stride, head_stride, row_stride, head_stride, num_rows,
                HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_query_heads, NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits), num_warps=2, num_stages=1,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)
