"""QSA indexer decode launch retuned for the L4 (ARC2_FNX_QSA_DECODE=<block_n>,<tiles>,<stages>,<warps>).

vLLM 0.30 launches the indexer's decode scorer (_qsa_mqa_paged_uniform_kernel, 12 calls per step) with settings
"tuned on GB300": 64 compressed columns per tile, one tile per program below 16k programs, 2 pipeline stages,
2 warps. FN's decode table is 32 pages x 776 compressed rows, so the grid is 388 programs per request whatever the
context; only visible/64 of them load keys, the rest load their visible count and exit. With 2 x 16 KB of shared
memory per program the L4 holds ~3 per SM, so the idle programs alone take dozens of waves: in lev-f the kernel ran
105 us per call at 17 lanes x 16k tokens against a ~63 us DRAM floor, and its cost grows with context (eval120 runs
~33k tokens per lane on average).

This keeps the kernel and the top-k after it as they are and changes only the launch: tile width, tiles per program
(the grid shrinks by that factor and each program streams its tiles through the pipeline), stages and warps. Each
output column is the same 128-long dot product per head whatever the tiling, so the logits and the selected blocks
are the same bits (qsa_bench.py checks every config against the stock launch). FP8 key caches keep the stock launch.
"""
from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")


def parse(spec: str) -> tuple[int, int, int, int]:
    try:
        block_n, tiles, stages, warps = (int(x) for x in spec.split(","))
    except ValueError as exc:
        raise ValueError(f"ARC2_FNX_QSA_DECODE={spec!r}: expected <block_n>,<tiles>,<stages>,<warps>") from exc
    if block_n not in (16, 32, 64, 128, 256) or tiles < 1 or stages < 1 or warps not in (1, 2, 4, 8):
        raise ValueError(f"ARC2_FNX_QSA_DECODE={spec!r}: out of range")
    return block_n, tiles, stages, warps


def select_paged_decode(cfg, q, k_cache, page_table, visible_blocks, token_topk, compress_ratio, decode_query_len,
                        block_indices) -> None:
    """vLLM's qsa_select_paged_decode with the launch from cfg = (block_n, tiles, stages, warps)."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qi
    from vllm.triton_utils import triton

    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)
    block_n, tiles, stages, warps = cfg
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    grid = (num_requests, triton.cdiv(columns, block_n * tiles))
    qi._qsa_mqa_paged_uniform_kernel[grid](
        q, k_cache, page_table, visible_blocks, logits,
        *q.stride()[:-1], *k_cache.stride()[:2], *page_table.stride()[:-1], *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1], PAGE_TABLE_WIDTH=page_table.shape[1], NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2], DECODE_QUERY_LEN=decode_query_len, BLOCK_N=block_n, TILES_PER_PROG=tiles,
        STAGES=stages, num_warps=warps)
    qi._topk(logits, visible_blocks, token_topk, compress_ratio, block_indices,
             torch.empty((qi._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device))


def install(spec: str) -> None:
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qi

    if getattr(qi, "_arc2_qsa_decode", None):
        return
    cfg = parse(spec)
    stock = qi.qsa_select_paged_decode
    seen = []

    def qsa_select_paged_decode(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio,
                                decode_query_len, block_indices):
        if not seen and not torch.cuda.is_current_stream_capturing():  # the live layout, once (qsa_bench's model)
            seen.append(1)
            log.warning("arc2_fnx_plugins: QSA decode k_cache %s %s stride %s, page_table %s stride %s, q %s (pid %d)",
                        tuple(k_cache.shape), k_cache.dtype, tuple(k_cache.stride()), tuple(page_table.shape),
                        tuple(page_table.stride()), tuple(q.shape), os.getpid())
        if k_cache.dtype != torch.bfloat16:
            return stock(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio, decode_query_len,
                         block_indices)
        return select_paged_decode(cfg, q, k_cache, page_table, visible_blocks, token_topk, compress_ratio,
                                   decode_query_len, block_indices)

    qsa_select_paged_decode.__wrapped__ = stock
    qi.qsa_select_paged_decode = qsa_select_paged_decode  # indexer_qsa imports it per call, so this is what runs
    qi._arc2_qsa_decode = cfg
    log.warning("arc2_fnx_plugins: QSA indexer decode launch block_n=%d tiles=%d stages=%d warps=%d (pid %d)",
                *cfg, os.getpid())
