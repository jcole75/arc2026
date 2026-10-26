"""Exact top-k sparse MLA attention on sm80+ via vLLM's Triton MLA decode kernel.

The trick: run the paged MLA decode kernel (``_fwd_grouped_kernel_stage1`` /
``_fwd_kernel_stage2`` in vllm/v1/attention/ops/triton_decode_attention.py)
with ``PAGE_SIZE = 1`` over a flat ``[rows, head_dim]`` view of the KV cache.
The "block table" is then the indexer's top-k list converted to global cache
row ids (``triton_convert_req_index_to_global_index``), and the per-row
"sequence length" is the number of valid top-k entries (the converter compacts
valid entries to a prefix).  Attention over exactly the selected rows is what
FA3 does on Hopper (``flash_attn_varlen_func(block_table=topk_indices,
seqused_k=valid_counts)``), so this is bit-for-bit the same math up to
accumulation order.

Shapes (dots3 / DeepSeek-V3.2 DSA): q [T, 128, 576] bf16 (absorbed q_nope 512
+ q_rope 64), cache rows [R, 1088] bf16 (NOTE pads the 576-wide DSA row to the
1088-wide SWA row), K = row[:576], V = row[:512], top-k 2048.
"""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import triton
from vllm.v1.attention.ops.triton_decode_attention import (
    _decode_softmax_reducev_fwd,
    _fwd_grouped_kernel_stage1,
)

# BLOCK_H: query heads per program.  vLLM's launcher hard-codes 16; the K tile
# is re-read once per head group, so larger is better for memory traffic as
# long as the tile fits in shared memory (sm86/sm89: 100 KB; BLOCK_H=64 and
# BLOCK_H=32 x BLOCK_N=64 do not).  3090 bench (bench/bench_3090.json): small
# batches prefer 16 heads / 4 warps, 24 rows prefer 32 heads / 8 warps.
BLOCK_H = int(os.environ.get("DOTS3_SM89_BLOCK_H", "32"))
BLOCK_N = int(os.environ.get("DOTS3_SM89_BLOCK_N", "32"))
NUM_STAGES = int(os.environ.get("DOTS3_SM89_NUM_STAGES", "2"))
NUM_WARPS = int(os.environ.get("DOTS3_SM89_NUM_WARPS", "8"))
SMALL_BATCH_ROWS = int(os.environ.get("DOTS3_SM89_SMALL_BATCH_ROWS", "8"))
SMALL_BLOCK_H = 16
SMALL_NUM_WARPS = 4


def tune_for_rows(num_rows: int) -> dict:
    """Launch config for a sparse-decode call over ``num_rows`` query rows."""
    if num_rows <= SMALL_BATCH_ROWS:
        return dict(block_h=SMALL_BLOCK_H, num_warps=SMALL_NUM_WARPS)
    return dict(block_h=BLOCK_H, num_warps=NUM_WARPS)
# rows x splits budget for the split-KV scratch (reserved in the metadata
# builder; see backend.py).  256 rows x 1 split == 32 rows x 8 splits.
ROW_SPLIT_BUDGET = int(os.environ.get("DOTS3_SM89_ROW_SPLIT_BUDGET", "256"))
MAX_SPLITS = 8


def choose_num_splits(num_rows: int, budget: int = ROW_SPLIT_BUDGET) -> int:
    splits = max(1, min(MAX_SPLITS, budget // max(num_rows, 1)))
    return 1 << (splits.bit_length() - 1)  # floor to a power of two


def sparse_mla_decode_stage1(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk_rows: torch.Tensor,
    valid_counts: torch.Tensor,
    attn_logits: torch.Tensor,
    sm_scale: float,
    k_scale: torch.Tensor,
    kv_lora_rank: int,
    *,
    num_kv_splits: int,
    block_h: int = BLOCK_H,
    block_n: int = BLOCK_N,
    num_stages: int = NUM_STAGES,
    num_warps: int = NUM_WARPS,
) -> None:
    T, num_heads, Lk = q.shape
    Lv = kv_lora_rank
    assert Lk == 576 and Lv == 512, "tuned for DeepSeek-V3.2/dots3 DSA dims"
    assert attn_logits.shape == (T, num_heads, num_kv_splits, Lv + 1)
    assert topk_rows.dtype == torch.int32 and topk_rows.shape[0] == T
    assert valid_counts.dtype == torch.int32 and valid_counts.shape == (T,)
    assert kv_rows.ndim == 2 and kv_rows.stride(1) == 1
    row_stride = kv_rows.stride(0)
    BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV = 512, 64, 512
    grid = (T, triton.cdiv(num_heads, block_h), num_kv_splits)
    _fwd_grouped_kernel_stage1[grid](
        q,
        kv_rows,
        kv_rows,
        sm_scale,
        topk_rows,
        valid_counts,
        attn_logits,
        topk_rows.stride(0),
        q.stride(0),
        q.stride(1),
        row_stride,  # page stride (PAGE_SIZE == 1 -> one row per page)
        row_stride,  # token-in-page stride (unused: offs_n % 1 == 0)
        row_stride,  # kv-head stride (single kv head -> index 0)
        row_stride,
        row_stride,
        row_stride,
        attn_logits.stride(0),
        attn_logits.stride(1),
        attn_logits.stride(2),
        k_scale,
        k_scale,
        kv_group_num=num_heads,
        q_head_num=num_heads,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=block_n,
        BLOCK_H=block_h,
        NUM_KV_SPLITS=num_kv_splits,
        PAGE_SIZE=1,
        logit_cap=0.0,
        num_warps=num_warps,
        num_stages=num_stages,
        Lk=Lk,
        Lv=Lv,
        IS_MLA=True,
    )


def sparse_mla_decode(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk_rows: torch.Tensor,
    valid_counts: torch.Tensor,
    attn_logits: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
    k_scale: torch.Tensor,
    kv_lora_rank: int,
    *,
    num_kv_splits: int,
    **tune,
) -> None:
    """o[t] = softmax(q[t] . K[topk_rows[t, :valid_counts[t]]]) V[...]."""
    sparse_mla_decode_stage1(
        q,
        kv_rows,
        topk_rows,
        valid_counts,
        attn_logits,
        sm_scale,
        k_scale,
        kv_lora_rank,
        num_kv_splits=num_kv_splits,
        **tune,
    )
    v_view = kv_rows[:, :kv_lora_rank]
    _decode_softmax_reducev_fwd(
        attn_logits, q, o, lse, v_view, valid_counts, num_kv_splits
    )


def ref_sparse_mla_decode(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk_rows: torch.Tensor,
    valid_counts: torch.Tensor,
    sm_scale: float,
    kv_lora_rank: int,
    qk_dim: int = 576,
) -> torch.Tensor:
    """Dense fp32 reference over the selected rows (tests only)."""
    T, H, _ = q.shape
    out = torch.empty((T, H, kv_lora_rank), dtype=torch.float32, device=q.device)
    for t in range(T):
        n = int(valid_counts[t].item())
        rows = topk_rows[t, :n].long()
        k = kv_rows[rows, :qk_dim].float()  # [n, 576]
        v = kv_rows[rows, :kv_lora_rank].float()
        s = q[t].float() @ k.T * sm_scale  # [H, n]
        p = torch.softmax(s, dim=-1)
        out[t] = p @ v
    return out
