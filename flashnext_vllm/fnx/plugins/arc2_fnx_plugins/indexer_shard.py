"""QSA indexer keys sharded by token across the TP pair (ARC2_FNX_INDEXER_SHARD=1): half the cache, same selection.

FN's QSA indexer is replicated on both GPUs of a TP pair (ReplicatedLinear, one MQA key head): each GPU stores every
compressed key (one bf16 128-dim row per 4 tokens, 64 B/token/layer, ~20% of FN's KV bytes per token) and scores all
of them for every query, a memory-bound read that grows with context (146 us/layer at 16k, 48 lanes). Here GPU r keeps
only the compressed states s with s % 2 == r:
  - spec: the compressed cache's tokens_per_state doubles, so its page and the pool's bytes per block shrink;
  - metadata: the stock builder computes global compressed slots (compress ratio and storage size restored to the
    unsharded values), then each GPU keeps its own states at local slot block * (S/2) + (s % S) // 2 and maps the rest
    to -1, which the fused pre-indexer already skips (S = compressed states per block);
  - selection: each GPU scores its local states with the stock kernel (local visible count (visible - r + 1) // 2),
    takes the stock top-k locally, and the pair exchanges (score, global state) candidates over the TP group. The
    top-k of the union is the global top-k, so the set matches the unsharded selection (up to ties at the cutoff).
The QSA main KV is head-sharded already and is untouched. Block sizes must keep S even (ARC2_FNX_KV_BLOCK 1408: 176
local states per block). The core functions take the exchange as an argument so indexer_shard_check.py can run both
ranks on one GPU against the stock full-cache selection.
"""
from __future__ import annotations

import dataclasses
import logging
import os

import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")
WORLD = 2


def shard_slots(slots: torch.Tensor, rank: int, states_per_block: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Global compressed slots (block * S + s % S) -> this rank's local slots (block * S/2 + (s % S) // 2), else -1."""
    keep = (slots >= 0) & (slots % WORLD == rank)
    local = torch.div(slots, states_per_block, rounding_mode="floor") * (states_per_block // WORLD) \
        + torch.div(slots % states_per_block, WORLD, rounding_mode="floor")
    res = torch.where(keep, local, torch.full_like(slots, -1))
    if out is None:
        return res
    out.copy_(res)
    return out


def local_visible(visible: torch.Tensor, rank: int) -> torch.Tensor:
    """Compressed states s < visible with s % 2 == rank."""
    return torch.div((visible - rank + 1).clamp_min(0), WORLD, rounding_mode="floor").to(visible.dtype)


def local_candidates(logits: torch.Tensor, lvis: torch.Tensor, idx: torch.Tensor, rank: int):
    """Stock top-k output on local states -> (scores, global states) with -inf / -1 past each row's valid count."""
    k = idx.shape[1]
    valid = torch.arange(k, device=idx.device)[None, :] < torch.clamp(lvis, max=k)[:, None]
    safe = torch.where(valid, idx, torch.zeros_like(idx)).long()
    scores = torch.gather(logits, 1, safe)
    scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
    states = torch.where(valid, idx * WORLD + rank, torch.full_like(idx, -1))
    return scores.contiguous(), states.to(torch.int32).contiguous()


def merge(scores: torch.Tensor, states: torch.Tensor, exchange, out: torch.Tensor) -> None:
    """Exchange [rows, k] candidates with the peer and write the top-k states of the union into out."""
    k = scores.shape[1]
    both = exchange(torch.cat((scores.view(torch.int32), states), dim=1))  # [rows, 2 * 2k]: rank 0 then rank 1
    all_scores = torch.cat((both[:, :k], both[:, 2 * k:3 * k]), dim=1).contiguous().view(torch.float32)
    all_states = torch.cat((both[:, k:2 * k], both[:, 3 * k:]), dim=1)
    top = torch.topk(all_scores, k, dim=1)
    out.copy_(torch.gather(all_states, 1, top.indices))


def _ops():
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    return ops


def decode_logits(q, k_cache, page_table, lvis, decode_query_len):
    """The stock decode scorer on the local cache (same launch as qsa_select_paged_decode, without its top-k)."""
    from vllm.triton_utils import triton
    ops = _ops()
    num_requests = q.shape[0] // decode_query_len
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    tiles = ops._decode_tiles_per_program(num_requests, columns)
    grid = (num_requests, triton.cdiv(columns, ops._DECODE_BLOCK_N * tiles))
    ops._qsa_mqa_paged_uniform_kernel[grid](
        q, k_cache, page_table, lvis, logits, *q.stride()[:-1], *k_cache.stride()[:2], *page_table.stride()[:-1],
        *logits.stride()[:-1], PAGE_SIZE=k_cache.shape[1], PAGE_TABLE_WIDTH=page_table.shape[1], NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2], DECODE_QUERY_LEN=decode_query_len, BLOCK_N=ops._DECODE_BLOCK_N, TILES_PER_PROG=tiles,
        STAGES=2, num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2)
    return logits


def select_decode(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio, decode_query_len, block_indices,
                  *, rank, exchange):
    ops = _ops()
    lvis = local_visible(visible_blocks, rank)
    logits = decode_logits(q, k_cache, page_table, lvis, decode_query_len)
    idx = torch.empty_like(block_indices)
    ops._topk(logits, lvis, token_topk, compress_ratio, idx,
              torch.empty((ops._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device))
    merge(*local_candidates(logits, lvis, idx, rank), exchange, block_indices)


def select_prefill(q, k_cache, page_table, query_start_loc, visible_blocks, token_topk, compress_ratio, max_query_len,
                   block_indices, max_seq_len, *, rank, exchange):
    """The stock prefill selection over local states, chunked the same way on both ranks."""
    import vllm.envs as envs
    from vllm.triton_utils import triton
    ops = _ops()
    lvis = local_visible(visible_blocks, rank)
    width = triton.cdiv(triton.cdiv(triton.cdiv(max_seq_len, compress_ratio), WORLD), 64) * 64
    width = min(max(64, width), page_table.shape[1] * k_cache.shape[1])
    per_chunk = max(1, envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // (width * 4))
    workspace = torch.empty((ops._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device)
    for start in range(0, q.shape[0], per_chunk):
        sl = slice(start, min(start + per_chunk, q.shape[0]))
        logits = ops._prefill_logits(q, k_cache, page_table, query_start_loc, lvis, max_query_len, width,
                                     query_offset=start, num_queries=sl.stop - start)
        idx = torch.empty_like(block_indices[sl])
        ops._topk(logits, lvis[sl], token_topk, compress_ratio, idx, workspace)
        merge(*local_candidates(logits, lvis[sl], idx, rank), exchange, block_indices[sl])


def _tp_exchange(t: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import get_tp_group
    return get_tp_group().all_gather(t, dim=-1)


def install() -> None:
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    ops = _ops()
    stock_spec = qc.QSACompressedKeyCache.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        spec = stock_spec(self, vllm_config)
        if get_tensor_model_parallel_world_size() != WORLD:
            return spec
        if spec.num_states % WORLD:
            raise ValueError(f"ARC2_FNX_INDEXER_SHARD: {spec.num_states} compressed states per block is odd; "
                             "pick a block size that is a multiple of 8 tokens per compress group")
        return dataclasses.replace(spec, tokens_per_state=spec.tokens_per_state * WORLD)

    stock_init, stock_build = qc.QSAMetadataBuilder.__init__, qc.QSAMetadataBuilder.build

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        stock_init(self, kv_cache_spec, layer_names, vllm_config, device)
        ratio = int(getattr(vllm_config.model_config.hf_text_config, "indexer_compress_ratio", 0) or 0)
        self._arc2_shard = (isinstance(kv_cache_spec, MLAAttentionSpec) and ratio > 1
                            and get_tensor_model_parallel_world_size() == WORLD
                            and kv_cache_spec.tokens_per_state == ratio * WORLD)
        if not self._arc2_shard:
            return
        # the unsharded geometry for the stock metadata kernel; slots are mapped to this rank after it
        self.compress_ratio, self.storage_block_size = ratio, kv_cache_spec.num_states * WORLD
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self.k_work_metadata_buffer = torch.empty((max_tokens + (ratio - 1) * max_requests) // ratio, 2,
                                                  dtype=torch.int32, device=device)
        self._arc2_slots = torch.empty_like(self.slot_mapping_buffer)
        self._arc2_rank = get_tensor_model_parallel_rank()

    def build(self, *args, **kwargs):
        md = stock_build(self, *args, **kwargs)
        if getattr(self, "_arc2_shard", False):
            n = md.slot_mapping.shape[0]  # a persistent buffer: decode CUDA graphs read it by address
            slots = shard_slots(md.slot_mapping, self._arc2_rank, self.storage_block_size, out=self._arc2_slots[:n])
            md = dataclasses.replace(md, slot_mapping=slots, storage_block_size=self.storage_block_size // WORLD)
        return md

    stock_decode, stock_prefill = ops.qsa_select_paged_decode, ops.qsa_select_paged_prefill

    def qsa_select_paged_decode(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio,
                                decode_query_len, block_indices):
        if get_tensor_model_parallel_world_size() != WORLD:
            return stock_decode(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio,
                                decode_query_len, block_indices)
        select_decode(q, k_cache, page_table, visible_blocks, token_topk, compress_ratio, decode_query_len,
                      block_indices, rank=get_tensor_model_parallel_rank(), exchange=_tp_exchange)

    def qsa_select_paged_prefill(q, k_cache, page_table, query_start_loc, visible_blocks, token_topk, compress_ratio,
                                 max_query_len, block_indices, max_seq_len):
        if get_tensor_model_parallel_world_size() != WORLD:
            return stock_prefill(q, k_cache, page_table, query_start_loc, visible_blocks, token_topk, compress_ratio,
                                 max_query_len, block_indices, max_seq_len)
        select_prefill(q, k_cache, page_table, query_start_loc, visible_blocks, token_topk, compress_ratio,
                       max_query_len, block_indices, max_seq_len, rank=get_tensor_model_parallel_rank(),
                       exchange=_tp_exchange)

    qc.QSACompressedKeyCache.get_kv_cache_spec = get_kv_cache_spec
    qc.QSAMetadataBuilder.__init__ = __init__
    qc.QSAMetadataBuilder.build = build
    ops.qsa_select_paged_decode = qsa_select_paged_decode
    ops.qsa_select_paged_prefill = qsa_select_paged_prefill
    log.warning("arc2_fnx_plugins: QSA indexer keys sharded by token over the TP pair (pid %d)", os.getpid())
