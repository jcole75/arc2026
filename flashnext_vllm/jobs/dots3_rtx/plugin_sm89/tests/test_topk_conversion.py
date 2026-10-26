"""(b) top-k -> page-size-1 block table conversion on a padded NOTE layout."""

from __future__ import annotations

import pytest
import torch

from conftest import DSA
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)

TOPK, BS = DSA["index_topk"], DSA["block_size"]


def _ref_convert(req_id, block_table, topk, block_size, block_stride_rows):
    out = torch.full_like(topk, -1)
    counts = torch.zeros(topk.shape[0], dtype=torch.int32, device=topk.device)
    bt = block_table.long()
    for t in range(topk.shape[0]):
        r = int(req_id[t])
        idx = topk[t].long()
        valid = idx >= 0
        blk = torch.where(valid, idx // block_size, torch.zeros_like(idx))
        inb = blk < bt.shape[1]
        valid &= inb
        phys = bt[r, blk.clamp(max=bt.shape[1] - 1)]
        rows = phys * block_stride_rows + idx % block_size
        sel = rows[valid]
        out[t, : sel.numel()] = sel.int()  # order unspecified; tests compare sets
        counts[t] = sel.numel()
    return out, counts


@pytest.mark.parametrize("block_stride_rows", [BS, 17 * BS])
def test_conversion_sets_and_counts(device, block_stride_rows):
    # 1088-wide bf16 rows; the physical block stride on the GH200 is
    # bytes_per_block / row_bytes = 2,367,488 / 2,176 = 1,088 rows per block
    # (17 SWA pages of 64 rows), i.e. block_stride_rows = 1088 vs block_size 64.
    num_reqs, max_blocks = 5, 40
    block_table = torch.randperm(num_reqs * max_blocks, device=device).reshape(num_reqs, max_blocks).int()
    seq_lens = [10, 2047, 2048, 2049, 2560]
    # tokens: 1 decode token per request + one request with 3 query tokens
    req_id = torch.tensor([0, 1, 2, 3, 4, 4, 4], dtype=torch.int32, device=device)
    topk = torch.full((req_id.numel(), TOPK), -1, dtype=torch.int32, device=device)
    for t in range(req_id.numel()):
        L = seq_lens[int(req_id[t])]
        n = min(L, TOPK)
        topk[t, :n] = torch.randperm(L, device=device)[:n].int()
    # interior -1s (what DCP filtering would leave; must also be handled)
    topk[1, 5] = -1
    topk[1, 700] = -1
    out, counts = triton_convert_req_index_to_global_index(
        req_id, block_table, topk,
        BLOCK_SIZE=BS, BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=TOPK, return_valid_counts=True,
    )
    ref, ref_counts = _ref_convert(req_id, block_table, topk, BS, block_stride_rows)
    assert torch.equal(counts, ref_counts)
    for t in range(req_id.numel()):
        n = int(counts[t])
        assert (out[t, n:] == -1).all(), "valid entries must be compacted to a prefix"
        assert set(out[t, :n].tolist()) == set(ref[t, :n].tolist())
        assert (out[t, :n] >= 0).all()


def test_flat_row_view_matches_padded_cache(device):
    """flat_kv_row_view over a [num_blocks, 64, 1088] cache whose block stride
    is 17 pages (NOTE's packed group) addresses the same bytes as the 3-D view."""
    num_blocks, row = 6, DSA["swa_row"]
    stride_rows = 17 * BS  # 1088 rows between consecutive blocks of this layer
    buf = torch.randn(num_blocks * stride_rows, row, device=device, dtype=torch.bfloat16)
    cache = torch.as_strided(buf, (num_blocks, BS, row), (stride_rows * row, row, 1))
    rows, block_stride_rows = flat_kv_row_view(cache, BS)
    assert block_stride_rows == stride_rows
    for b in (0, 3, num_blocks - 1):
        for tok in (0, 17, 63):
            assert torch.equal(rows[b * block_stride_rows + tok], cache[b, tok])
    # the global row id produced by the converter indexes exactly this view
    bt = torch.tensor([[2, 5, 0]], dtype=torch.int32, device=device)
    req_id = torch.zeros(1, dtype=torch.int32, device=device)
    topk = torch.full((1, TOPK), -1, dtype=torch.int32, device=device)
    topk[0, :3] = torch.tensor([3, 64 + 9, 128 + 63], dtype=torch.int32, device=device)
    out, counts = triton_convert_req_index_to_global_index(
        req_id, bt, topk, BLOCK_SIZE=BS, BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=TOPK, return_valid_counts=True)
    assert int(counts[0]) == 3
    want = {cache[2, 3], cache[5, 9], cache[0, 63]}
    got = [rows[i] for i in out[0, :3].tolist()]
    for g in got:
        assert any(torch.equal(g, w) for w in want)
