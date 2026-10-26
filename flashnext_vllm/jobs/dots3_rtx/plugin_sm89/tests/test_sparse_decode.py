"""(c) page-size-1 Triton sparse decode vs a dense reference over the top-k rows."""

from __future__ import annotations

import pytest
import torch

from conftest import DSA
from dots3_sm89 import sparse_decode as sd

H, L, ROPE, QK, ROW, TOPK = (
    DSA["num_heads"], DSA["kv_lora_rank"], DSA["qk_rope_head_dim"],
    DSA["qk_head_dim"], DSA["swa_row"], DSA["index_topk"],
)
SCALE = QK ** -0.5


def _case(device, valid_counts, num_rows=70_000, row_stride=ROW):
    T = len(valid_counts)
    buf = torch.randn(num_rows, row_stride, device=device, dtype=torch.bfloat16)
    kv_rows = buf  # [R, 1088]; K = [:576], V = [:512]
    q = torch.randn(T, H, QK, device=device, dtype=torch.bfloat16)
    topk = torch.full((T, TOPK), -1, dtype=torch.int32, device=device)
    for t, n in enumerate(valid_counts):
        topk[t, :n] = torch.randperm(num_rows, device=device)[:n].int()
    counts = torch.tensor(valid_counts, dtype=torch.int32, device=device)
    return q, kv_rows, topk, counts


def _run(q, kv_rows, topk, counts, splits, **tune):
    T = q.shape[0]
    o = torch.empty(T, H, L, device=q.device, dtype=q.dtype)
    lse = torch.empty(T, H, device=q.device, dtype=torch.float32)
    logits = torch.empty(T, H, splits, L + 1, device=q.device, dtype=torch.float32)
    sd.sparse_mla_decode(
        q, kv_rows, topk, counts, logits, o, lse, SCALE,
        torch.tensor(1.0, device=q.device), L, num_kv_splits=splits, **tune,
    )
    return o, lse


def _check(o, ref, atol=2e-2):
    err = (o.float() - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert torch.isfinite(o.float()).all()
    assert err <= atol * max(scale, 1.0), f"max abs err {err:.4f} (ref scale {scale:.3f})"


@pytest.mark.parametrize("splits", [1, 4, 8])
@pytest.mark.parametrize("block_h", [16, 32])  # 64 needs 118 KB smem (> 100 KB on sm86/sm89)
def test_sparse_decode_vs_reference(device, splits, block_h):
    counts = [TOPK, 1, 37, 2047, 1000, 513, TOPK, 64]
    q, kv, topk, cnt = _case(device, counts)
    o, _ = _run(q, kv, topk, cnt, splits, block_h=block_h)
    ref = sd.ref_sparse_mla_decode(q, kv, topk, cnt, SCALE, L)
    _check(o, ref)


def test_sparse_decode_padded_row_stride(device):
    """Rows wider than 1088 (any stride) must still address K/V correctly."""
    counts = [TOPK, 300]
    q, kv, topk, cnt = _case(device, counts, num_rows=5000, row_stride=ROW + 64)
    o, _ = _run(q, kv, topk, cnt, 4)
    ref = sd.ref_sparse_mla_decode(q, kv, topk, cnt, SCALE, L)
    _check(o, ref)


def test_sparse_decode_row_slices_and_choose_splits(device):
    """backend.forward_mqa launches on row slices of larger tensors."""
    counts = [TOPK] * 12
    q, kv, topk, cnt = _case(device, counts, num_rows=20_000)
    o_full, _ = _run(q, kv, topk, cnt, 4)
    o = torch.empty_like(o_full)
    lse = torch.empty(len(counts), H, device=device, dtype=torch.float32)
    for s in range(0, 12, 5):
        e = min(s + 5, 12)
        splits = sd.choose_num_splits(e - s)
        logits = torch.empty(e - s, H, splits, L + 1, device=device, dtype=torch.float32)
        sd.sparse_mla_decode(q[s:e], kv, topk[s:e], cnt[s:e], logits, o[s:e], lse[s:e],
                             SCALE, torch.tensor(1.0, device=device), L, num_kv_splits=splits)
    assert torch.equal(o, o_full) or (o.float() - o_full.float()).abs().max() < 1e-2
    assert sd.choose_num_splits(1) == 8 and sd.choose_num_splits(24) == 8
    assert sd.choose_num_splits(64) == 4 and sd.choose_num_splits(256) == 1
    assert sd.choose_num_splits(100) == 2


@pytest.mark.parametrize("T", [1, 8, 24])
def test_sparse_decode_timing_smoke(device, T):
    """Not an assertion on speed; prints per-call time so the bench numbers
    can be eyeballed from the test log (full sweep: bench/bench_kernels.py)."""
    q, kv, topk, cnt = _case(device, [TOPK] * T, num_rows=200_000)
    splits = sd.choose_num_splits(T)
    for _ in range(3):
        _run(q, kv, topk, cnt, splits)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        _run(q, kv, topk, cnt, splits)
    end.record()
    torch.cuda.synchronize()
    print(f"sparse decode T={T}: {start.elapsed_time(end) / 20:.3f} ms/call (splits={splits}, BLOCK_H={sd.BLOCK_H})")
