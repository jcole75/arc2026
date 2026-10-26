"""(a) Triton indexer logits vs the DeepGEMM torch references, dots3 shapes."""

from __future__ import annotations

import pytest
import torch

from conftest import DSA, pack_indexer_cache, quant_fp8_rows
from dots3_sm89 import indexer_kernels as ik

H, D, TOPK, BS = DSA["index_n_heads"], DSA["index_head_dim"], DSA["index_topk"], DSA["block_size"]


def _close(got, ref, mask, rtol=2e-2, atol=1e-2):
    g = got[mask].float()
    r = ref[mask].float()
    denom = r.abs().clamp_min(1.0)
    err = ((g - r).abs() / denom).max().item()
    assert torch.isfinite(g).all(), "non-finite logits inside the valid range"
    assert err <= rtol + atol, f"max rel err {err:.4f}"


def _prefill_case(device, req_ctx_lens, req_query_lens):
    """Build the gathered-K layout of vLLM's indexer prefill chunk: K rows of
    all requests concatenated; per query token ks = request start, ke = ks +
    (context position + 1)."""
    N = sum(req_ctx_lens)
    M = sum(req_query_lens)
    k = torch.randn(N, D, device=device) * 0.5
    k_fp8, k_scale = quant_fp8_rows(k)
    q = torch.randn(M, H, D, device=device)
    q_fp8 = q.to(torch.float8_e4m3fn)
    weights = torch.rand(M, H, device=device, dtype=torch.float32) * 0.1
    ks, ke = [], []
    start = 0
    for ctx, ql in zip(req_ctx_lens, req_query_lens):
        assert ql <= ctx
        for i in range(ql):
            ks.append(start)
            ke.append(start + (ctx - ql) + i + 1)
        start += ctx
    ks = torch.tensor(ks, dtype=torch.int32, device=device)
    ke = torch.tensor(ke, dtype=torch.int32, device=device)
    return q_fp8, k_fp8, k_scale, weights, ks, ke, M, N


@pytest.mark.parametrize(
    "req_ctx_lens,req_query_lens",
    [
        ([300, 1000, 517], [300, 128, 517]),  # full prefill + chunked tail
        ([4096], [4096]),  # one long request
        ([64, 3000], [1, 2500]),  # 1-token extend next to a big prefill
    ],
)
def test_prefill_logits_vs_reference(device, req_ctx_lens, req_query_lens):
    q_fp8, k_fp8, k_scale, w, ks, ke, M, N = _prefill_case(device, req_ctx_lens, req_query_lens)
    got = ik.fp8_mqa_logits((q_fp8, None), (k_fp8, k_scale), w, ks, ke, clean_logits=False)
    # reference in row chunks (the [H, M, N] fp32 einsum is 4 GB at 4096^2)
    ref = torch.cat([
        ik.ref_fp8_mqa_logits(q_fp8[s:s + 256], (k_fp8, k_scale), w[s:s + 256], ks[s:s + 256], ke[s:s + 256])
        for s in range(0, M, 256)
    ])
    cols = torch.arange(N, device=device)
    valid = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
    assert got.shape == (M, N)
    _close(got, ref, valid)
    # inside the tiles we wrote, out-of-range columns must be -inf (the
    # top-k kernel bounds by [ks, ke) anyway, but keep the DeepGEMM contract)
    bn = ik.PREFILL_BLOCK_N
    for m in (0, M // 2, M - 1):
        lo = int(ks[m]) // bn * bn
        hi = min(N, (int(ke[m]) + bn - 1) // bn * bn)
        row = got[m, lo:hi]
        rng = valid[m, lo:hi]
        assert torch.isneginf(row[~rng]).all()


def test_prefill_uint8_views_and_scale_shapes(device):
    """vLLM passes k_scale as a [N,1] uint8 buffer cast to fp32; accept both."""
    q_fp8, k_fp8, k_scale, w, ks, ke, M, N = _prefill_case(device, [200], [200])
    a = ik.fp8_mqa_logits((q_fp8, None), (k_fp8, k_scale), w, ks, ke)
    b = ik.fp8_mqa_logits(
        (q_fp8.view(torch.uint8), None),
        (k_fp8.view(torch.uint8), k_scale.view(-1, 1)),
        w,
        ks,
        ke,
    )
    cols = torch.arange(N, device=device)
    valid = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
    assert torch.equal(a[valid], b[valid])


def _decode_case(device, ctx_lens, next_n=1, pad_bytes=0, max_model_len=None):
    B = len(ctx_lens)
    max_blocks = max((c + BS - 1) // BS for c in ctx_lens)
    num_blocks = B * max_blocks + 3
    k = torch.randn(num_blocks * BS, D, device=device) * 0.5
    k_fp8, k_scale = quant_fp8_rows(k)
    kv_cache, keep = pack_indexer_cache(k_fp8, k_scale, num_blocks, BS, pad_bytes)
    perm = torch.randperm(num_blocks, device=device)[: B * max_blocks].reshape(B, max_blocks).int()
    block_tables = perm.contiguous()
    q = torch.randn(B, next_n, H, D, device=device).to(torch.float8_e4m3fn)
    weights = torch.rand(B * next_n, H, device=device, dtype=torch.float32) * 0.1
    ctx = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
    # per-row effective lengths like the indexer builder: L - next_n + j + 1
    ctx2d = (ctx[:, None] - next_n + torch.arange(next_n, device=device, dtype=torch.int32)[None, :] + 1).int()
    mml = max_model_len or (max_blocks * BS + 200)
    return q, kv_cache, keep, weights, ctx2d, block_tables, mml


@pytest.mark.parametrize("pad_bytes", [0, 2 * 64 * 1088 - 64 * 132])  # dense / NOTE-like padded stride
@pytest.mark.parametrize("ctx_lens", [[1], [64, 65, 1, 4096], [3000] * 8, list(range(1, 25)) ])
def test_paged_decode_logits_vs_reference(device, ctx_lens, pad_bytes):
    q, kv, keep, w, ctx, bt, mml = _decode_case(device, ctx_lens, pad_bytes=pad_bytes)
    got = ik.fp8_paged_mqa_logits((q, None), kv, w, ctx, bt, None, mml, clean_logits=False)
    ref = ik.ref_fp8_paged_mqa_logits(q, kv, w, ctx, bt, mml)
    cols = torch.arange(mml, device=device)
    valid = cols[None, :] < ctx.reshape(-1)[:, None]
    assert got.shape == (len(ctx_lens), mml)
    _close(got, ref, valid)
    # -inf tail inside the computed tile(s)
    bn = ik.DECODE_PAGES_PER_TILE * BS
    for i, L in enumerate(ctx_lens):
        hi = min(mml, (L + bn - 1) // bn * bn)
        assert torch.isneginf(got[i, L:hi]).all()


def test_paged_decode_next_n2(device):
    q, kv, keep, w, ctx, bt, mml = _decode_case(device, [500, 77, 2048], next_n=2)
    got = ik.fp8_paged_mqa_logits((q, None), kv, w, ctx, bt, None, mml)
    ref = ik.ref_fp8_paged_mqa_logits(q, kv, w, ctx, bt, mml)
    cols = torch.arange(mml, device=device)
    valid = cols[None, :] < ctx.reshape(-1)[:, None]
    _close(got, ref, valid)


def test_paged_decode_1d_context_lens(device):
    q, kv, keep, w, ctx, bt, mml = _decode_case(device, [10, 700])
    a = ik.fp8_paged_mqa_logits((q, None), kv, w, ctx, bt, None, mml)
    b = ik.fp8_paged_mqa_logits((q, None), kv, w, ctx.reshape(-1).contiguous(), bt, None, mml)
    cols = torch.arange(mml, device=device)
    valid = cols[None, :] < ctx.reshape(-1)[:, None]
    assert torch.equal(a[valid], b[valid])


def test_topk_on_logits_matches_torch(device):
    """The decode logits feed vLLM's own top-k kernel ("auto" -> persistent on
    sm8x).  Check that kernel runs here and selects the same set as torch."""
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.v1.worker import workspace as ws

    if not ws.is_workspace_manager_initialized():
        ws.init_workspace_manager(device)  # the top-k kernels take a radix scratch from it

    ctx_lens = [50, 2048, 2049, 5000, 20000, 1]
    q, kv, keep, w, ctx, bt, mml = _decode_case(device, ctx_lens, max_model_len=24576)
    logits = ik.fp8_paged_mqa_logits((q, None), kv, w, ctx, bt, None, mml)
    topk = SparseIndexerTopk("auto")
    backend = topk.resolve_backend(logits, TOPK, logits.shape[0])
    out = torch.full((len(ctx_lens), TOPK), -1, dtype=torch.int32, device=device)
    topk(logits, ctx, 1, out, TOPK, max(ctx_lens))
    ref_topk = SparseIndexerTopk("torch")
    ref = torch.full_like(out, -1)
    ref_topk(logits, ctx, 1, ref, TOPK, max(ctx_lens))
    for i, L in enumerate(ctx_lens):
        n = min(L, TOPK)
        assert (out[i, n:] == -1).all(), f"row {i}: tail not -1 ({backend})"
        got_set = set(out[i, :n].tolist())
        ref_set = set(ref[i, :n].tolist())
        assert -1 not in got_set and len(got_set) == n, f"row {i}: dup/-1 inside prefix ({backend})"
        # ties at the boundary are allowed to differ; demand >= 99.5% overlap
        overlap = len(got_set & ref_set) / n
        assert overlap >= 0.995, f"row {i}: overlap {overlap:.4f} ({backend})"
    print(f"topk backend on this GPU: {backend}")
