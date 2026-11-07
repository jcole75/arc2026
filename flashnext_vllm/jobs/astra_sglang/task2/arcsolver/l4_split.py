"""Split-K sparse attention for small Ada decode batches.

The sparse GQA arithmetic follows the pinned QSA Triton kernel. Splitting the
selected-key axis gives small decode batches more independent GPU work. Partial
softmax results are combined in float32, with explicit empty-selection handling.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def partial_attention(Q, K, V, I, P, S, scale: tl.constexpr,
                      q0: tl.constexpr, q1: tl.constexpr, q2: tl.constexpr,
                      k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr,
                      v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr,
                      i0: tl.constexpr, i1: tl.constexpr,
                      H: tl.constexpr, KH: tl.constexpr, D: tl.constexpr,
                      N: tl.constexpr, SPLITS: tl.constexpr,
                      TILE: tl.constexpr, BLOCK_N: tl.constexpr):
    row, kv, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    hs = tl.arange(0, 16)
    ds = tl.arange(0, D)
    ns = tl.arange(0, BLOCK_N)
    group: tl.constexpr = H // KH
    head = kv * group + hs
    q = tl.load(Q + row*q0 + head[:, None]*q1 + ds[None, :]*q2,
                mask=(hs < group)[:, None], other=0)
    q = (q * scale * 1.4426950408).to(q.dtype)
    maximum = tl.full((16,), -float('inf'), tl.float32)
    normalizer = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    for offset in range(split*TILE, (split+1)*TILE, BLOCK_N):
        columns = offset + ns
        slot = tl.load(I + row*i0 + columns*i1, mask=columns < N, other=-1)
        valid = (slot >= 0) & (columns < N)
        keys = tl.load(K + slot[None, :]*k0 + kv*k1 + ds[:, None]*k2,
                       mask=valid[None, :], other=0.0).to(q.dtype)
        values = tl.load(V + slot[:, None]*v0 + kv*v1 + ds[None, :]*v2,
                         mask=valid[:, None], other=0.0).to(q.dtype)
        scores = tl.where(valid[None, :], tl.dot(q, keys), -float('inf'))
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(next_max == -float('inf'), 0, next_max)
        alpha = tl.math.exp2(maximum - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        acc = tl.dot(probabilities.to(values.dtype), values, acc*alpha[:, None])
        normalizer = normalizer*alpha + tl.sum(probabilities, 1)
        maximum = next_max
    base = ((row*H + head)*SPLITS + split)
    tl.store(P + base[:, None]*D + ds[None, :],
             acc/tl.maximum(normalizer, 1e-30)[:, None], mask=(hs < group)[:, None])
    lse = maximum + tl.log2(normalizer)
    tl.store(S + base, lse, mask=hs < group)


@triton.jit
def merge_attention(P, S, O, H: tl.constexpr, D: tl.constexpr,
                    SPLITS: tl.constexpr, BLOCK_S: tl.constexpr):
    rowhead = tl.program_id(0)
    ss = tl.arange(0, BLOCK_S)
    ds = tl.arange(0, D)
    lse = tl.load(S + rowhead*SPLITS + ss, mask=ss < SPLITS, other=-float('inf'))
    maximum = tl.max(lse, 0)
    maximum = tl.where(maximum == -float('inf'), 0, maximum)
    weights = tl.exp2(lse-maximum)
    values = tl.load(P + (rowhead*SPLITS+ss[:, None])*D + ds[None, :],
                     mask=(ss < SPLITS)[:, None], other=0)
    total = tl.sum(weights, 0)
    result = tl.sum(values*weights[:, None], 0)/tl.maximum(total, 1e-30)
    tl.store(O + rowhead*D + ds, result)


def sparse_decode(q, k, v, slots, lengths, scale, splits=None):
    rows, heads, dim = q.shape
    assert heads % k.shape[1] == 0 and heads//k.shape[1] <= 16
    assert slots.shape[0] == rows
    if not rows:return torch.empty_like(q)
    selected = slots.shape[1]
    if splits is None:
        splits = min(32, max(4, 128//max(1, rows*k.shape[1])))
        splits = min(splits, max(1, triton.cdiv(selected, 32)))
    tile = triton.cdiv(selected, splits*32)*32
    partials = torch.empty((rows, heads, splits, dim), device=q.device, dtype=torch.float32)
    stats = torch.empty((rows, heads, splits), device=q.device, dtype=torch.float32)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    partial_attention[(rows, k.shape[1], splits)](
        q, k, v, slots, partials, stats, scale, *q.stride(), *k.stride(), *v.stride(),
        *slots.stride(), heads, k.shape[1], dim, selected, splits, tile, 32,
        num_warps=4, num_stages=2)
    merge_attention[(rows*heads,)](partials, stats, out, heads, dim, splits,
                                 triton.next_power_of_2(splits), num_warps=4)
    return out
