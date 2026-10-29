"""GDN replay's column-1 buffer out of the paged KV pool (ARC2_FNX_GDN_SPEC_PRIVATE=1, only with ARC2_FNX_GDN_REPLAY=<B>):
6 fewer pool blocks per lane under MTP-1.

How vLLM 0.30 lays out the MTP state columns of a GDN group (mamba_cache_mode "none", no prefix caching):
  spec       MambaBase.get_kv_cache_spec gives every Mamba-type layer num_speculative_blocks = num_speculative_tokens
             (n). MambaSpec.max_memory_usage_bytes = (1 + n) pages and max_num_blocks_per_req = 1 + n, so the worker's
             block table for the group has 1 + n columns and vLLM's capacity report (kv_cache_utils.
             get_max_concurrency_for_kv_cache_config) counts 1 + n pages per lane and group.
  scheduler  MambaManager (none mode) asks for cdiv(num_tokens + n * block_size, block_size) = 1 + n blocks once per
             request (block_size = max_model_len), from the one shared pool. Every group's page has the same size
             (kv_cache_utils packs 6 GDN layers per 1,248-token block, 4.96 MB under MTP), so column 1 costs a full
             page per group although gdn_replay keeps only a 6 KB token buffer per value head in it.
  worker     mamba_get_block_table_tensor returns the block table as it is ("none"); GDNAttentionMetadataBuilder takes
             spec_state_indices = block_table[spec rows, :1 + n] and non_spec_state_indices = block_table[:, 0]. The
             conv state is only ever addressed through column 0 (its window carries the draft rows); columns j > 0 are
             read and written only by the spec-decode SSM kernels (vLLM's Triton / fused CUDA MTP kernels, slot
             num_accepted - 1). Under GDN replay those are off, so gdn_replay's verify and flush kernels are the only
             code that touches column 1. V2 warm-up hands fake pool block ids to every column; CUDA-graph capture and
             dummy runs zero the block tables (slot 0: the kernels return early).
So column 1 can leave the pool without touching any vLLM kernel: the block table keeps both columns, column 1 carries a
private slot id instead of a pool block id, and gdn_replay's two kernels address a compact tensor with it.

Here:
  scheduler  each GDN group's manager allocates one pool block (its num_speculative_blocks set to 0: column 0) and one
             private slot id (1..S-1, S = 1 + lanes, lanes = ARC2_FNX_GDN_SPEC_LANES or max_num_seqs + 2) per
             request. No free slot: the request waits, as with a full pool (a running request never needs a new one).
             A slot block is KVCacheBlock(slot, pool=<the group's SlotPool>), so vLLM's BlockPool.free_blocks routes it
             back to the slot list on every free path, the scheduler's deferred frees (in-flight steps) included.
  report     the GDN MambaSpec counts one page per lane (max_memory_usage_bytes) and still two block-table columns
             (max_num_blocks_per_req), so vLLM's "KV cache size" and "Maximum concurrency" lines show the gain.
  memory     every worker subtracts the private buffers (S x 36 layers x HV x W elements; W = gdn_replay's buffer
             per value head rounded up to 64 elements, 3,200 = 6,400 B at B = 8) from the KV memory it reports, so the
             pool shrinks by exactly what the buffers take (about 39 blocks at S = 35) and nothing is allocated past the
             profiled budget.
  worker     each GDN layer's bind_kv_cache adds a zeroed [S, HV, W] tensor ([1, HV, W] for the throw-away profiling
             KV cache of profile_cudagraph_memory). gdn_replay's replay_verify / replay_flush (module globals its
             closures look up at call time) become launches of copies of its two kernels whose buffer pointer is
                 buf + slot1 * HV * W + head * W     if slot1 < S (a private slot),
                 the stock pool address               otherwise (only V2 warm-up's fake pool ids reach this),
             so warm-up never indexes a private tensor out of range (the trap state_slots fell into, 28-Oct). The
             arithmetic is gdn_replay's line for line (its jit helpers are reused, its kernels' source hash is pinned
             and checked at install): outputs equal replay alone. No zeroing: replay's flush already empties a new
             request's buffer (counter -1) in its prefill step, before its first spec step. A new real request whose
             column-1 id is not a private slot raises (add_requests), so a scheduler / worker S mismatch cannot write
             a pool page.
  check      ARC2_FNX_GDN_SPEC_CHECK=<n>: the first n eager verify / flush calls also run gdn_replay's own kernel on a
             pool-layout copy of the same rows and compare outputs, checkpoints and buffers bitwise ("spec-private
             check" log lines).
Not with: prefix caching, MTP-2+ (one private column), ARC2_FNX_GDN_STATE / ARC2_FNX_GDN_FQ (other state layouts),
ARC2_FNX_ROLL (below). ARC2_FNX_OWNER_CHECK would see private ids alias pool ids.

kv_roll (ARC2_FNX_ROLL) with replay: its _canon_mamba / _snap_states copy SSM column num_accepted - 1 into column 0 /
the stash, i.e. replay's token buffer over the checkpoint (the clobbering found on 28-Oct); with this plugin that column
is a private slot id, so the copy would read an unrelated pool page. For the two to coexist, kv_roll's worker ops should
treat GDN layers under replay as checkpoint + buffer:
  roll      flush_rows(layer, col0, col1, acc, fresh=0) instead of the SSM column copy: the acc-counted entries are
            materialized into column 0 and the counter is set to -1, which the resumed request's first step (stock
            path, accepted count reset to 1 on re-add) brings to 0. The conv-window shift by acc - 1 stays (column 0).
  snapshot  materialize column 0 + buffer into the stash slot without touching the live buffer (a flush variant with a
            separate output slot); an in-place flush would need counter -acc, not -1, because the lane keeps
            spec-decoding with its current accepted count.
  restore   after copying the stash into column 0, empty the buffer: flush_rows(..., fresh=1).
The scheduler side needs nothing: kv_roll keeps a rolled request's blocks (pool and private) and snapshot() already takes
a pool block for GDN stashes (these managers have no arc2_take).
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import os
import weakref

import torch

from vllm.triton_utils import tl, triton

from . import gdn_replay as gr
from .gdn_replay import _load_buffer, _materialize, _normed  # noqa: F401  (jit helpers the kernels below call)

log = logging.getLogger("vllm.arc2_fnx_plugins")

W_ALIGN = 64  # buffer elements per value head rounded up to this (128 B for bf16)
CHECK_ROWS = 8  # ARC2_FNX_GDN_SPEC_CHECK compares the first rows of a call (a small pool-layout copy)
# sha256[:16] of gdn_replay's replay_verify_kernel + replay_flush_kernel sources (from "def", lines rstripped) that the
# copies below follow; install refuses another gdn_replay, so "same outputs as replay alone" cannot drift silently
PINNED = "60e06968e298a635"
_STATE = {"on": False, "B": 0, "lanes": 0, "bind_slots": 0, "check": 0}
_BUFS: dict = {}  # id(layer.kv_cache[1]) -> (weakref to that ssm view, private [S, HV, W] buffer)
_CHECK = {"verify": 0, "flush": 0, "bad": 0, "skipped": 0}
_ORIG: dict = {}
WARMUP_PREFIXES = ("_warmup_", "_v2_mixed_warmup")


# ------------------------------------------------------------------------------------------------------ helpers
def buffer_elems(B: int, K: int, V: int) -> int:
    """gdn_replay's buffer per value head (kbank, u, L, cnt), in state elements."""
    lay = gr.layout(B, K, V)
    return lay["OFF_C"] + 4 * lay["NV"]


def buffer_width(B: int, K: int, V: int) -> int:
    return -(-buffer_elems(B, K, V) // W_ALIGN) * W_ALIGN


def lanes_for(vllm_config) -> int:
    if _STATE["lanes"] > 0:
        return _STATE["lanes"]
    return int(vllm_config.scheduler_config.max_num_seqs) + 2


def num_slots(vllm_config) -> int:
    """Private slots per GDN group (scheduler) and per GDN layer (worker); slot 0 is the null slot."""
    return 1 + lanes_for(vllm_config)


def is_gdn_spec(spec) -> bool:
    spec = getattr(spec, "first_spec", spec)  # UniformTypeKVCacheSpecs (worker config)
    return type(spec).__name__ == "MambaSpec" and str(getattr(spec, "mamba_type", "")).upper().endswith("GDN_ATTN")


def kernel_hash() -> str:
    h = hashlib.sha256()
    for k in (gr.replay_verify_kernel, gr.replay_flush_kernel):
        src = inspect.getsource(getattr(k, "fn", k))
        src = src[src.index("def "):]
        h.update("\n".join(line.rstrip() for line in src.splitlines()).encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------ kernels
# gdn_replay.replay_verify_kernel / replay_flush_kernel, unchanged except where the column-1 buffer lives (p_bf)
@triton.jit
def spec_verify_kernel(A_log, a, b, dt_bias, q, k, v, o, h, buf, cu_seqlens, idx, num_accepted, scale,
                       stride_state, stride_buf, num_priv, stride_idx: tl.constexpr, H: tl.constexpr,
                       HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BVc: tl.constexpr,
                       B: tl.constexpr, BB: tl.constexpr, W: tl.constexpr, OFF_U: tl.constexpr, OFF_L: tl.constexpr,
                       OFF_C: tl.constexpr):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    slot0 = tl.load(idx + i_n * stride_idx).to(tl.int64)
    slot1 = tl.load(idx + i_n * stride_idx + 1).to(tl.int64)
    if (T == 0) | (slot0 <= 0) | (slot1 <= 0):
        return
    o_k = tl.arange(0, BK)
    o_v = i_v * BVc + tl.arange(0, BVc)
    o_b = tl.arange(0, BB)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    p_ck = h + slot0 * stride_state + i_hv * V * K
    if slot1 < num_priv:  # a private slot: the compact buffer
        p_bf = buf + slot1 * stride_buf + i_hv * W
    else:  # a pool block id (V2 warm-up's fake requests): the buffer in that page, as with replay alone
        p_bf = h + slot1 * stride_state + i_hv * V * K
    p_cnt = (p_bf + OFF_C).to(tl.pointer_type(tl.int32)) + i_v * 2
    base = tl.load(p_cnt)
    bank = tl.load(p_cnt + 1) & 1
    acc = tl.load(num_accepted + i_n).to(tl.int32)
    n_eff = tl.minimum(tl.maximum(base + acc, 0), B)

    kb, ub, lb = _load_buffer(p_bf, bank, n_eff, o_b, o_k, o_v, mask_k, mask_v, i_v, B, K, V, OFF_U, OFF_L)
    S = tl.load(p_ck + o_v[:, None] * K + o_k[None, :], mask=mask_h, other=0).to(tl.float32)
    if n_eff + T > B:  # flush the accepted entries into the checkpoint, start the other bank
        S = _materialize(S, kb, ub, lb, n_eff, o_b)
        tl.store(p_ck + o_v[:, None] * K + o_k[None, :], S.to(p_ck.dtype.element_ty), mask=mask_h)
        n_eff = n_eff * 0
        bank = 1 - bank
        kb = kb * 0.0
        ub = ub * 0.0
        lb = lb * 0.0
    l_prev = tl.sum(tl.where(o_b == n_eff - 1, lb, 0.0))
    b_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_dt = tl.load(dt_bias + i_hv).to(tl.float32)
    p_l = (p_bf + OFF_L).to(tl.pointer_type(tl.float32)) + i_v * B

    for i_t in range(0, T):
        tok = bos + i_t
        b_q = tl.load(q + (tok * H + i_h) * K + o_k, mask=mask_k, other=0).to(tl.float32)
        k_raw = tl.load(k + (tok * H + i_h) * K + o_k, mask=mask_k, other=0)
        b_v = tl.load(v + (tok * HV + i_hv) * V + o_v, mask=mask_v, other=0).to(tl.float32)
        x = tl.load(a + tok * HV + i_hv).to(tl.float32) + b_dt
        gate = b_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)
        beta_t = tl.sigmoid(tl.load(b + tok * HV + i_hv).to(tl.float32))
        b_q = _normed(b_q) * scale
        b_k = _normed(k_raw.to(tl.float32))
        n_cur = n_eff + i_t
        mask_cur = o_b < n_cur
        l_t = l_prev + gate
        ck = tl.sum(kb * b_k[None, :], axis=1)
        cq = tl.sum(kb * b_q[None, :], axis=1)
        w = tl.exp(l_prev) * tl.sum(S * b_k[None, :], axis=1) + tl.sum(
            ub * tl.where(mask_cur, tl.exp(l_prev - lb) * ck, 0.0)[:, None], axis=0)
        u_t = beta_t * (b_v - tl.exp(gate) * w)
        b_o = tl.exp(l_t) * tl.sum(S * b_q[None, :], axis=1) + tl.sum(
            ub * tl.where(mask_cur, tl.exp(l_t - lb) * cq, 0.0)[:, None], axis=0) + tl.sum(b_k * b_q) * u_t
        p_o = o + (tok * HV + i_hv) * V + o_v
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        sel = o_b == n_cur
        kb = tl.where(sel[:, None], b_k[None, :], kb)
        ub = tl.where(sel[:, None], u_t[None, :], ub)
        lb = tl.where(sel, l_t, lb)
        tl.store(p_bf + OFF_U + n_cur * V + o_v, u_t.to(p_bf.dtype.element_ty), mask=mask_v)
        tl.store(p_l + n_cur, l_t)
        if i_v == 0:
            tl.store(p_bf + bank * B * K + n_cur * K + o_k, k_raw, mask=mask_k)
        l_prev = l_t
    tl.store(p_cnt, n_eff)
    tl.store(p_cnt + 1, bank)


@triton.jit
def spec_flush_kernel(h, buf, slot0s, slot1s, accs, fresh, stride_state, stride_buf, num_priv, HV: tl.constexpr,
                      K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BVc: tl.constexpr, B: tl.constexpr,
                      BB: tl.constexpr, W: tl.constexpr, OFF_U: tl.constexpr, OFF_L: tl.constexpr,
                      OFF_C: tl.constexpr):
    """Rows leaving for a stock path: buffer -> column-0 state (skipped for rows with no history), then empty."""
    i_v, i_rh = tl.program_id(0), tl.program_id(1)
    i_r, i_hv = i_rh // HV, i_rh % HV
    slot0 = tl.load(slot0s + i_r).to(tl.int64)
    slot1 = tl.load(slot1s + i_r).to(tl.int64)
    if (slot0 <= 0) | (slot1 <= 0):
        return
    p_ck = h + slot0 * stride_state + i_hv * V * K
    if slot1 < num_priv:  # a private slot: the compact buffer
        p_bf = buf + slot1 * stride_buf + i_hv * W
    else:  # a pool block id (V2 warm-up's fake requests): the buffer in that page, as with replay alone
        p_bf = h + slot1 * stride_state + i_hv * V * K
    p_cnt = (p_bf + OFF_C).to(tl.pointer_type(tl.int32)) + i_v * 2
    if tl.load(fresh + i_r) == 0:
        base = tl.load(p_cnt)
        bank = tl.load(p_cnt + 1) & 1
        n_eff = tl.minimum(tl.maximum(base + tl.load(accs + i_r).to(tl.int32), 0), B)
        if n_eff > 0:
            o_k = tl.arange(0, BK)
            o_v = i_v * BVc + tl.arange(0, BVc)
            o_b = tl.arange(0, BB)
            mask_k = o_k < K
            mask_v = o_v < V
            mask_h = mask_v[:, None] & mask_k[None, :]
            kb, ub, lb = _load_buffer(p_bf, bank, n_eff, o_b, o_k, o_v, mask_k, mask_v, i_v, B, K, V, OFF_U, OFF_L)
            S = tl.load(p_ck + o_v[:, None] * K + o_k[None, :], mask=mask_h, other=0).to(tl.float32)
            S = _materialize(S, kb, ub, lb, n_eff, o_b)
            tl.store(p_ck + o_v[:, None] * K + o_k[None, :], S.to(p_ck.dtype.element_ty), mask=mask_h)
    tl.store(p_cnt, -1)  # empty: the next step's accepted count (1 after a stock step) brings it to 0
    tl.store(p_cnt + 1, 0)


def _buf_args(ssm: torch.Tensor, buf: torch.Tensor, B: int) -> tuple[dict, int]:
    c, nv = gr._consts(ssm, B)
    if (buf.dim() != 3 or buf.shape[1] != c["HV"] or buf.stride(2) != 1 or buf.stride(1) != buf.shape[2]
            or buf.shape[2] < buffer_elems(B, c["K"], c["V"]) or buf.dtype != ssm.dtype):
        raise ValueError(f"private GDN buffer {tuple(buf.shape)} {buf.dtype} does not fit state {tuple(ssm.shape)}")
    return dict(c, W=buf.shape[2]), nv


def spec_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, buf, cu_seqlens, idx, num_accepted, B: int):
    """gdn_replay.replay_verify with column 1 in `buf` ([S, HV, W]) for slot ids below S."""
    if idx.ndim != 2 or idx.shape[1] < 2 or idx.stride(-1) != 1:
        raise ValueError(f"GDN replay needs [N, >= 2] state slots, got {tuple(idx.shape)}")
    c, nv = _buf_args(ssm, buf, B)
    N = cu_seqlens.shape[0] - 1
    H = k.shape[2]
    o = q.new_empty(*v.shape)
    spec_verify_kernel[(nv, N * c["HV"])](
        A_log, a.contiguous(), b.contiguous(), dt_bias, q.contiguous(), k.contiguous(), v.contiguous(), o, ssm, buf,
        cu_seqlens, idx, num_accepted, scale, ssm.stride(0), buf.stride(0), buf.shape[0], stride_idx=idx.stride(0),
        H=H, **c, num_warps=4, num_stages=1)
    return o


def spec_flush(ssm, buf, slot0, slot1, acc, fresh, B: int) -> None:
    c, nv = _buf_args(ssm, buf, B)
    spec_flush_kernel[(nv, slot0.shape[0] * c["HV"])](ssm, buf, slot0, slot1, acc, fresh, ssm.stride(0),
                                                      buf.stride(0), buf.shape[0], **c, num_warps=4, num_stages=1)


# ---------------------------------------------------------------------------------- gdn_replay's entry points
def buffer_for(ssm: torch.Tensor) -> torch.Tensor:
    ent = _BUFS.get(id(ssm))
    if ent is None or ent[0]() is not ssm:
        raise RuntimeError("GDN spec-private: no private column-1 buffer bound for this GDN state "
                           "(bind_kv_cache not wrapped, or a plugin rebuilt the layer's kv_cache)")
    return ent[1]


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def replay_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, cu_seqlens, idx, num_accepted, B: int):
    """Drop-in for gdn_replay.replay_verify (same arguments)."""
    buf = buffer_for(ssm)
    ref = _ref_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, buf, cu_seqlens, idx, num_accepted, B) \
        if _STATE["check"] > 0 and not _capturing() else None
    o = spec_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, buf, cu_seqlens, idx, num_accepted, B)
    if ref is not None:
        _compare("verify", ref, ssm, buf, B, o)
    return o


def replay_flush(ssm, slot0, slot1, acc, fresh, B: int) -> None:
    """Drop-in for gdn_replay.replay_flush (same arguments)."""
    buf = buffer_for(ssm)
    ref = _ref_flush(ssm, buf, slot0, slot1, acc, fresh, B) if _STATE["check"] > 0 and not _capturing() else None
    spec_flush(ssm, buf, slot0, slot1, acc, fresh, B)
    if ref is not None:
        _compare("flush", ref, ssm, buf, B)


def flush_rows(layer, slot0, slot1, acc, fresh) -> None:
    """For kv_roll (see the module doc): flush / empty these rows' replay buffers of one GDN layer."""
    replay_flush(layer.kv_cache[1], slot0, slot1, acc, fresh, _STATE["B"])


# ------------------------------------------------------------------------------- ARC2_FNX_GDN_SPEC_CHECK=<n>
def scratch_pool(ssm: torch.Tensor, buf: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
    """A pool-layout copy of rows (s0, s1): slot 1 + i = checkpoint s0[i], slot 1 + N + i = buffer s1[i] in the first
    W elements of each value head's [V, K] region (gdn_replay's layout); slot 0 null."""
    N = s0.numel()
    HV, V, K = ssm.shape[1:]
    hs = ssm.new_zeros((2 * N + 1, HV, V, K))
    hs[1:N + 1] = ssm[s0]
    hs.view(2 * N + 1, HV, V * K)[N + 1:, :, :buf.shape[2]] = buf[s1]
    return hs


def _rows_ok(s0, s1, buf) -> bool:
    ok = bool(((s0 > 0) & (s1 > 0) & (s1 < buf.shape[0])).all()) if s0.numel() else False
    if not ok:
        _CHECK["skipped"] += 1
    return ok


def _ref_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, buf, cu_seqlens, idx, num_accepted, B):
    """gdn_replay's verify on a pool-layout copy of the first CHECK_ROWS rows (tokens [0, cu[n]))."""
    n = min(cu_seqlens.shape[0] - 1, CHECK_ROWS)
    if idx.ndim != 2 or idx.shape[1] < 2 or idx.shape[0] < n:
        return None
    s0, s1 = idx[:n, 0].long(), idx[:n, 1].long()
    if not _rows_ok(s0, s1, buf):
        return None
    hs = scratch_pool(ssm, buf, s0, s1)
    ar = torch.arange(1, n + 1, device=idx.device, dtype=idx.dtype)
    idx2 = torch.stack([ar, ar + n], 1).contiguous()
    o = _ORIG["verify"](A_log, a, b, dt_bias, q, k, v, scale, hs, cu_seqlens[:n + 1], idx2, num_accepted, B)
    return {"hs": hs, "s0": s0, "s1": s1, "o": o, "ntok": int(cu_seqlens[n])}


def _ref_flush(ssm, buf, slot0, slot1, acc, fresh, B):
    n = min(slot0.numel(), CHECK_ROWS)
    s0, s1 = slot0[:n].long(), slot1[:n].long()
    if not _rows_ok(s0, s1, buf):
        return None
    hs = scratch_pool(ssm, buf, s0, s1)
    ar = torch.arange(1, n + 1, device=slot0.device, dtype=slot0.dtype)
    _ORIG["flush"](hs, ar.contiguous(), (ar + n).contiguous(), acc[:n].contiguous(), fresh[:n].contiguous(), B)
    return {"hs": hs, "s0": s0, "s1": s1, "o": None}


def _same(x: torch.Tensor, y: torch.Tensor) -> bool:
    return x.shape == y.shape and bool(torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


def compare_rows(ref: dict, ssm, buf, B: int, o=None) -> dict:
    """Bitwise: outputs, the rows' checkpoints and buffers (gdn_replay's elements) vs the reference on the copy."""
    hs, s0, s1 = ref["hs"], ref["s0"], ref["s1"]
    N = s0.numel()
    HV, V, K = ssm.shape[1:]
    n = buffer_elems(B, K, V)
    res = {"rows": N, "ckpt": _same(ssm[s0], hs[1:N + 1]),
           "buf": _same(buf[s1][:, :, :n], hs.view(2 * N + 1, HV, V * K)[N + 1:, :, :n])}
    if o is not None:
        o, o_ref = o[:, :ref["ntok"]], ref["o"][:, :ref["ntok"]]
        res["o"] = _same(o, o_ref)
        res["max_do"] = float((o.float() - o_ref.float()).abs().max()) if o.numel() else 0.0
    res["ok"] = all(v for key, v in res.items() if key in ("ckpt", "buf", "o"))
    return res


def _compare(kind: str, ref: dict, ssm, buf, B: int, o=None) -> None:
    res = compare_rows(ref, ssm, buf, B, o)
    _CHECK[kind] += 1
    _STATE["check"] -= 1
    if not res["ok"]:
        _CHECK["bad"] += 1
    if not res["ok"] or _CHECK[kind] <= 3 or _STATE["check"] == 0:
        log.warning("arc2_fnx_plugins: GDN spec-private check %s #%d: %s (left %d; totals %s) (pid %d)", kind,
                    _CHECK[kind], res, _STATE["check"], _CHECK, os.getpid())


# ------------------------------------------------------------------------------------------------ spec / report
def install_spec() -> None:
    """GDN MambaSpec: one pool page per lane in vLLM's memory / concurrency math, still two block-table columns."""
    from vllm.v1.kv_cache_interface import MambaSpec

    if getattr(MambaSpec.max_memory_usage_bytes, "_arc2_gdn_spec", False):
        return
    stock_mem, stock_width = MambaSpec.max_memory_usage_bytes, MambaSpec.max_num_blocks_per_req

    def _ours(spec, vllm_config) -> bool:
        return (is_gdn_spec(spec) and spec.num_speculative_blocks == 1
                and vllm_config.cache_config.mamba_cache_mode == "none")

    def max_memory_usage_bytes(self, vllm_config):
        if _ours(self, vllm_config):
            return self.page_size_bytes  # column 0; column 1 lives in the private buffers
        return stock_mem(self, vllm_config)

    def max_num_blocks_per_req(self, vllm_config, max_len):
        if _ours(self, vllm_config):
            return 1 + self.num_speculative_blocks  # the block table keeps both columns
        return stock_width(self, vllm_config, max_len)

    for fn, stock in ((max_memory_usage_bytes, stock_mem), (max_num_blocks_per_req, stock_width)):
        fn._arc2_gdn_spec = True
        fn.__wrapped_original__ = stock
    MambaSpec.max_memory_usage_bytes = max_memory_usage_bytes
    MambaSpec.max_num_blocks_per_req = max_num_blocks_per_req


# ----------------------------------------------------------------------------------------------- scheduler side
class SlotPool:
    """A GDN group's private column-1 slot ids. Its blocks are KVCacheBlock(slot, pool=this): vLLM's
    BlockPool.free_blocks hands a block whose `pool` is another object to that object's free_blocks, so every free
    path (manager.free, the scheduler's deferred frees after an in-flight step) returns slots here, never to the pool.
    (KVCacheBlock is a slots dataclass: no attribute can mark a block, its `pool` field does.)"""

    def __init__(self, slots: int):
        self.slots = slots
        self.free = list(range(slots - 1, 0, -1))  # slot 0: null

    def take(self):
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        if not self.free:
            raise RuntimeError(f"no free GDN column-1 slot ({self.slots - 1} slots)")
        return KVCacheBlock(self.free.pop(), pool=self)

    def free_blocks(self, blocks) -> None:
        for b in blocks:
            self.free.append(b.block_id)


def make_private(mgr, slots: int) -> None:
    """A GDN group's MambaManager: one pool block (column 0) + one private slot id (column 1) per request."""
    if getattr(mgr, "mamba_cache_mode", "none") != "none":
        raise ValueError(f"GDN spec-private: mamba_cache_mode {mgr.mamba_cache_mode!r} (needs none: no prefix caching)")
    if int(mgr.kv_cache_spec.num_speculative_blocks) != 1:
        raise ValueError(f"GDN spec-private: {mgr.kv_cache_spec.num_speculative_blocks} speculative blocks (MTP-1 only)")
    base = type(mgr)

    class GDNSpecPrivate(base):  # noqa: D401 - column 0 from the pool, column 1 a private slot
        _arc2_gdn_spec_mgr = True

        def _arc2_has_slot(self, request_id) -> bool:
            sp_pool = self._arc2_spec_pool
            return any(b.pool is sp_pool for b in self.req_to_blocks.get(request_id) or ())

        def get_num_blocks_to_allocate(self, request_id, num_tokens, *args, **kwargs):
            n = super().get_num_blocks_to_allocate(request_id, num_tokens, *args, **kwargs)
            if not self._arc2_spec_pool.free and not self._arc2_has_slot(request_id):
                return self.block_pool.num_gpu_blocks + 1  # no slot: this request waits, as with a full pool
            return n

        def allocate_new_blocks(self, request_id, num_tokens, *args, **kwargs):
            new = super().allocate_new_blocks(request_id, num_tokens, *args, **kwargs)
            blocks = self.req_to_blocks[request_id]
            if blocks and not self._arc2_has_slot(request_id):
                blk = self._arc2_spec_pool.take()
                blocks.append(blk)  # block table: [column 0 pool block, column 1 slot]
                new = list(new) + [blk]
            return new

        def remove_skipped_blocks(self, *args, **kwargs):
            return None  # none mode never skips (block = max_model_len); never hand a slot to the pool

    GDNSpecPrivate.__name__ = GDNSpecPrivate.__qualname__ = f"GDNSpecPrivate{base.__name__}"
    mgr.__class__ = GDNSpecPrivate
    mgr.num_speculative_blocks = 0  # the stock none-mode path then asks the pool for column 0 only
    mgr._arc2_spec_pool = SlotPool(slots)


def install_scheduler() -> None:
    from vllm.v1.core.sched import scheduler as sched_mod

    cls = sched_mod.Scheduler
    if getattr(cls.__init__, "_arc2_gdn_spec", False):
        return
    stock_init = cls.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        slots = num_slots(self.vllm_config)
        done = []
        for gid, mgr in enumerate(self.kv_cache_manager.coordinator.single_type_managers):
            if is_gdn_spec(mgr.kv_cache_spec):
                make_private(mgr, slots)
                done.append(gid)
        if not done:
            raise RuntimeError("GDN spec-private: no GDN KV cache group in this scheduler")
        log.warning("arc2_fnx_plugins: GDN column 1 in private slots: groups %s, %d slots each (pid %d)", done,
                    slots, os.getpid())

    __init__._arc2_gdn_spec = True
    __init__.__wrapped_original__ = stock_init
    cls.__init__ = __init__


# -------------------------------------------------------------------------------------------------- worker side
def attach(layer) -> torch.Tensor:
    """After the stock bind: the layer's private [S, HV, W] column-1 buffer (S = the bind's slot count)."""
    ssm = layer.kv_cache[1]
    slots = _STATE["bind_slots"]
    if slots <= 0:
        raise RuntimeError("GDN spec-private: GDN layer bound outside GPUModelRunner.initialize_kv_cache")
    HV, V, K = ssm.shape[1:]
    buf = torch.zeros((slots, HV, buffer_width(_STATE["B"], K, V)), dtype=ssm.dtype, device=ssm.device)
    for key in [kk for kk, (ref, _) in _BUFS.items() if ref() is None]:
        del _BUFS[key]
    _BUFS[id(ssm)] = (weakref.ref(ssm), buf)
    layer._arc2_spec_buf = buf
    return buf


def private_bytes(layers, slots: int, B: int) -> int:
    total = 0
    for layer in layers:
        (HV, V, K), dtype = tuple(layer.get_state_shape()[1]), layer.get_state_dtype()[1]
        total += slots * HV * buffer_width(B, K, V) * torch.empty(0, dtype=dtype).element_size()
    return total


def gdn_layers(ctx: dict) -> list:
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g

    return [x for x in ctx.values() if isinstance(x, g.QwenGatedDeltaNetAttention)]


def check_new_requests(runner, reqs) -> None:
    """Real requests' GDN column-1 ids must be private slots (else the kernels would address a pool page)."""
    groups = runner.kv_cache_config.kv_cache_groups
    gids = [i for i, grp in enumerate(groups) if is_gdn_spec(grp.kv_cache_spec)]
    slots = _STATE["bind_slots"]
    for r in reqs:
        if str(r.req_id).startswith(WARMUP_PREFIXES):
            continue
        for gid in gids:
            ids = r.block_ids[gid] if gid < len(r.block_ids) else ()
            if len(ids) >= 2 and not 0 < int(ids[1]) < slots:
                raise RuntimeError(f"GDN spec-private: request {r.req_id} group {gid} column-1 id {ids[1]} is not a "
                                   f"private slot (1..{slots - 1}): scheduler and worker disagree")


def install_worker() -> None:
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g
    from vllm.v1.worker import gpu_worker as gw
    from vllm.v1.worker.gpu import model_runner as mr

    cls = g.QwenGatedDeltaNetAttention
    if getattr(cls.bind_kv_cache, "_arc2_gdn_spec", False):
        return
    stock_bind = cls.bind_kv_cache

    def bind_kv_cache(self, kv_cache):
        stock_bind(self, kv_cache)
        attach(self)

    runner = mr.GPUModelRunner
    stock_init_kv, stock_add = runner.initialize_kv_cache, runner.add_requests

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        profiling = bool(kwargs.get("is_profiling", args[0] if args else False))
        _STATE["bind_slots"] = 1 if profiling else num_slots(self.vllm_config)  # profiling: pool addressing only
        out = stock_init_kv(self, kv_cache_config, *args, **kwargs)
        if not profiling:
            layers = gdn_layers(self.compilation_config.static_forward_context)
            log.warning("arc2_fnx_plugins: GDN column-1 buffers: %d layers x [%d, %s] %s, %.1f MiB (pid %d)",
                        len(layers), _STATE["bind_slots"],
                        tuple(layers[0]._arc2_spec_buf.shape[1:]) if layers else None,
                        layers[0]._arc2_spec_buf.dtype if layers else None,
                        sum(x._arc2_spec_buf.numel() * x._arc2_spec_buf.element_size() for x in layers) / 2**20,
                        os.getpid())
        return out

    def add_requests(self, scheduler_output, *args, **kwargs):
        if scheduler_output.scheduled_new_reqs:
            check_new_requests(self, scheduler_output.scheduled_new_reqs)
        return stock_add(self, scheduler_output, *args, **kwargs)

    worker = gw.Worker
    stock_mem = worker.determine_available_memory

    def determine_available_memory(self):
        avail = stock_mem(self)
        layers = gdn_layers(self.model_runner.compilation_config.static_forward_context)
        slots = num_slots(self.vllm_config)
        nbytes = private_bytes(layers, slots, _STATE["B"])
        log.warning("arc2_fnx_plugins: GDN column-1 buffers take %.1f MiB (%d slots x %d layers): KV memory %.3f -> "
                    "%.3f GiB (pid %d)", nbytes / 2**20, slots, len(layers), avail / 2**30, (avail - nbytes) / 2**30,
                    os.getpid())
        return avail - nbytes

    for fn, stock in ((bind_kv_cache, stock_bind), (initialize_kv_cache, stock_init_kv), (add_requests, stock_add),
                      (determine_available_memory, stock_mem)):
        fn._arc2_gdn_spec = True
        fn.__wrapped_original__ = stock
    cls.bind_kv_cache = bind_kv_cache
    runner.initialize_kv_cache, runner.add_requests = initialize_kv_cache, add_requests
    worker.determine_available_memory = determine_available_memory


# ------------------------------------------------------------------------------------------------------ install
def install() -> None:
    if _STATE["on"]:
        return
    if os.environ.get("ARC2_FNX_GDN_SPEC_PRIVATE") != "1":
        raise ValueError("ARC2_FNX_GDN_SPEC_PRIVATE=1 (with ARC2_FNX_GDN_REPLAY=<B>)")
    B = int(os.environ.get("ARC2_FNX_GDN_REPLAY") or 0)
    if B <= 0:
        raise ValueError("ARC2_FNX_GDN_SPEC_PRIVATE needs ARC2_FNX_GDN_REPLAY=<B>: column 1 is replay's token buffer")
    for key, why in (("ARC2_FNX_ROLL", "kv_roll copies SSM column num_accepted - 1 into column 0 (gdn_spec_private.py "
                                       "doc: flush the replay buffers there first)"),
                     ("ARC2_FNX_GDN_STATE", "int8 GDN states use another layout"),
                     ("ARC2_FNX_GDN_FQ", "the fake-quant probe rounds whole state columns")):
        if os.environ.get(key):
            raise ValueError(f"ARC2_FNX_GDN_SPEC_PRIVATE is not valid with {key}: {why}")
    if os.environ.get("ARC2_FNX_OWNER_CHECK"):
        log.warning("arc2_fnx_plugins: GDN spec-private: OWNER_CHECK will see private slot ids alias pool block ids")
    got = kernel_hash()
    if got != PINNED:
        raise RuntimeError(f"GDN spec-private: gdn_replay's kernels changed (source hash {got}, copies follow "
                           f"{PINNED}); update spec_verify_kernel / spec_flush_kernel and PINNED")
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g

    if not getattr(g.QwenGatedDeltaNetAttention, "_arc2_gdn_replay", False):
        raise RuntimeError("GDN spec-private: install after gdn_replay (ARC2_FNX_GDN_REPLAY)")
    _STATE.update(on=True, B=B, lanes=int(os.environ.get("ARC2_FNX_GDN_SPEC_LANES") or 0),
                  check=int(os.environ.get("ARC2_FNX_GDN_SPEC_CHECK") or 0))
    install_spec()
    if not _ORIG:
        _ORIG.update(verify=gr.replay_verify, flush=gr.replay_flush)
        gr.replay_verify, gr.replay_flush = replay_verify, replay_flush  # replay's closures look these up per call
    install_scheduler()
    install_worker()
    log.warning("arc2_fnx_plugins: GDN replay column 1 out of the KV pool (B=%d, lanes %s, check %d) (pid %d)", B,
                _STATE["lanes"] or "max_num_seqs + 2", _STATE["check"], os.getpid())
