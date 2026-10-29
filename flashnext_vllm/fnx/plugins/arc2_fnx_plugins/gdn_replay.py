"""GDN state replay for MTP decoding (ARC2_FNX_GDN_REPLAY=<B>, e.g. 8): per-token inputs buffered, the recurrent state
written once per flush instead of after every token.

vLLM's MTP verify step writes a GDN state per verified token (slot of column 0 after token 0, column 1 after the
draft) and reads the slot of the last accepted one: one [24, 128, 128] bf16 state read and two writes per request,
head and layer (the fused CUDA kernel: 7.3 of 85.6 ms at 56 lanes). The delta rule unrolls to
    S_t = g_t S_{t-1} + u_t k_t^T,   u_t = beta_t (v_t - g_t S_{t-1} k_t)
so from a checkpoint S_c and buffered (k_j, u_j, log-gate prefix L_j), j = 1..n:
    S_t x = exp(L_t) S_c x + sum_j exp(L_t - L_j) u_j (k_j . x)
Each token then needs S_c k_t and S_c q_t (one read of the checkpoint) plus n short vectors; the state is rebuilt and
written only when the buffer is full. A rejected draft is dropped by not counting its entry: the next step counts
base + num_accepted_tokens entries, as vLLM picks slot num_accepted - 1.

Storage (no KV-layout change): a request's column-0 state slot holds the checkpoint; its column-1 slot (MTP's
per-draft state, unused here) holds the buffer, per value head within that head's [V, K] region (bf16 elements):
    kbank [2][B][K]   raw keys as given (bf16), two banks: a flush moves the writer to the other bank, so the
                      head's other programs still read the old entries in the same launch
    u     [B][V]      update vectors (bf16); each program owns its BV rows
    L     [NV][B]     fp32 log-gate prefixes, one copy per program
    cnt   [NV][2]     int32 (base count, bank) per program
All NV programs of a head compute the same counts and flush together; each writes only what it owns (bank keys: the
i_v == 0 program). States are rounded to bf16 once per flush instead of once per token.

Every non-spec path (prefill, the 1-token decodes vLLM reclassifies as prefills in spec batches, plain decode)
runs stock on column 0, after a flush kernel has materialized those rows' buffers into column 0. The metadata builder
passes the rows, their slots and accepted counts. The fused CUDA MTP kernel is switched off (it reads per-draft slots).
MTP only (needs the column-1 slot); not with prefix caching ("align" moves states between slots).
"""
from __future__ import annotations

import logging
import os

import torch

from vllm.triton_utils import tl, triton

log = logging.getLogger("vllm.arc2_fnx_plugins")
BV = 32


def layout(B: int, K: int, V: int) -> dict:
    nv = triton.cdiv(V, BV)
    off_u = 2 * B * K
    off_l = off_u + B * V
    off_c = off_l + 2 * nv * B
    total = off_c + 4 * nv
    if total > V * K:
        raise ValueError(f"ARC2_FNX_GDN_REPLAY={B}: buffer needs {total} elements per head, slot has {V * K}")
    return {"OFF_U": off_u, "OFF_L": off_l, "OFF_C": off_c, "NV": nv}


@triton.jit
def _normed(x):
    return x * tl.rsqrt(tl.sum(x * x) + 1e-6)


@triton.jit
def _load_buffer(p_bf, bank, n_eff, o_b, o_k, o_v, mask_k, mask_v, i_v, B: tl.constexpr, K: tl.constexpr,
                 V: tl.constexpr, OFF_U: tl.constexpr, OFF_L: tl.constexpr):
    """-> normalized keys [BB, BK], u rows [BB, BV], L [BB] (entries >= n_eff zero)."""
    mask_b = o_b < n_eff
    kb = tl.load(p_bf + bank * B * K + o_b[:, None] * K + o_k[None, :], mask=mask_b[:, None] & mask_k[None, :],
                 other=0).to(tl.float32)
    kb = kb * tl.rsqrt(tl.sum(kb * kb, axis=1) + 1e-6)[:, None]
    ub = tl.load(p_bf + OFF_U + o_b[:, None] * V + o_v[None, :], mask=mask_b[:, None] & mask_v[None, :],
                 other=0).to(tl.float32)
    p_l = (p_bf + OFF_L).to(tl.pointer_type(tl.float32)) + i_v * B
    lb = tl.load(p_l + o_b, mask=mask_b, other=0.0)
    return kb, ub, lb


@triton.jit
def _materialize(S, kb, ub, lb, n_eff, o_b):
    """S_n = exp(L_n) S_c + sum_{j<n} exp(L_n - L_j) u_j k_j^T for this program's rows."""
    mask_b = o_b < n_eff
    l_n = tl.sum(tl.where(o_b == n_eff - 1, lb, 0.0))
    coef = tl.where(mask_b, tl.exp(l_n - lb), 0.0)
    upd = tl.dot(tl.trans(ub * coef[:, None]), kb, input_precision="ieee")  # [BV, BK]
    return S * tl.exp(l_n) + upd


@triton.jit
def replay_verify_kernel(A_log, a, b, dt_bias, q, k, v, o, h, cu_seqlens, idx, num_accepted, scale,
                         stride_state, stride_idx: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
                         K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BVc: tl.constexpr, B: tl.constexpr,
                         BB: tl.constexpr, OFF_U: tl.constexpr, OFF_L: tl.constexpr, OFF_C: tl.constexpr):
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
def replay_flush_kernel(h, slot0s, slot1s, accs, fresh, stride_state, HV: tl.constexpr, K: tl.constexpr,
                        V: tl.constexpr, BK: tl.constexpr, BVc: tl.constexpr, B: tl.constexpr, BB: tl.constexpr,
                        OFF_U: tl.constexpr, OFF_L: tl.constexpr, OFF_C: tl.constexpr):
    """Rows leaving for a stock path: buffer -> column-0 state (skipped for rows with no history), then empty."""
    i_v, i_rh = tl.program_id(0), tl.program_id(1)
    i_r, i_hv = i_rh // HV, i_rh % HV
    slot0 = tl.load(slot0s + i_r).to(tl.int64)
    slot1 = tl.load(slot1s + i_r).to(tl.int64)
    if (slot0 <= 0) | (slot1 <= 0):
        return
    p_ck = h + slot0 * stride_state + i_hv * V * K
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


def _consts(h: torch.Tensor, B: int) -> dict:
    HV, V, K = h.shape[-3:]
    lay = layout(B, K, V)
    return dict(HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BVc=BV, B=B, BB=max(16, triton.next_power_of_2(B)),
                OFF_U=lay["OFF_U"], OFF_L=lay["OFF_L"], OFF_C=lay["OFF_C"]), lay["NV"]


def replay_verify(A_log, a, b, dt_bias, q, k, v, scale, ssm, cu_seqlens, idx, num_accepted, B: int):
    """The spec-decode update: q/k [1, T, H, K], v [1, T, HV, V], idx [N, >= 2] state slots -> o [1, T, HV, V]."""
    if idx.ndim != 2 or idx.shape[1] < 2 or idx.stride(-1) != 1:
        raise ValueError(f"GDN replay needs [N, >= 2] state slots, got {tuple(idx.shape)}")
    c, nv = _consts(ssm, B)
    N = cu_seqlens.shape[0] - 1
    H = k.shape[2]
    o = q.new_empty(*v.shape)
    replay_verify_kernel[(nv, N * c["HV"])](
        A_log, a.contiguous(), b.contiguous(), dt_bias, q.contiguous(), k.contiguous(), v.contiguous(), o, ssm,
        cu_seqlens, idx, num_accepted, scale, ssm.stride(0), stride_idx=idx.stride(0), H=H, **c,
        num_warps=4, num_stages=1)
    return o


def replay_flush(ssm, slot0, slot1, acc, fresh, B: int) -> None:
    c, nv = _consts(ssm, B)
    replay_flush_kernel[(nv, slot0.shape[0] * c["HV"])](ssm, slot0, slot1, acc, fresh, ssm.stride(0), **c,
                                                         num_warps=4, num_stages=1)


def install(B: int) -> None:
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g
    from vllm.v1.attention.backends import gdn_attn

    cls = g.QwenGatedDeltaNetAttention
    if getattr(cls, "_arc2_gdn_replay", False):
        return
    layout(B, 128, 128)
    seen = set()

    def first(what: str, n: int) -> None:
        if what not in seen:
            seen.add(what)
            log.warning("arc2_fnx_plugins: GDN replay (B=%d): %s (%d rows) (pid %d)", B, what, n, os.getpid())

    # the fused CUDA MTP kernel reads and writes per-draft slots
    cls._can_use_fused_gdn_mtp_decode = lambda self, attn_metadata: False

    builder = gdn_attn.GDNAttentionMetadataBuilder
    stock_build = builder.build

    def build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens=None,
              num_decode_draft_tokens_cpu=None, fast_build=False):
        md = stock_build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens,
                         num_decode_draft_tokens_cpu, fast_build)
        md.arc2_replay = None
        if not self.num_spec or torch.cuda.is_current_stream_capturing():
            return md
        m = common_attn_metadata
        n = m.num_reqs
        if md.spec_sequence_masks is None or num_decode_draft_tokens_cpu is None:
            rows = torch.arange(n)
        else:
            rows = torch.nonzero(num_decode_draft_tokens_cpu[:n] < 0).flatten()
        if rows.numel() == 0:
            return md
        bt = gdn_attn.mamba_get_block_table_tensor(m.block_table_tensor, m.seq_lens, self.kv_cache_spec,
                                                   self.vllm_config.cache_config.mamba_cache_mode)
        if bt.shape[1] < 2:
            return md
        rows_d = rows.to(bt.device, non_blocking=True)
        acc = (num_accepted_tokens[:n][rows_d] if num_accepted_tokens is not None
               else torch.ones(rows.numel(), dtype=torch.int32, device=bt.device))
        fresh = (m.compute_num_computed_tokens()[:n][rows_d] == 0).to(torch.int32)
        md.arc2_replay = (bt[rows_d, 0].contiguous(), bt[rows_d, 1].contiguous(), acc.to(torch.int32).contiguous(),
                          fresh.contiguous())
        return md

    builder.build = build

    depth = {"n": 0}

    def flush_rows(self) -> None:
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        rows = getattr(md, "arc2_replay", None)
        if rows is None:
            return
        first("flush before stock path", rows[0].numel())
        replay_flush(self.kv_cache[1], *rows, B)

    for name in ("_forward_core", "_forward_core_fused_norm", "_forward_core_fused_norm_packed"):
        stock = getattr(cls, name, None)
        if stock is None:
            continue

        def wrapped(self, *args, _stock=stock, **kwargs):
            if depth["n"] == 0:
                flush_rows(self)
            depth["n"] += 1
            try:
                return _stock(self, *args, **kwargs)
            finally:
                depth["n"] -= 1

        setattr(cls, name, wrapped)

    stock_gating = g.fused_sigmoid_gating_delta_rule_update

    def gating(*args, **kwargs):
        idx = kwargs.get("ssm_state_indices")
        acc = kwargs.get("num_accepted_tokens")
        state = kwargs.get("initial_state")
        if (args or acc is None or idx is None or idx.ndim != 2 or idx.shape[1] < 2 or state is None
                or not kwargs.get("inplace_final_state", True) or kwargs.get("is_kda", False)
                or not kwargs.get("use_qk_l2norm_in_kernel", False)):
            return stock_gating(*args, **kwargs)
        k = kwargs["k"]
        scale = kwargs.get("scale") or k.shape[-1] ** -0.5
        first("spec verify", idx.shape[0])
        o = replay_verify(kwargs["A_log"], kwargs["a"], kwargs["b"], kwargs["dt_bias"], kwargs["q"], k, kwargs["v"],
                          scale, state, kwargs["cu_seqlens"], idx, acc, B)
        return o, state

    g.fused_sigmoid_gating_delta_rule_update = gating
    cls._arc2_gdn_replay = True
    log.warning("arc2_fnx_plugins: GDN replay installed (buffer %d tokens, MTP only) (pid %d)", B, os.getpid())
