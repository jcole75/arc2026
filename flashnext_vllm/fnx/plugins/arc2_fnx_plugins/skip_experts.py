"""Batch-aware expert refill ("skip experts", ARC2_FNX_SKIP_EXPERTS=<keep>): fewer distinct experts per step.

Decode is memory-bound, and the MoE cost of a step is the weight bytes of every distinct expert the batch touches.
After the stock routing (softmax, top-k, renormalize), each token keeps its own top-<keep> experts. Its other
k-<keep> slots are refilled with its highest-scoring experts among those the batch already loads (the union of
every token's top-<keep>). Weights are then renormalized over the final picks. At 32 lanes on keep-256 that is
~101 distinct experts per layer instead of ~184 (uniform routing). Lossy, but the same rule cost no score on ARC-3.

Applies only to batches of ARC2_FNX_SKIP_MIN_ROWS..ARC2_FNX_SKIP_MAX_ROWS tokens (default 24..1024): a small batch
loads too few experts to refill from, and a big prefill chunk touches every expert anyway. Static shapes, so it
captures in CUDA graphs (padded graph rows also add their picks to the loaded set). A slot with no loaded
candidate left keeps its original expert.

ARC2_FNX_SKIP_FUSED=1: the same rule in two Triton kernels (refill_fused) instead of ~20 small torch ops per MoE
layer; the skip4 profile spent ~2.4 ms of a 53 ms decode step in those ops (elementwise_copy 1.0 -> 3.4 ms).
ARC2_FNX_SKIP_FUSED_CHECK=N also runs the torch rule on the first N eager calls and logs any difference.
ARC2_FNX_SKIP_TOPK=<t> (Son, 22-Oct: skip-4 capped at 8): the refill stops at t slots of k; the k - t lowest-ranked
refill slots are dropped and the weights renormalized over the t kept. The routing tensors keep their k columns (the
MoE kernels and the EP all-gather are sized for k): a dropped slot repeats the row's own top-1 expert at weight 0,
which loads no expert and adds nothing to the output. Refilled rows only, as the rest of the rule; prefill chunks
above ARC2_FNX_SKIP_MAX_ROWS keep the stock top-k.
"""
from __future__ import annotations

import logging
import os

import torch

# a child of vLLM's logger: its handler reaches the server log from every worker (a bare "arc2_fnx_plugins"
# logger had none there, so lev-f's live checks printed nothing)
log = logging.getLogger("vllm.arc2_fnx_plugins")


def capped(k: int, keep: int, topk: int | None) -> int:
    """Slots the refill fills: k, or the ARC2_FNX_SKIP_TOPK cap (never below keep)."""
    return k if not topk or topk >= k else max(topk, keep)


def refill(router_logits: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, keep: int,
           scoring: str = "softmax", renormalize: bool = True, topk: int | None = None
           ) -> tuple[torch.Tensor, torch.Tensor]:
    k = topk_ids.shape[-1]
    t = capped(k, keep, topk)
    n_exp = router_logits.shape[-1]
    scores = router_logits.float().softmax(-1) if scoring == "softmax" else router_logits.float().sigmoid()
    raw = topk_ids.long()
    # padded CUDA-graph rows can carry sentinel ids (-1 or n_exp): such rows pass through unchanged and add
    # nothing to the loaded set
    row_ok = ((raw >= 0) & (raw < n_exp)).all(-1, keepdim=True)
    order = topk_weights.argsort(dim=-1, descending=True)
    ids = raw.clamp(0, n_exp - 1).gather(-1, order)
    own, tail = ids[:, :keep], ids[:, keep:]
    counts = torch.zeros(n_exp, dtype=torch.int32, device=scores.device)
    counts.index_add_(0, own.reshape(-1), row_ok.expand_as(own).reshape(-1).to(torch.int32))
    loaded = counts > 0
    cand = scores.masked_fill(~loaded, -1.0).scatter(-1, own, -1.0)
    r_w, r_ids = cand.topk(t - keep, dim=-1)
    fallback = r_w < 0  # fewer loaded candidates than open slots: keep the original pick
    tail = torch.where(fallback, tail[:, :t - keep], r_ids)
    new_ids = torch.cat([own, tail], dim=-1)
    new_w = scores.gather(-1, new_ids)
    if renormalize:
        new_w = new_w / new_w.sum(-1, keepdim=True)
    if t < k:  # dropped slots: the row's own top-1 expert at weight 0 (no expert loaded, nothing added)
        new_ids = torch.cat([new_ids, own[:, :1].expand(-1, k - t)], dim=-1)
        new_w = torch.cat([new_w, new_w.new_zeros(new_w.shape[0], k - t)], dim=-1)
    new_w = torch.where(row_ok, new_w.to(topk_weights.dtype), topk_weights)
    new_ids = torch.where(row_ok, new_ids.to(topk_ids.dtype), topk_ids)
    return new_w, new_ids


try:  # the box has Triton with torch; without it only the torch rule is available
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _rank(w, offs, m):
        # each slot's place in descending weight order (ties: the lower slot first), as torch's argsort up to ties
        before = (w[None, :] > w[:, None]) | ((w[None, :] == w[:, None]) & (offs[None, :] < offs[:, None]))
        return tl.sum((before & m[None, :]).to(tl.int32), axis=1)

    @triton.jit
    def _own_kernel(w_ptr, ids_ptr, loaded_ptr, n_exp, K: tl.constexpr, KEEP: tl.constexpr, BK: tl.constexpr):
        """One program per row: mark the row's own top-KEEP experts in the loaded set (a row with a sentinel id
        adds nothing)."""
        r = tl.program_id(0)
        offs = tl.arange(0, BK)
        m = offs < K
        w = tl.load(w_ptr + r * K + offs, mask=m, other=float("-inf")).to(tl.float32)
        ids = tl.load(ids_ptr + r * K + offs, mask=m, other=0).to(tl.int32)
        bad = tl.sum((((ids < 0) | (ids >= n_exp)) & m).to(tl.int32), axis=0)
        own = m & (_rank(w, offs, m) < KEEP) & (bad == 0)
        tl.store(loaded_ptr + ids, tl.full([BK], 1, tl.int32), mask=own)

    @triton.jit
    def _refill_kernel(logits_ptr, w_ptr, ids_ptr, loaded_ptr, out_w_ptr, out_ids_ptr, n_exp, stride_l,
                       K: tl.constexpr, KEEP: tl.constexpr, T: tl.constexpr, BK: tl.constexpr, BE: tl.constexpr,
                       SIGMOID: tl.constexpr, RENORM: tl.constexpr):
        """One program per row, once _own_kernel has filled the loaded set: refill() for that row (T slots filled,
        the rest the own top-1 expert at weight 0)."""
        r = tl.program_id(0)
        offs = tl.arange(0, BK)
        m = offs < K
        w = tl.load(w_ptr + r * K + offs, mask=m, other=float("-inf")).to(tl.float32)
        ids = tl.load(ids_ptr + r * K + offs, mask=m, other=0).to(tl.int32)
        bad = tl.sum((((ids < 0) | (ids >= n_exp)) & m).to(tl.int32), axis=0)
        rank = tl.where(m, _rank(w, offs, m), BK)
        e = tl.arange(0, BE)
        em = e < n_exp
        x = tl.load(logits_ptr + r * stride_l + e, mask=em, other=float("-inf")).to(tl.float32)
        if SIGMOID:
            s = tl.where(em, tl.sigmoid(x), 0.0)
        else:
            p = tl.where(em, tl.exp(x - tl.max(x, axis=0)), 0.0)
            s = p / tl.sum(p, axis=0)
        loaded = tl.load(loaded_ptr + e, mask=em, other=0)
        own_slot = (m & (rank < KEEP)).to(tl.int32)
        own_hits = tl.sum(tl.where(ids[:, None] == e[None, :], own_slot[:, None], 0), axis=0)
        cand = tl.where((loaded > 0) & (own_hits == 0) & em, s, -1.0)
        out = tl.zeros([BK], dtype=tl.int32)
        for p in tl.static_range(KEEP):  # own picks in weight order
            out = tl.where(offs == p, tl.sum(tl.where(rank == p, ids, 0), axis=0), out)
        for j in tl.static_range(T - KEEP):  # the best loaded candidate, else the original pick in that place
            best = tl.max(cand, axis=0)
            pick = tl.min(tl.where(cand == best, e, BE), axis=0)
            tail = tl.sum(tl.where(rank == KEEP + j, ids, 0), axis=0)
            out = tl.where(offs == KEEP + j, tl.where(best >= 0.0, pick, tail), out)
            cand = tl.where(e == pick, -3.0, cand)
        out = tl.where(offs >= T, tl.sum(tl.where(rank == 0, ids, 0), axis=0), out)  # dropped slots: own top-1
        nw = tl.where(m & (offs < T), tl.sum(tl.where(out[:, None] == e[None, :], s[None, :], 0.0), axis=1), 0.0)
        if RENORM:
            nw = nw / tl.sum(nw, axis=0)
        ok = bad == 0
        tl.store(out_ids_ptr + r * K + offs, tl.where(ok, out, ids).to(out_ids_ptr.dtype.element_ty), mask=m)
        tl.store(out_w_ptr + r * K + offs, tl.where(ok, nw, w).to(out_w_ptr.dtype.element_ty), mask=m)


def refill_fused(router_logits: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, keep: int,
                 scoring: str = "softmax", renormalize: bool = True, topk: int | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """refill() as one memset and two kernel launches (equal up to ties between equal scores)."""
    rows, k = topk_ids.shape
    n_exp = router_logits.shape[-1]
    logits = router_logits if router_logits.stride(-1) == 1 else router_logits.contiguous()
    w, ids = topk_weights.contiguous(), topk_ids.contiguous()
    loaded = torch.zeros(n_exp, dtype=torch.int32, device=ids.device)
    out_w, out_ids = torch.empty_like(w), torch.empty_like(ids)
    bk, be = triton.next_power_of_2(k), triton.next_power_of_2(n_exp)
    _own_kernel[(rows,)](w, ids, loaded, n_exp, K=k, KEEP=keep, BK=bk, num_warps=1)
    _refill_kernel[(rows,)](logits, w, ids, loaded, out_w, out_ids, n_exp, logits.stride(0), K=k, KEEP=keep,
                            T=capped(k, keep, topk), BK=bk, BE=be, SIGMOID=scoring != "softmax",
                            RENORM=renormalize, num_warps=4)
    return out_w, out_ids


def dense(weights: torch.Tensor, ids: torch.Tensor, n_exp: int) -> torch.Tensor:
    """Each row's expert -> summed weight (a capped row's repeated own expert at weight 0 adds nothing)."""
    return torch.zeros(ids.shape[0], n_exp, device=ids.device).scatter_add_(
        1, ids.long().clamp(0, n_exp - 1), weights.float())


def compare(router_logits, topk_weights, topk_ids, keep, scoring="softmax", renormalize=True, topk=None) -> dict:
    """refill vs refill_fused on one input, as expert -> weight maps: rows whose expert sets differ, the largest
    weight gap on the others, and the most experts any refilled row uses (<= the cap)."""
    n_exp = router_logits.shape[-1]
    rd = dense(*refill(router_logits, topk_weights, topk_ids, keep, scoring, renormalize, topk), n_exp)
    fd = dense(*refill_fused(router_logits, topk_weights, topk_ids, keep, scoring, renormalize, topk), n_exp)
    same = ((rd > 0) == (fd > 0)).all(-1)
    gap = (rd - fd).abs().amax(-1)
    return {"rows": int(rd.shape[0]), "rows_differ": int((~same).sum()),
            "max_weight_gap": float(gap[same].max()) if bool(same.any()) else 0.0,
            "max_experts_per_row": int((fd > 0).sum(-1).max())}


def install() -> None:
    from vllm.model_executor.layers.fused_moe.router import base_router as br

    keep = int(os.environ["ARC2_FNX_SKIP_EXPERTS"])
    lo = int(os.environ.get("ARC2_FNX_SKIP_MIN_ROWS", "24"))
    hi = int(os.environ.get("ARC2_FNX_SKIP_MAX_ROWS", "1024"))
    fused = os.environ.get("ARC2_FNX_SKIP_FUSED") == "1"
    topk = int(os.environ.get("ARC2_FNX_SKIP_TOPK", "0")) or None
    check = {"left": int(os.environ.get("ARC2_FNX_SKIP_FUSED_CHECK", "0")), "differ": 0}
    orig = br.BaseRouter._select_experts

    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, **kw):
        topk_weights, topk_ids = orig(self, hidden_states, router_logits, topk_indices_dtype, **kw)
        rows, k = topk_ids.shape
        if keep < k and lo <= rows <= hi and router_logits.shape[0] == rows and getattr(self, "eplb_state", None) is None:
            args = (router_logits, topk_weights, topk_ids, keep, getattr(self, "scoring_func", "softmax"),
                    getattr(self, "renormalize", True), topk)
            if fused and check["left"] > 0 and not torch.cuda.is_current_stream_capturing():
                check["left"] -= 1
                res = compare(*args)
                check["differ"] += res["rows_differ"]
                if res["rows_differ"] or res["max_weight_gap"] > 1e-5 or check["left"] == 0:
                    log.warning("arc2_fnx_plugins: skip fused check %s (rows differing so far %d)", res, check["differ"])
            topk_weights, topk_ids = (refill_fused if fused else refill)(*args)
        return topk_weights, topk_ids

    br.BaseRouter._select_experts = _select_experts
    log.warning("arc2_fnx_plugins: batch-aware expert refill, keep %d, cap %s, rows %d..%d, %s (pid %d)", keep,
                topk or "off", lo, hi, "fused Triton" if fused else "torch ops", os.getpid())
