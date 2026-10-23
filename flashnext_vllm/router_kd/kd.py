"""KD objective and held-out KL on a cached teacher top-k (ARC-2 ``train_router.py`` ``kd_loss_chunk``, research/router_kd_feasibility_20261022.md).

Teacher record per scored position p (hidden state at p predicts token p+1): the top-``k`` (64) token ids and their log-probabilities under the
full softmax (float32), plus the mass outside them (the tail bucket).  For a student log-softmax ``lq``:

    CE(p)  = -sum_j pt_j * lq[id_j] - tail_t * log(1 - sum_j exp(lq[id_j]))          (the training loss; = KL + teacher entropy over buckets)
    KL(p)  = sum_j pt_j * (lt_j - lq[id_j]) + tail_t * (log tail_t - log tail_q)     (KL between the (k+1)-bucket coarsenings, <= the true KL)

Everything is chunked over positions so the 248k-vocabulary logits of at most ``chunk`` positions exist at once.
"""

from __future__ import annotations

import torch

TOPK = 64
CHUNK = 1024


@torch.no_grad()
def teacher_topk(hidden: torch.Tensor, head, *, k: int = TOPK, chunk: int = CHUNK, tokens: torch.Tensor | None = None):
    """hidden [n, H] -> (ids int32 [n, k], logprobs float32 [n, k]); with ``tokens`` [n] also the NLL [n] of those tokens and top-1 hits."""
    ids, lps, nll, hit = [], [], [], []
    for c in range(0, hidden.shape[0], chunk):
        lp = torch.log_softmax(head(hidden[c:c + chunk]).float(), dim=-1)
        v, i = lp.topk(k, dim=-1)
        ids.append(i.to(torch.int32))
        lps.append(v)
        if tokens is not None:
            t = tokens[c:c + chunk].to(lp.device).long()
            nll.append(-lp.gather(-1, t[:, None])[:, 0])
            hit.append(i[:, 0] == t)
    out = {"ids": torch.cat(ids).cpu(), "lp": torch.cat(lps).cpu()}
    if tokens is not None:
        out["nll"] = torch.cat(nll).cpu()
        out["top1"] = torch.cat(hit).cpu()
    return out


def _parts(lq_full: torch.Tensor, tid: torch.Tensor, tlp: torch.Tensor):
    pt = tlp.float().exp()
    qk = lq_full.gather(-1, tid.long())
    tail_t = (1 - pt.sum(-1)).clamp_min(0)
    tail_q = torch.log1p(-qk.exp().sum(-1).clamp_max(1 - 1e-6))
    return pt, qk, tail_t, tail_q


def kd_ce(hidden: torch.Tensor, head, tid: torch.Tensor, tlp: torch.Tensor) -> torch.Tensor:
    """Per-position CE to the teacher's top-k + tail (differentiable in ``hidden``)."""
    lq = torch.log_softmax(head(hidden).float(), dim=-1)
    pt, qk, tail_t, tail_q = _parts(lq, tid.to(lq.device), tlp.to(lq.device))
    return -(pt * qk).sum(-1) - tail_t * tail_q


@torch.no_grad()
def coarse_kl(hidden: torch.Tensor, head, tid: torch.Tensor, tlp: torch.Tensor, *, chunk: int = CHUNK) -> torch.Tensor:
    """Per-position KL(teacher || student) over the k + 1 buckets, float32 [n] on the CPU."""
    out = []
    for c in range(0, hidden.shape[0], chunk):
        lq = torch.log_softmax(head(hidden[c:c + chunk]).float(), dim=-1)
        t_id, t_lp = tid[c:c + chunk].to(lq.device), tlp[c:c + chunk].to(lq.device).float()
        pt, qk, tail_t, tail_q = _parts(lq, t_id, t_lp)
        kl = (pt * (t_lp - qk)).sum(-1) + torch.where(tail_t > 0, tail_t * (torch.log(tail_t.clamp_min(1e-30)) - tail_q), torch.zeros_like(tail_t))
        out.append(kl.cpu())
    return torch.cat(out) if out else torch.zeros(0)


def kd_backward(hidden: torch.Tensor, head, tid: torch.Tensor, tlp: torch.Tensor, *, scale: float, chunk: int = CHUNK) -> float:
    """Backprop ``scale * sum(CE)`` into ``hidden`` chunk by chunk (each chunk's logits are freed before the next); returns sum(CE).
    ``hidden`` is the window output; the caller then runs ``hidden.backward(grad)`` through the stack (see :func:`backward_through`)."""
    total = 0.0
    for c in range(0, hidden.shape[0], chunk):
        loss = kd_ce(hidden[c:c + chunk], head, tid[c:c + chunk], tlp[c:c + chunk]).sum()
        (loss * scale).backward()
        total += float(loss.detach())
    return total


def backward_through(window_out: torch.Tensor, positions: torch.Tensor, head, tid: torch.Tensor, tlp: torch.Tensor, *, scale: float,
                     chunk: int = CHUNK, extra: torch.Tensor | None = None) -> float:
    """KD on rows ``positions`` of ``window_out`` [S, H] (graph to the routers): detach the rows, accumulate their gradient chunk by chunk,
    then push it through the stack once (ARC-2's pattern).  ``extra``: a scalar loss already scaled (the per-layer MSE term) whose graph
    shares the stack; it goes into the same backward call, so each checkpointed layer is recomputed once.  Returns sum(CE)."""
    rows = window_out.index_select(0, positions.to(window_out.device))
    leaf = rows.detach().requires_grad_(True)
    total = kd_backward(leaf, head, tid, tlp, scale=scale, chunk=chunk)
    if extra is None:
        rows.backward(leaf.grad)
    else:
        torch.autograd.backward([rows, extra], [leaf.grad, None])
    return total
