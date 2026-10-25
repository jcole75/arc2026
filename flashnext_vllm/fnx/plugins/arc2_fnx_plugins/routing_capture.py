"""ARC-2 routing capture for Qwen4Exp MoE layers on stock vLLM 0.30 (ARC2_FNX_ROUTING_CAPTURE=<dir>).

Wraps BaseRouter._select_experts: after the stock routing (softmax, top-10, renormalize) it adds each real token's
top-k weights into a per-layer mass[E] and its ids into counts[E] (logical ids, before any EPLB mapping).
  - forwards without attention metadata (vLLM's memory-profiling and dummy runs) are skipped;
  - rows past the batch's num_actual_tokens (padding) are dropped;
  - run the server with --enforce-eager: CUDA-graph replays would bypass the hook.
Router inputs are identical on every rank (TP/EP), so rank 0's file is the whole picture.

Splits: the current split name comes from <dir>/split.txt (re-read when it changes; initial value
ARC2_FNX_ROUTING_SPLIT, default "startup"). On a change the old split is written out and the counters restart, so a
driver can write "heldout", run those tasks, wait for them to finish, write "usage", and so on; any later forward
(e.g. a 1-token request) flushes the switch. Snapshots are also rewritten every ARC2_FNX_ROUTING_EVERY first-layer
calls (default 200) to <dir>/routing_<split>_rank<r>.json =
  {"format": "arc2-routing-v1", "split": s, "tokens": {layer: n}, "mass": {layer: [E]}, "counts": {layer: [E]}}
"""
from __future__ import annotations

import json
import os

import torch

_INSTALLED = False


def _actual_tokens() -> int | None:
    """Real token count of the current forward, or None for profiling / dummy forwards."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    md = get_forward_context().attn_metadata
    if md is None:
        return None
    if isinstance(md, list):
        md = md[0] if md else None
    if not isinstance(md, dict):
        return None
    counts = [m.num_actual_tokens for m in md.values() if type(getattr(m, "num_actual_tokens", None)) is int]
    return min(counts) if counts else None


class _Acc:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.every = int(os.environ.get("ARC2_FNX_ROUTING_EVERY", "200"))
        self.split = os.environ.get("ARC2_FNX_ROUTING_SPLIT", "startup")
        self.split_file = os.path.join(out_dir, "split.txt")
        self.split_mtime = None
        self.first_layer = None
        self.reset()

    def reset(self):
        self.mass: dict[int, torch.Tensor] = {}
        self.counts: dict[int, torch.Tensor] = {}
        self.tokens: dict[int, torch.Tensor] = {}
        self.calls = 0

    def _check_split(self):
        try:
            mtime = os.stat(self.split_file).st_mtime_ns
        except OSError:
            return
        if mtime == self.split_mtime:
            return
        self.split_mtime = mtime
        with open(self.split_file) as fh:
            new = fh.read().strip() or self.split
        if new != self.split:
            if self.mass:
                self.dump()
            self.split = new
            self.reset()

    def add(self, layer: int, num_experts: int, weights: torch.Tensor, ids: torch.Tensor, n: int):
        if self.first_layer is None or layer < self.first_layer:
            self.first_layer = layer
        if layer == self.first_layer:
            self._check_split()
        if self.split == "off":  # a driver's explicit pause: nothing is counted (warmup forwards land here too)
            return
        if layer not in self.mass:
            self.mass[layer] = torch.zeros(num_experts, dtype=torch.float64, device=ids.device)
            self.counts[layer] = torch.zeros(num_experts, dtype=torch.int64, device=ids.device)
            self.tokens[layer] = torch.zeros((), dtype=torch.int64, device=ids.device)
        flat = ids[:n].reshape(-1).long()
        w = weights[:n].reshape(-1).to(torch.float64)
        # vLLM's warmup forwards can hand the router hook ids outside 0..E-1 (uninitialized rows; on the RTX PRO 6000
        # an index_add_ device assert killed every boot, arc2fnx-rtxboot-1022): such slots count as nothing
        ok = (flat >= 0) & (flat < num_experts)
        flat, w = torch.where(ok, flat, 0), torch.where(ok, w, 0.0)
        self.mass[layer].index_add_(0, flat, w)
        self.counts[layer].index_add_(0, flat, ok.long())
        self.tokens[layer] += n
        if layer == self.first_layer:
            self.calls += 1
            if self.calls % self.every == 0:
                self.dump()

    def dump(self):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        os.makedirs(self.out_dir, exist_ok=True)
        snap = {"format": "arc2-routing-v1", "split": self.split, "calls": self.calls,
                "tokens": {str(l): int(t) for l, t in sorted(self.tokens.items())},
                "mass": {str(l): m.tolist() for l, m in sorted(self.mass.items())},
                "counts": {str(l): c.tolist() for l, c in sorted(self.counts.items())}}
        path = os.path.join(self.out_dir, f"routing_{self.split}_rank{rank}.json")
        with open(path + ".part", "w") as fh:
            json.dump(snap, fh)
        os.replace(path + ".part", path)


def install(out_dir: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    from vllm.model_executor.models.utils import extract_layer_index

    acc = _Acc(out_dir)
    stock = BaseRouter._select_experts

    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        topk_weights, topk_ids = stock(self, hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)
        layer = getattr(self, "_arc2_layer", -1)
        if layer >= 0 and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            n = _actual_tokens()
            if n is not None:
                acc.add(layer, router_logits.shape[-1], topk_weights, topk_ids, min(n, topk_ids.shape[0]))
        return topk_weights, topk_ids

    BaseRouter._select_experts = _select_experts

    stock_init = MoERunner.__init__

    def runner_init(self, *args, **kwargs):  # tag each target-model router with its decoder-layer index
        stock_init(self, *args, **kwargs)
        router, name = getattr(self, "router", None), getattr(self, "layer_name", "") or ""
        if router is not None and name and "mtp" not in name:
            try:
                router._arc2_layer = extract_layer_index(name)
            except (AssertionError, ValueError):
                router._arc2_layer = -1

    MoERunner.__init__ = runner_init
    _ACC["acc"] = acc
    _INSTALLED = True


_ACC: dict = {}
