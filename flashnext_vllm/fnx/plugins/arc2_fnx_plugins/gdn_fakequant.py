"""Simulated 8-bit GDN recurrent state (ARC2_FNX_GDN_FQ=int8row|int8head|fp8row): an accuracy probe, not a speedup.

FN's 36 GDN layers keep a bf16 state per lane per layer ([24, 128, 128] per GPU under TP2, 0.79 MB); decode reads and
writes all of it every step (3.8 ms of a 55 ms step at 56 lanes, 7.3 of 85.6 in an MTP-1 verify step), and it is
about half of a lane's KV-pool footprint. Storing it in 8 bits would halve both, but the state is recurrent: rounding
compounds over thousands of steps. Before writing 8-bit kernels, this measures what the rounding does to answers.

After each GDN layer's core (the outermost of _forward_core / _forward_core_fused_norm / _forward_core_fused_norm_packed
/ _forward_core_rocm), the states this batch just wrote (non-spec slots, and every speculative slot under MTP) are
rounded to 8 bits and back in place:
  int8row   int8, one absmax scale per (head, row): the state is [heads, V, K], so 128 scales of K=128 values each
  int8head  int8, one absmax scale per head (coarser, the cheapest layout)
  fp8row    float8 e4m3, one scale per (head, row)
  none      no rounding: the bf16 control of a forced-decode probe (keeps the fresh-slot fix below)
The GDN core runs eagerly (a graph break), so this runs each step; padded index entries go to the null block. It adds
~3x the state traffic per step, so throughput in this mode is not the 8-bit kernels' speed.

Fresh slots (every mode): a request whose first scheduled chunk is one token (gdn_forced.py's server runs with
--long-prefill-token-threshold 1; in normal serving only when one token of budget is left) is split as a decode
(split_decodes_and_prefills counts short extends as decodes), and the decode kernels read the state and conv slots as
they are. vLLM never zeroes mamba slots (KVBlockZeroer skips them), so such a request would start from the last
state its slot held. The metadata builder marks those requests (no computed tokens yet) and the core zeroes their
slots before running.
"""
from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")
MODES = ("int8row", "int8head", "fp8row", "none")


def fake_quant_(ssm: torch.Tensor, idx: torch.Tensor, mode: str) -> None:
    """Round ssm[idx] ([n, heads, K, V]) to 8 bits and back, in place."""
    s = ssm.index_select(0, idx).float()
    if mode == "int8head":
        amax = s.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    else:
        amax = s.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    if mode == "fp8row":
        q = (s * (448.0 / amax)).to(torch.float8_e4m3fn).float() * (amax / 448.0)
    else:
        q = torch.round(s * (127.0 / amax)).clamp_(-127, 127) * (amax / 127.0)
    ssm.index_copy_(0, idx, q.to(ssm.dtype))


def install(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"ARC2_FNX_GDN_FQ={mode!r}: expected one of {MODES}")
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as g
    from vllm.v1.attention.backends import gdn_attn

    cls = g.QwenGatedDeltaNetAttention
    if getattr(cls, "_arc2_gdn_fq", False):
        return
    depth = {"n": 0}
    seen = {"logged": False, "fresh": False}
    builder = gdn_attn.GDNAttentionMetadataBuilder
    stock_build = builder.build

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        md = stock_build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        n = md.num_decodes
        if n and md.spec_sequence_masks is None and md.non_spec_state_indices_tensor is not None                 and not torch.cuda.is_current_stream_capturing():
            idx = md.non_spec_state_indices_tensor[:n].to(torch.int64)
            new = (common_attn_metadata.compute_num_computed_tokens()[:n] == 0) & (idx >= 0)
            md.arc2_fresh = (idx.clamp_min(0), new)
        return md

    builder.build = build

    def batch_md(self):
        md = get_forward_context().attn_metadata
        if isinstance(md, list):
            md = md[0] if md else None
        return md.get(self.prefix) if isinstance(md, dict) else None

    def zero_fresh(self) -> None:
        md = batch_md(self)
        fresh = getattr(md, "arc2_fresh", None)
        if fresh is None:
            return
        idx, new = fresh
        for t in self.kv_cache[:2]:  # conv state, recurrent state
            keep = (~new).to(t.dtype).view(-1, *([1] * (t.dim() - 1)))
            t.index_copy_(0, idx, t.index_select(0, idx) * keep)
        if not seen["fresh"]:
            seen["fresh"] = True
            log.warning("arc2_fnx_plugins: GDN fresh-slot zeroing on (first decode batch %d rows) (pid %d)",
                        idx.numel(), os.getpid())

    def quantize_batch(self) -> None:
        if mode == "none":
            return
        md = batch_md(self)
        if md is None:
            return
        parts = []
        for t in (getattr(md, "non_spec_state_indices_tensor", None), getattr(md, "spec_state_indices_tensor", None)):
            if isinstance(t, torch.Tensor) and t.numel():
                parts.append(t.reshape(-1))
        if not parts:
            return
        idx = torch.cat(parts).to(torch.int64).clamp_min(0)  # padding (-1) -> the null block
        fake_quant_(self.kv_cache[1], idx, mode)
        if not seen["logged"]:
            seen["logged"] = True
            log.warning("arc2_fnx_plugins: GDN state fake-quant %s on (state %s %s, first batch %d slots) (pid %d)",
                        mode, tuple(self.kv_cache[1].shape), self.kv_cache[1].dtype, idx.numel(), os.getpid())

    for name in ("_forward_core", "_forward_core_fused_norm", "_forward_core_fused_norm_packed", "_forward_core_rocm"):
        stock = getattr(cls, name, None)
        if stock is None:
            continue

        def wrapped(self, *args, _stock=stock, **kwargs):
            if depth["n"] == 0:
                zero_fresh(self)
            depth["n"] += 1
            try:
                return _stock(self, *args, **kwargs)
            finally:
                depth["n"] -= 1
                if depth["n"] == 0:
                    quantize_batch(self)

        setattr(cls, name, wrapped)
    cls._arc2_gdn_fq = True
    log.warning("arc2_fnx_plugins: GDN state fake-quant %s installed (pid %d)", mode, os.getpid())
