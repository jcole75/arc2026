#!/usr/bin/env python3
"""Frozen W4A16 routed experts with activation gradients only, for end-to-end router KD on a pruned Flash-Next
(research/router_kd_feasibility_20261022.md).

Weights: Intel's AutoRound W4A16 checkpoint, ``packing_format auto_round:auto_gptq``, sym int4, group 128, per expert and projection:

    qweight int32 [K/8, N]     8 nibbles per word along K (input dim), low nibble first
    qzeros  int32 [K/g, N/8]   8 nibbles per word along N; GPTQ v1 convention: stored value = zero - 1 (sym 4-bit: all 7, zero 8)
    scales  fp16 [K/g, N] in Intel's checkpoint (checked on real layer-5 tensors 10-22); the server keeps them in its bf16 params dtype
    W[k, n] = (q[k, n] - (z_stored[k // g, n] + 1)) * scales[k // g, n]        y = x @ W   (W is [in, out])

Same arithmetic as ``scripts/router_recovery.dequant_w4`` and ``scripts/w3_overlay.intel_w4_dequant`` (the test checks both).

Training contract (routers only):

* expert weights are buffers (never ``Parameter``s, ``requires_grad`` False), so no optimizer sees them and no weight gradient exists;
* :class:`FrozenW4Matmul` dequantises in forward and again in backward and saves only references to the packed buffers, so autograd keeps
  no dense copy of any expert (the dense weight lives for one matmul); backward returns ``dL/dx = dL/dy @ W^T`` only;
* the bank holds only the experts kept by the prune mask (renumbered 0..kept-1 in ascending original id, like
  ``scripts/expert_prune.filter_weights``), and the router is sliced to the same rows (:class:`KeptTopKRouter`);
* routing is the served one: softmax in fp32 over the kept rows, top-k, renormalised (``norm_topk_prob``); gradients reach the router
  through the top-k weights with the selection fixed, exactly as in transformers' ``Qwen4ExpTextTopKRouter``.

:class:`PrunedW4SparseMoeBlock` is a drop-in replacement for transformers' ``Qwen4ExpTextSparseMoeBlock`` (same forward signature and
output; the shared expert and its gate stay the frozen BF16 modules of the original block).

Two expert paths (``W4ExpertBank(path=...)`` or ``ROUTER_KD_EXPERT_PATH``; same math, same autograd contract):

* ``bulk`` (default): the (token, slot) rows sorted by expert once; the hit experts dequantised in blocks of ``block`` experts
  (``ROUTER_KD_EXPERT_BLOCK``, default 64) by one vectorised dequant each (:func:`expert_stack`, bit-identical to :func:`effective_weight`),
  then grouped GEMMs (``torch._grouped_mm`` on CUDA bf16, a loop of per-expert matmuls on the sorted segments otherwise:
  ``ROUTER_KD_GEMM`` auto / grouped / segments) inside :class:`FrozenW4Experts`, which saves the packed buffers and the gate/up activations
  (never a dense weight) and dequantises again in backward.  Each token's weighted rows are added in ascending expert order, the loop's
  ``index_add_`` order, without atomics (deterministic on CUDA).
* ``loop``: the reference, one dequant + two matmuls per hit expert (:class:`FrozenW4Matmul`), ~25 launches per expert per layer.
"""

from __future__ import annotations

import itertools
import os
import sys
import warnings
from typing import Callable, Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

GROUP = 128
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("qweight", "qzeros", "scales")
EXPERT_NAME = "model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.{part}"
ROUTER_NAME = "model.language_model.layers.{layer}.mlp.gate.weight"


class W4Error(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------------- unpack / dequant
def _shifts(device) -> torch.Tensor:
    return torch.arange(0, 32, 4, dtype=torch.int32, device=device)


def unpack_rows(packed: torch.Tensor) -> torch.Tensor:
    """int32 [..., R/8, C] -> int32 [..., R, C]: nibble i of word j is row 8 j + i (qweight layout)."""
    if packed.dtype != torch.int32:
        raise W4Error(f"packed weights must be int32, got {packed.dtype}")
    *lead, r8, c = packed.shape
    q = (packed.unsqueeze(-2) >> _shifts(packed.device).view(8, 1)) & 0xF        # [..., R/8, 8, C]
    return q.reshape(*lead, r8 * 8, c)


def unpack_cols(packed: torch.Tensor) -> torch.Tensor:
    """int32 [..., R, C/8] -> int32 [..., R, C]: nibble i of word j is column 8 j + i (qzeros layout)."""
    if packed.dtype != torch.int32:
        raise W4Error(f"packed zeros must be int32, got {packed.dtype}")
    *lead, r, c8 = packed.shape
    z = (packed.unsqueeze(-1) >> _shifts(packed.device)) & 0xF                     # [..., R, C/8, 8]
    return z.reshape(*lead, r, c8 * 8)


def dequant_w4(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None = None, *, group: int = GROUP,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Packed [..., K/8, N] (+ scales [..., K/g, N], zeros [..., K/g, N/8] or None = sym zero 8) -> dense [..., K, N] in ``dtype``."""
    q = unpack_rows(qweight)
    k = q.shape[-2]
    if scales.shape[-2] * group != k or scales.shape[-1] != q.shape[-1]:
        raise W4Error(f"scales {tuple(scales.shape)} do not match K={k}, N={q.shape[-1]}, group {group}")
    if qzeros is None:
        zero = torch.tensor(8, dtype=torch.int32, device=q.device)
        codes = (q - zero).to(dtype)
    else:
        z = unpack_cols(qzeros) + 1                                                 # GPTQ v1: stored z - 1
        if z.shape[-2:] != scales.shape[-2:]:
            raise W4Error(f"qzeros unpack to {tuple(z.shape)}, scales are {tuple(scales.shape)}")
        codes = (q - z.repeat_interleave(group, dim=-2)).to(dtype)
    return codes * scales.to(dtype).repeat_interleave(group, dim=-2)


REQUANT_MODES = (None, "int3_humming")


def humming_requant_int3(w: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """The int3 g128 load-time requant humming applies to the dequantised W4 experts of the int3 layers (``--w3-layers``, no overlay):
    per group of ``group`` input channels (along K of our [..., K, N] layout) the fp32 kernel scale ``s = max(maxabs/4, minabs/3)``, negated
    when the positive side dominates (dominant extreme -> code 0), codes ``clamp(round(w / s) + 4, 0, 7)``, value ``(code - 4) * bf16(s)``
    (quant_weight.cuh 233-244 + utils/weight.py 94-101; research/w3_bf16_overlay_20261020.md).  Same arithmetic as
    ``scripts/w3_overlay.humming_requant`` on the [N, K] transpose (the test checks it bit for bit).  Input float32, output float32."""
    *lead, k, n = w.shape
    if k % group:
        raise W4Error(f"K {k} is not a multiple of the group {group}")
    wg = w.float().reshape(*lead, k // group, group, n)
    mx, mn = wg.amax(dim=-2), wg.amin(dim=-2)
    maxabs, minabs = torch.maximum(mx, -mn), torch.minimum(mx, -mn)
    s = torch.maximum(maxabs / 4, minabs / 3)
    s = torch.where(mx > -mn, -s, s)
    s = torch.where(s == 0, torch.full_like(s, 1e-30), s)
    codes = torch.clamp(torch.round(wg * (1.0 / s).unsqueeze(-2)) + 4, 0, 7)
    return ((codes - 4) * s.to(torch.bfloat16).float().unsqueeze(-2)).reshape(*lead, k, n)


def effective_weight(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None, *, group: int = GROUP,
                     dtype: torch.dtype = torch.float32, requant: str | None = None) -> torch.Tensor:
    """The weight the served kernel multiplies: W4 dequant, optionally followed by the int3 requant (``requant="int3_humming"``)."""
    if requant is None:
        return dequant_w4(qweight, scales, qzeros, group=group, dtype=dtype)
    if requant != "int3_humming":
        raise W4Error(f"unknown requant mode {requant!r}")
    # the server holds the checkpoint's scales in its bf16 params dtype (Intel stores fp16 scales; --dtype bfloat16), so the W4 values the
    # requant sees are (q - 8) * bf16(scale), evaluated in fp32
    w = dequant_w4(qweight, scales.to(torch.bfloat16), qzeros, group=group, dtype=torch.float32)
    return humming_requant_int3(w, group).to(dtype)


def zeros_are_sym(qzeros: torch.Tensor, stored: int = 7) -> bool:
    """True when every stored zero nibble equals ``stored`` (Intel sym int4: 7), so the zeros tensor can be dropped."""
    return bool((unpack_cols(qzeros) == stored).all())


# ------------------------------------------------------------------------------------------------------------ bulk (batched) dequant
def dequant_w4_fast(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None = None, *, group: int = GROUP,
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """:func:`dequant_w4` bit for bit with ~4x less memory traffic (7 instead of ~30 bytes per weight in bf16), for the bulk path: the
    little-endian int32 words are read as bytes (byte j holds nibbles 2j and 2j + 1), the nibbles are split into uint8, the zero is
    subtracted in int8 (q - z lies in [-16, 14]) and one multiply writes ``dtype``; int8 -> ``dtype`` is exact, so the one rounding is that
    of ``(q - z) * scale``, as in :func:`dequant_w4`."""
    if qweight.dtype != torch.int32:
        raise W4Error(f"packed weights must be int32, got {qweight.dtype}")
    if sys.byteorder != "little":   # pragma: no cover - CPU and CUDA are little-endian
        raise W4Error("dequant_w4_fast assumes little-endian int32 words")
    *lead, k8, n = qweight.shape
    k = k8 * 8
    if scales.shape[-2] * group != k or scales.shape[-1] != n:
        raise W4Error(f"scales {tuple(scales.shape)} do not match K={k}, N={n}, group {group}")
    b = qweight.contiguous().view(torch.uint8).view(*lead, k8, n, 4).transpose(-1, -2)          # [..., K/8, 4 bytes, N]
    q = torch.empty((*lead, k8, 4, 2, n), dtype=torch.uint8, device=qweight.device)              # row 8 i + 2 j + h
    torch.bitwise_and(b, 15, out=q[..., 0, :])
    torch.bitwise_right_shift(b, 4, out=q[..., 1, :])
    q = q.view(torch.int8).view(*lead, k // group, group, n)
    if qzeros is None:
        q.sub_(8)
    else:
        z = unpack_cols(qzeros) + 1                                                                # GPTQ v1: stored z - 1
        if z.shape[-2:] != scales.shape[-2:]:
            raise W4Error(f"qzeros unpack to {tuple(z.shape)}, scales are {tuple(scales.shape)}")
        q.sub_(z.to(torch.int8).unsqueeze(-2))
    return torch.mul(q, scales.to(dtype).unsqueeze(-2)).view(*lead, k, n)


REQUANT_CHUNK = 8   # experts per int3 requant call: its fp32 intermediates are ~5x the output stack


def expert_stack(qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None, ids: torch.Tensor | slice, *,
                 group: int = GROUP, dtype: torch.dtype = torch.float32, requant: str | None = None) -> torch.Tensor:
    """Dense [len(ids), K, N] weights of the experts ``ids`` (int64 index tensor or slice into the stacked buffers) as the kernel multiplies
    them, i.e. :func:`effective_weight` of each, bit for bit: one vectorised dequant per call (the int3 requant in chunks of
    :data:`REQUANT_CHUNK` experts)."""
    q, s = qweight[ids], scales[ids]
    z = None if qzeros is None else qzeros[ids]
    if requant is None:
        return dequant_w4_fast(q, s, z, group=group, dtype=dtype)
    if requant != "int3_humming":
        raise W4Error(f"unknown requant mode {requant!r}")
    out = torch.empty((q.shape[0], q.shape[-2] * 8, q.shape[-1]), dtype=dtype, device=q.device)
    for a in range(0, q.shape[0], REQUANT_CHUNK):
        c = slice(a, a + REQUANT_CHUNK)
        # as effective_weight: the W4 values the requant sees use the server's bf16 scales, evaluated in fp32; the copy casts to dtype
        w = dequant_w4_fast(q[c], s[c].to(torch.bfloat16), None if z is None else z[c], group=group, dtype=torch.float32)
        out[c] = humming_requant_int3(w, group)
    return out


# --------------------------------------------------------------------------------------------------------------- grouped GEMMs
GEMM_MODES = ("auto", "grouped", "segments")
_GROUPED_FAILED: list[str] = []   # the first grouped_mm failure: segments from then on, for the rest of the process


def resolve_gemm(mode: str, x: torch.Tensor, dims: Iterable[int]) -> str:
    """'grouped' (``torch._grouped_mm``) or 'segments' (per-expert matmuls on the sorted rows).  Grouped needs every GEMM dim a multiple of
    8 (16-byte strides, the kernel's layout rule in torch 2.13) and a dtype it runs: bf16 on CUDA; bf16/fp32/fp16 in the CPU fallback of
    torch >= 2.13.  auto: grouped only on CUDA (the CPU reference stays the exact segment loop); grouped: wherever it can run (the tests use
    it to exercise the offsets on the CPU); otherwise, and after a grouped failure in auto mode, segments."""
    if mode not in GEMM_MODES:
        raise W4Error(f"unknown gemm mode {mode!r}")
    if mode == "segments":
        return "segments"
    dtypes = (torch.bfloat16,) if x.is_cuda else (torch.bfloat16, torch.float32, torch.float16)
    ok = hasattr(torch, "_grouped_mm") and all(int(d) % 8 == 0 for d in dims) and x.dtype in dtypes
    if mode == "grouped":
        return "grouped" if ok else "segments"
    return "grouped" if ok and not _GROUPED_FAILED and x.is_cuda else "segments"


def grouped_matmul(x: torch.Tensor, w: torch.Tensor, counts: Sequence[int], impl: str) -> torch.Tensor:
    """Rows of ``x`` [sum(counts), K] grouped by expert (``counts[e]`` consecutive rows each, all > 0) times ``w`` [E, K, N] (row-major, or a
    transposed view of [E, N, K]) -> [rows, N]."""
    if impl == "grouped" and not _GROUPED_FAILED:
        offs = torch.tensor(list(itertools.accumulate(counts)), dtype=torch.int32, device=x.device)
        try:
            return torch._grouped_mm(x.contiguous(), w, offs=offs)
        except (RuntimeError, NotImplementedError) as exc:   # e.g. a layout rule of another torch build: correct, slower
            warnings.warn(f"torch._grouped_mm failed ({str(exc)[:200]}); using per-expert segment matmuls", RuntimeWarning, stacklevel=2)
            _GROUPED_FAILED.append(str(exc)[:200])
    out = x.new_empty((x.shape[0], w.shape[-1]))
    r = 0
    for e, c in enumerate(counts):
        out[r:r + c] = x[r:r + c] @ w[e]        # the loop path's ``x @ w`` on the same rows
        r += c
    return out


# ------------------------------------------------------------------------------------------------------------- the bulk functions
def _blocks(counts: Sequence[int], block: int):
    """(expert slice, row slice, counts) per block of ``block`` consecutive used experts."""
    r = 0
    for b0 in range(0, len(counts), block):
        cnt = counts[b0:b0 + block]
        yield slice(b0, b0 + len(cnt)), slice(r, r + sum(cnt)), cnt
        r += sum(cnt)


def _sum_rows(y: torch.Tensor, pos_t: torch.Tensor) -> torch.Tensor:
    """out[t] = sum_j y[pos_t[j, t]], added in j order; ``pos_t`` [k, T] lists each token's rows in ascending expert order, so a token's
    contributions are added in the order of the loop's per-expert ``index_add_`` (same rounding), deterministically."""
    out = y.index_select(0, pos_t[0])
    for j in range(1, pos_t.shape[0]):
        out.add_(y.index_select(0, pos_t[j]))
    return out


class _GatherRows(torch.autograd.Function):
    """x[tok] (the rows sorted by expert); backward sums each token's row gradients in ascending expert order (no atomics)."""

    @staticmethod
    def forward(ctx, x, tok, pos_t):
        ctx.save_for_backward(pos_t)
        return x.index_select(0, tok)

    @staticmethod
    def backward(ctx, grad):
        (pos_t,) = ctx.saved_tensors
        return _sum_rows(grad, pos_t), None, None


class _CombineRows(torch.autograd.Function):
    """The adjoint of :class:`_GatherRows`: out[t] = sum of token t's weighted expert rows; backward gathers grad_out[tok]."""

    @staticmethod
    def forward(ctx, y, tok, pos_t):
        ctx.save_for_backward(tok)
        return _sum_rows(y, pos_t)

    @staticmethod
    def backward(ctx, grad):
        (tok,) = ctx.saved_tensors
        return grad.index_select(0, tok), None, None


class FrozenW4Experts(torch.autograd.Function):
    """y = down(silu(gate) * up) of every sorted row ``x`` [R, H] with its expert's frozen W4 weights (``counts`` rows per used expert, the
    used local ids ``ids`` or None = all experts in order).  Gradient w.r.t. ``x`` only.  Saves references to the packed buffers and the
    gate/up activations [R, 2I] (``save``), never a dense weight: each block of ``block`` experts is dequantised for one GEMM and freed, in
    forward and again in backward (where the activation gradient of silu(g) * u comes from autograd on the saved g, u, the loop's own ops)."""

    @staticmethod
    def forward(ctx, x, ids, gu_q, gu_s, gu_z, dn_q, dn_s, dn_z, counts, group, requant, block, impl, save):
        if any(t is not None and t.requires_grad for t in (gu_q, gu_s, gu_z, dn_q, dn_s, dn_z)):
            raise W4Error("frozen W4 tensors must not require grad")
        if x.shape[-1] != gu_q.shape[-2] * 8 or sum(counts) != x.shape[0]:
            raise W4Error(f"rows {tuple(x.shape)} do not match the experts (K={gu_q.shape[-2] * 8}) or the counts (sum {sum(counts)})")
        y = x.new_empty((x.shape[0], dn_q.shape[-1]))
        keep = x.new_empty((x.shape[0], gu_q.shape[-1])) if save else None
        for es, rs, cnt in _blocks(counts, block):
            sel = es if ids is None else ids[es]
            w = expert_stack(gu_q, gu_s, gu_z, sel, group=group, dtype=x.dtype, requant=requant)
            gu = grouped_matmul(x[rs], w, cnt, impl)
            del w
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            w = expert_stack(dn_q, dn_s, dn_z, sel, group=group, dtype=x.dtype, requant=requant)
            y[rs] = grouped_matmul(act, w, cnt, impl)
            del w, act
            if save:
                keep[rs] = gu
        ctx.meta = (counts, group, requant, block, impl, ids is not None, gu_z is not None, dn_z is not None)
        ctx.save_for_backward(keep, *(t for t in (ids, gu_q, gu_s, gu_z, dn_q, dn_s, dn_z) if t is not None))
        return y

    @staticmethod
    def backward(ctx, grad_y):
        counts, group, requant, block, impl, has_ids, has_gz, has_dz = ctx.meta
        saved = list(ctx.saved_tensors)
        keep = saved.pop(0)
        ids = saved.pop(0) if has_ids else None
        gu_q, gu_s = saved.pop(0), saved.pop(0)
        gu_z = saved.pop(0) if has_gz else None
        dn_q, dn_s = saved.pop(0), saved.pop(0)
        dn_z = saved.pop(0) if has_dz else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            if keep is None:
                raise W4Error("backward through FrozenW4Experts that was run with save=False")
            grad_y = grad_y.contiguous()
            grad_x = grad_y.new_empty((grad_y.shape[0], gu_q.shape[-2] * 8))
            for es, rs, cnt in _blocks(counts, block):
                sel = es if ids is None else ids[es]
                w = expert_stack(dn_q, dn_s, dn_z, sel, group=group, dtype=grad_y.dtype, requant=requant)
                g_act = grouped_matmul(grad_y[rs], w.transpose(-1, -2), cnt, impl)
                del w
                with torch.enable_grad():
                    gu = keep[rs].detach().requires_grad_(True)
                    gate, up = gu.chunk(2, dim=-1)
                    (g_gu,) = torch.autograd.grad(F.silu(gate) * up, gu, g_act)
                w = expert_stack(gu_q, gu_s, gu_z, sel, group=group, dtype=grad_y.dtype, requant=requant)
                grad_x[rs] = grouped_matmul(g_gu.contiguous(), w.transpose(-1, -2), cnt, impl)
                del w
        return (grad_x,) + (None,) * 13


# ------------------------------------------------------------------------------------------------------------- the autograd function
class FrozenW4Matmul(torch.autograd.Function):
    """y = x @ dequant(W): gradient w.r.t. x only; saves the packed buffers (references, no copy), never the dense weight."""

    @staticmethod
    def forward(ctx, x, qweight, scales, qzeros, group, requant=None):
        if qweight.requires_grad or scales.requires_grad:
            raise W4Error("frozen W4 tensors must not require grad")
        w = effective_weight(qweight, scales, qzeros, group=group, dtype=x.dtype, requant=requant)
        ctx.group, ctx.requant = group, requant
        ctx.has_zeros = qzeros is not None
        ctx.save_for_backward(qweight, scales, *((qzeros,) if qzeros is not None else ()))
        return x @ w

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        qweight, scales = saved[0], saved[1]
        qzeros = saved[2] if ctx.has_zeros else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            w = effective_weight(qweight, scales, qzeros, group=ctx.group, dtype=grad_out.dtype, requant=ctx.requant)
            grad_x = grad_out @ w.transpose(-1, -2)
        return grad_x, None, None, None, None, None


def w4_matmul(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor | None = None, *,
              group: int = GROUP, requant: str | None = None) -> torch.Tensor:
    return FrozenW4Matmul.apply(x, qweight, scales, qzeros, group, requant)


# ------------------------------------------------------------------------------------------------------------------------- modules
EXPERT_PATHS = ("bulk", "loop")
DEFAULT_BLOCK = 64   # experts per dequant block: a 64-expert bf16 gate_up stack of Flash-Next is 0.42 GB, the down stack 0.21 GB


def default_expert_path() -> dict[str, object]:
    """The expert path a new bank takes: ``ROUTER_KD_EXPERT_PATH`` (bulk|loop), ``ROUTER_KD_GEMM`` (auto|grouped|segments),
    ``ROUTER_KD_EXPERT_BLOCK`` (experts per dequant block)."""
    return {"path": os.environ.get("ROUTER_KD_EXPERT_PATH") or "bulk", "gemm": os.environ.get("ROUTER_KD_GEMM") or "auto",
            "block": int(os.environ.get("ROUTER_KD_EXPERT_BLOCK") or DEFAULT_BLOCK)}


class W4ExpertBank(nn.Module):
    """The kept routed experts of one layer, packed.  gate and up are concatenated along N (HF ``gate_up_proj`` order: gate first).

    Buffers: gu_qweight int32 [E, H/8, 2I], gu_scales [E, H/g, 2I], gu_qzeros int32 [E, H/g, 2I/8] or absent (sym),
             dn_qweight int32 [E, I/8, H], dn_scales [E, I/g, H], dn_qzeros int32 [E, I/g, H/8] or absent.
    ``forward(hidden [T, H], top_k_index [T, k] (local ids), top_k_weights [T, k]) -> [T, H]`` like ``Qwen4ExpTextExperts``.
    ``path`` / ``gemm`` / ``block`` (attributes, switchable at runtime; defaults :func:`default_expert_path`) pick the expert path."""

    def __init__(self, gu_qweight, gu_scales, dn_qweight, dn_scales, gu_qzeros=None, dn_qzeros=None, *, group: int = GROUP,
                 act: str = "silu", kept_ids: Sequence[int] | None = None, requant: str | None = None, path: str | None = None,
                 gemm: str | None = None, block: int | None = None):
        super().__init__()
        if requant not in REQUANT_MODES:
            raise W4Error(f"unknown requant mode {requant!r}")
        self.requant = requant
        env = default_expert_path()
        self.path, self.gemm, self.block = path or env["path"], gemm or env["gemm"], int(block or env["block"])
        if self.path not in EXPERT_PATHS or self.gemm not in GEMM_MODES or self.block < 1:
            raise W4Error(f"bad expert path {self.path!r} / gemm {self.gemm!r} / block {self.block}")
        e, h8, i2 = gu_qweight.shape
        if dn_qweight.shape != (e, i2 // 2 // 8, h8 * 8):
            raise W4Error(f"down qweight {tuple(dn_qweight.shape)} does not match gate_up {tuple(gu_qweight.shape)}")
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.group = e, h8 * 8, i2 // 2, group
        for name, t in (("gu_qweight", gu_qweight), ("gu_scales", gu_scales), ("dn_qweight", dn_qweight), ("dn_scales", dn_scales),
                        ("gu_qzeros", gu_qzeros), ("dn_qzeros", dn_qzeros)):
            if t is not None and t.requires_grad:
                raise W4Error(f"{name} requires grad")
            self.register_buffer(name, t, persistent=False)
        if kept_ids is not None and len(kept_ids) != e:
            raise W4Error(f"{len(kept_ids)} kept ids for {e} experts")
        self.register_buffer("kept_ids", torch.tensor(list(kept_ids) if kept_ids is not None else range(e), dtype=torch.long),
                             persistent=False)
        if act != "silu":
            raise W4Error("only silu experts are supported")

    def dense(self, expert: int, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        """(W_gate_up [H, 2I], W_down [I, H]) as the kernel multiplies them (requant applied), for references and checks."""
        gz = None if self.gu_qzeros is None else self.gu_qzeros[expert]
        dz = None if self.dn_qzeros is None else self.dn_qzeros[expert]
        return (effective_weight(self.gu_qweight[expert], self.gu_scales[expert], gz, group=self.group, dtype=dtype, requant=self.requant),
                effective_weight(self.dn_qweight[expert], self.dn_scales[expert], dz, group=self.group, dtype=dtype, requant=self.requant))

    def expert_forward(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        gz = None if self.gu_qzeros is None else self.gu_qzeros[expert]
        dz = None if self.dn_qzeros is None else self.dn_qzeros[expert]
        gate, up = w4_matmul(x, self.gu_qweight[expert], self.gu_scales[expert], gz, group=self.group,
                             requant=self.requant).chunk(2, dim=-1)
        return w4_matmul(F.silu(gate) * up, self.dn_qweight[expert], self.dn_scales[expert], dz, group=self.group, requant=self.requant)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.path not in EXPERT_PATHS:
            raise W4Error(f"unknown expert path {self.path!r}")
        if self.path == "bulk" and top_k_index.numel():
            return self.forward_bulk(hidden_states, top_k_index, top_k_weights)
        return self.forward_loop(hidden_states, top_k_index, top_k_weights)

    def forward_bulk(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        t, k = top_k_index.shape
        with torch.no_grad():
            if int(top_k_index.min()) < 0 or int(top_k_index.max()) >= self.num_experts:
                raise W4Error("routing index outside the kept experts")
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)                     # rows by (expert, token, slot), as the loop visits them
            counts = torch.bincount(flat, minlength=self.num_experts)
            used = torch.nonzero(counts).flatten()
            cnt = tuple(counts[used].tolist())
            ids = None if len(cnt) == self.num_experts else used
            tok = order // k
            inv = torch.empty_like(order)
            inv[order] = torch.arange(order.numel(), device=order.device)
            pos_t = inv.view(t, k).sort(dim=-1).values.t().contiguous()   # [k, T]: each token's rows in ascending expert order
        impl = resolve_gemm(self.gemm, hidden_states, (self.hidden_dim, 2 * self.intermediate_dim, self.intermediate_dim))
        save = torch.is_grad_enabled() and hidden_states.requires_grad
        x = _GatherRows.apply(hidden_states, tok, pos_t)
        y = FrozenW4Experts.apply(x, ids, self.gu_qweight, self.gu_scales, self.gu_qzeros, self.dn_qweight, self.dn_scales, self.dn_qzeros,
                                  cnt, self.group, self.requant, self.block, impl, save)
        y = (y * top_k_weights.reshape(-1)[order].unsqueeze(-1)).to(hidden_states.dtype)
        return _CombineRows.apply(y, tok, pos_t)

    def forward_loop(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            if top_k_index.numel() and (int(top_k_index.min()) < 0 or int(top_k_index.max()) >= self.num_experts):
                raise W4Error("routing index outside the kept experts")
            flat = top_k_index.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        k = top_k_index.shape[-1]
        start = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            sel = order[start:start + c]
            start += c
            tok, slot = sel // k, sel % k
            y = self.expert_forward(hidden_states[tok], e) * top_k_weights[tok, slot, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class KeptTopKRouter(nn.Module):
    """``Qwen4ExpTextTopKRouter`` on the kept rows only (the one trainable tensor).  Returns (logits, top-k weights, local ids)."""

    def __init__(self, weight: torch.Tensor, top_k: int, *, norm_topk_prob: bool = True, kept_ids: Sequence[int] | None = None):
        super().__init__()
        self.top_k, self.norm_topk_prob = top_k, norm_topk_prob
        self.num_experts, self.hidden_dim = weight.shape
        if top_k > self.num_experts:
            raise W4Error(f"top_k {top_k} > {self.num_experts} kept experts")
        # fp32 master copy for a bf16/fp16 checkpoint: AdamW steps of ~lr (2e-5) are below the bf16 ulp of typical router weights and
        # would round away; the forward casts to the activation dtype, so at init the logits are exactly the served bf16 ones
        master = weight.detach().float() if weight.dtype in (torch.bfloat16, torch.float16) else weight.detach()
        self.weight = nn.Parameter(master.clone())
        self.keep = None   # masked mode: bool [num_experts] (False -> logit -inf), see scripts/router_kd/model.set_keep_masks
        self.register_buffer("kept_ids", torch.tensor(list(kept_ids) if kept_ids is not None else range(self.num_experts),
                                                      dtype=torch.long), persistent=False)

    @classmethod
    def from_full(cls, full_weight: torch.Tensor, kept_ids: Sequence[int], top_k: int, **kw) -> "KeptTopKRouter":
        ids = sorted(int(i) for i in kept_ids)
        if len(set(ids)) != len(ids) or ids[0] < 0 or ids[-1] >= full_weight.shape[0]:
            raise W4Error("kept ids must be distinct and inside the router")
        return cls(full_weight.detach().index_select(0, torch.tensor(ids, device=full_weight.device)), top_k, kept_ids=ids, **kw)

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hidden_states, self.weight.to(hidden_states.dtype))
        if self.keep is not None:
            logits = logits.masked_fill(~self.keep, float("-inf"))
        top_v, top_i = topk_route(logits, self.top_k, self.norm_topk_prob)
        return logits, top_v, top_i


def topk_route(logits: torch.Tensor, top_k: int, norm_topk_prob: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """The served routing on router logits: softmax in fp32, top-k, renormalised; weights in the logits' dtype."""
    probs = torch.softmax(logits, dtype=torch.float, dim=-1)
    top_v, top_i = torch.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    return top_v.to(logits.dtype), top_i


class LayerMSE:
    """ARC-2's per-layer local term (``scripts/moeprune/moe_lib.py`` ``arc_teacher_w``, train_router.py ``--local-weight``) for router KD:
    every enabled block (:func:`scripts.router_kd.model.enable_layer_mse`) computes, on each forward with grad, the UNPRUNED block output on
    its own input (the frozen original router over all experts of the bank, no grad) and records

        mse_l = sum_t ||y_student_t - y_unpruned_t||^2 / max(sum_t ||y_unpruned_t||^2, 1e-6 T)       (block outputs incl. the shared expert)

    i.e. the error relative to the unpruned output's mean square, so every layer weighs the same whatever its output scale (deep layers'
    outputs are larger and would dominate a raw MSE).  The student input is not detached: the term also reaches earlier routers.  Losses are
    recorded only between :meth:`start` and :meth:`stop` (the first forward of a window), not in the gradient-checkpoint recompute during
    backward, which still builds the same graph (so the recompute matches the first pass) and drops it."""

    def __init__(self):
        self.active = False
        self.losses: dict[int, torch.Tensor] = {}
        self.tokens: dict[int, int] = {}

    def start(self) -> None:
        self.losses.clear()
        self.tokens.clear()
        self.active = True

    def stop(self) -> dict[int, torch.Tensor]:
        self.active = False
        return dict(self.losses)

    def record(self, layer: int, loss: torch.Tensor, tokens: int) -> None:
        if self.active:
            self.losses[layer] = loss
            self.tokens[layer] = tokens


class PrunedW4SparseMoeBlock(nn.Module):
    """Drop-in for ``Qwen4ExpTextSparseMoeBlock``: kept-row router + frozen W4 bank + the original (frozen) shared expert and gate.
    ``local`` (None, or (LayerMSE, frozen original router rows, layer index)) adds the per-layer MSE target of :class:`LayerMSE`."""

    def __init__(self, gate: KeptTopKRouter, experts: W4ExpertBank, shared_expert: nn.Module, shared_expert_gate: nn.Module):
        super().__init__()
        if gate.num_experts != experts.num_experts or not torch.equal(gate.kept_ids.cpu(), experts.kept_ids.cpu()):
            raise W4Error("router rows and expert bank disagree on the kept experts")
        self.gate, self.experts = gate, experts
        self.shared_expert, self.shared_expert_gate = shared_expert, shared_expert_gate
        for p in list(shared_expert.parameters()) + list(shared_expert_gate.parameters()):
            p.requires_grad_(False)
        self.local: tuple[LayerMSE, torch.Tensor, int] | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, s, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        shared = self.shared_expert(x)
        _, weights, idx = self.gate(x)
        out = self.experts(x, idx, weights)
        gated = torch.sigmoid(self.shared_expert_gate(x)) * shared
        out = out + gated
        if self.local is not None and torch.is_grad_enabled():
            self._local_mse(x, out, gated)
        return out.reshape(b, s, h)

    def _local_mse(self, x: torch.Tensor, out: torch.Tensor, gated: torch.Tensor) -> None:
        sink, ref_weight, layer = self.local
        with torch.no_grad():
            tv, ti = topk_route(F.linear(x, ref_weight.to(x.dtype)), self.gate.top_k, self.gate.norm_topk_prob)
            target = (self.experts(x, ti, tv) + gated).float()
            denom = target.square().sum(-1).mean().clamp_min(1e-6)
        sink.record(layer, (out.float() - target).square().sum(-1).mean() / denom, int(x.shape[0]))


# ------------------------------------------------------------------------------------------------------------------------ loading
def stack_layer_experts(get: Callable[[str], torch.Tensor], layer: int, kept_ids: Iterable[int], *, group: int = GROUP,
                        drop_sym_zeros: bool = True, device=None, name: str = EXPERT_NAME, kept_order_check: bool = True,
                        requant: str | None = None) -> W4ExpertBank:
    """Build the bank of one layer from per-expert checkpoint tensors (``get(name) -> tensor``, e.g. a safetensors ``get_tensor``).
    Kept experts are stacked in ascending original id (the renumbering of ``scripts/expert_prune.filter_weights``); gate and up are
    concatenated along N.  With ``drop_sym_zeros`` the zeros are verified to be all 7 and dropped (the served Marlin layout keeps none)."""
    ids = sorted(int(i) for i in kept_ids)
    if kept_order_check and len(set(ids)) != len(ids):
        raise W4Error("duplicate kept ids")
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("gu_q", "gu_s", "gu_z", "dn_q", "dn_s", "dn_z")}
    for e in ids:
        t = {(p, part): get(name.format(layer=layer, expert=e, proj=p, part=part)) for p in PROJECTIONS for part in PARTS}
        parts["gu_q"].append(torch.cat([t["gate_proj", "qweight"], t["up_proj", "qweight"]], dim=-1))
        parts["gu_s"].append(torch.cat([t["gate_proj", "scales"], t["up_proj", "scales"]], dim=-1))
        parts["gu_z"].append(torch.cat([t["gate_proj", "qzeros"], t["up_proj", "qzeros"]], dim=-1))
        parts["dn_q"].append(t["down_proj", "qweight"])
        parts["dn_s"].append(t["down_proj", "scales"])
        parts["dn_z"].append(t["down_proj", "qzeros"])
    st = {k: torch.stack(v).to(device) if device is not None else torch.stack(v) for k, v in parts.items()}
    gz, dz = st["gu_z"], st["dn_z"]
    if drop_sym_zeros:
        if not (zeros_are_sym(gz) and zeros_are_sym(dz)):
            raise W4Error(f"layer {layer}: zero points are not all 7 (not sym int4); keep them (drop_sym_zeros=False)")
        gz = dz = None
    return W4ExpertBank(st["gu_q"], st["gu_s"], st["dn_q"], st["dn_s"], gz, dz, group=group, kept_ids=ids, requant=requant)


def prune_block(block: nn.Module, bank: W4ExpertBank, full_router_weight: torch.Tensor | None = None) -> PrunedW4SparseMoeBlock:
    """Replace an HF ``Qwen4ExpTextSparseMoeBlock`` (its routed experts unused) by the pruned W4 block; router rows sliced to the bank."""
    w = full_router_weight if full_router_weight is not None else block.gate.weight
    gate = KeptTopKRouter.from_full(w, bank.kept_ids.tolist(), block.gate.top_k, norm_topk_prob=block.gate.norm_topk_prob)
    return PrunedW4SparseMoeBlock(gate, bank, block.shared_expert, block.shared_expert_gate)


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Freeze everything, then unfreeze the kept-row routers; returns them (the optimizer's only parameters)."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, KeptTopKRouter):
            m.weight.requires_grad_(True)
            params.append(m.weight)
    return params
