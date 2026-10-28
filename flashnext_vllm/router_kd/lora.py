"""LoRA for the Flash-Next SFT step (ARC-2, 2026-10-25): adapters on frozen BF16 projections, fp32 masters, merge + export.

Targets (``DEFAULT_TARGETS``): QSA attention ``self_attn.{q,k,v,o}_proj`` and GatedDeltaNet ``linear_attn.{in_proj_qkv,in_proj_z,out_proj}``;
routed experts (W4) are never touched.  ``y = base(x) + scale * (x A^T) B^T`` with ``A`` [r, in] (Kaiming-uniform), ``B`` [out, r] = 0 and
``scale = alpha / r``, so a fresh adapter reproduces the base model exactly.  A and B are fp32 masters; the forward casts them to the activation
dtype.

Serving (our stack requantises the dense projections to INT8 after pruning, so the adapter cannot be applied at load as ARC-3 does on BF16):
:func:`merged_tensors` returns ``W + scale * B A`` (fp32 math, cast to the checkpoint dtype) under the checkpoint tensor names;
``arc2vllm/apply_dense_overlay.py`` writes them into the pruned checkpoint (fails unless every overlay name replaces an existing tensor of the
same shape and dtype), then the usual ``requant_dense.py`` quantises the merged weights.  :func:`int8_roundtrip` emulates that quantisation
(sym int8, groups of 128 inputs, scale = 2 max|w| / 255) for the merged-BF16 vs merged-INT8 check.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

DEFAULT_TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
FORMAT = "arc2-fnx-lora-v1"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):  # modules that read .weight (shape/dtype/device) see the base weight
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        return y + (x @ self.lora_A.to(x.dtype).t() @ self.lora_B.to(x.dtype).t()) * self.scale

    def delta(self) -> torch.Tensor:
        return (self.lora_B.float() @ self.lora_A.float()) * self.scale


def apply(model: nn.Module, *, r: int = 32, alpha: float = 64.0, targets: Iterable[str] = DEFAULT_TARGETS) -> dict[str, LoRALinear]:
    """Wrap every nn.Linear whose qualified name ends with a target; freeze everything else.  Fails if a target matches nothing."""
    targets = tuple(targets)
    for p in model.parameters():
        p.requires_grad_(False)
    found: dict[str, LoRALinear] = {}
    hits = {t: 0 for t in targets}
    for name, mod in list(model.named_modules()):
        for t in targets:
            if name.endswith(t) and isinstance(mod, nn.Linear):
                parent, _, attr = name.rpartition(".")
                wrapped = LoRALinear(mod, r, alpha)
                setattr(model.get_submodule(parent), attr, wrapped)
                found[name] = wrapped
                hits[t] += 1
    missing = [t for t, n in hits.items() if n == 0]
    if missing:
        raise ValueError(f"LoRA targets matched no nn.Linear: {missing}")
    return found


def parameters(adapters: dict[str, LoRALinear]) -> list[nn.Parameter]:
    return [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]


def save_adapter(adapters: dict[str, LoRALinear], out_dir: Path, meta: dict) -> None:
    from scripts.router_kd import checkpoint as ck  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    t = {}
    for name, m in adapters.items():
        t[f"{name}.lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        t[f"{name}.lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    ck.write_safetensors(out_dir / "adapter.safetensors", t)
    first = next(iter(adapters.values()))
    (out_dir / "adapter.json").write_text(json.dumps({"format": FORMAT, "r": first.r, "alpha": first.alpha, "modules": sorted(adapters),
                                                      **meta}, indent=1) + "\n")


def load_adapter(adapters: dict[str, LoRALinear], path: Path) -> None:
    from scripts.router_kd import checkpoint as ck  # noqa: PLC0415

    f = ck.SafetensorsFile(path)
    names = set(f.names())
    want = {f"{n}.lora_{x}" for n in adapters for x in "AB"}
    if names != want:
        raise ValueError(f"adapter file names differ: {len(names ^ want)} mismatches, e.g. {sorted(names ^ want)[:3]}")
    with torch.no_grad():
        for n, m in adapters.items():
            m.lora_A.copy_(f.get(f"{n}.lora_A").float())
            m.lora_B.copy_(f.get(f"{n}.lora_B").float())


def _merged(m: LoRALinear) -> torch.Tensor:
    with torch.no_grad():
        w = m.base.weight
        return (w.float() + m.delta().to(w.device)).to(w.dtype).cpu().contiguous()


def merged_tensors(adapters: dict[str, LoRALinear], lazy: bool = False) -> dict:
    """{checkpoint name: merged weight in the base dtype}.  Module names are the HF names, so ``<module>.weight`` is the checkpoint name.
    ``lazy=True``: {name: (shape, dtype, fn)} for checkpoint.write_safetensors, which merges one tensor at a time."""
    if lazy:
        return {f"{name}.weight": (tuple(m.base.weight.shape), m.base.weight.dtype, lambda m=m: _merged(m)) for name, m in adapters.items()}
    return {f"{name}.weight": _merged(m) for name, m in adapters.items()}


def int8_roundtrip(w: torch.Tensor, group: int = 128) -> torch.Tensor:
    """requant_dense.py's sym int8 (no clip search): per output row and group of ``group`` inputs, scale = 2 max|w| / 255,
    q = clamp(round(w / scale) + 128, 0, 255); returns (q - 128) * scale in w's dtype."""
    out_f, in_f = w.shape
    group = min(group, in_f)  # tiny test models; every served target has in_features divisible by 128
    if in_f % group:
        raise ValueError(f"in_features {in_f} not divisible by group {group}")
    g = w.float().reshape(out_f, in_f // group, group)
    scale = (2 * g.abs().amax(-1, keepdim=True) / 255).clamp_min(1e-12)
    q = (torch.round(g / scale) + 128).clamp(0, 255)
    return ((q - 128) * scale).reshape(out_f, in_f).to(w.dtype)


class Swap:
    """Context: replace each adapted module's base weight with ``fn(merged or base weight)`` and disable the adapter; restores on exit.
    ``merged=True`` uses W + delta (the merged model), False the base W.  Used for the merged-BF16 vs merged-INT8 vs base comparison."""

    def __init__(self, adapters: dict[str, LoRALinear], *, merged: bool, fn=None):
        self.adapters, self.merged, self.fn = adapters, merged, fn or (lambda w: w)
        self.saved: dict[str, tuple] = {}

    def __enter__(self):
        # swap the Parameter object, never write into it: on CPU the loaded base weights are read-only memmap views
        with torch.no_grad():
            for n, m in self.adapters.items():
                w = m.base.weight
                self.saved[n] = (w, m.scale)
                new = (w.float() + m.delta().to(w.device)).to(w.dtype) if self.merged else w.detach().clone()
                m.base.weight = nn.Parameter(self.fn(new), requires_grad=False)
                m.scale = 0.0
        return self

    def __exit__(self, *exc):
        for n, m in self.adapters.items():
            w0, s = self.saved[n]
            m.base.weight = w0
            m.scale = s
        return False
