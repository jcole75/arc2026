"""Per-layer row fingerprints for every forward step (ARC2_FNX_LAYER_DUMP=<dir>), to find where a corrupted row first
diverges from the same row computed in a different batch.

TP rank 0 only. Per step, one `step_NNNNNN.npz` in <dir> with the step's token rows and, per site, a float32 L2 norm
and a fixed random projection of each row (a direction check); the indexer's selection gets an int64 index sum and the
valid-count column instead. Sites, in forward order per layer L:
  L.gdn  GDN (linear attention) output      L.idx  QSA indexer selection     L.qsa  QSA attention output (o_proj)
  L.mlp  the layer's MoE output             L.hs   the layer's multi-stream state output
Step metadata: positions, input_ids, query_start_loc (from layer 0's kwargs). Eager mode only (each site syncs).
Observation only: values are copied, never changed.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("arc2_fnx_plugins")
_INSTALLED = False
_STATE = {"step": 0, "cur": None, "proj": {}}


def _proj_vec(width: int, device):
    import torch

    key = (width, str(device))
    if key not in _STATE["proj"]:
        g = torch.Generator().manual_seed(1234 + width)
        v = torch.randn(width, generator=g)
        _STATE["proj"][key] = (v / v.norm()).to(device)
    return _STATE["proj"][key]


def fingerprint(x):
    """[T, ...] float tensor -> (norm [T], proj [T]) float32 on CPU."""
    import torch

    f = x.detach().reshape(x.shape[0], -1).float()
    return (f.norm(dim=-1).cpu().numpy(), (f @ _proj_vec(f.shape[1], f.device)).cpu().numpy())


def selection_print(sel):
    """[T, W + 1] int32 packed selection (trailing count column) -> (index sum int64 [T], count [T])."""
    import torch

    s = sel.detach()
    idx = s[:, :-1].long()
    return (torch.where(idx >= 0, idx, torch.zeros_like(idx)).sum(dim=-1).cpu().numpy(), s[:, -1].long().cpu().numpy())


def _site(name):
    def hook(module, args, output):
        cur = _STATE["cur"]
        if cur is None:
            return
        out = output[0] if isinstance(output, tuple) else output
        if name.endswith(".idx"):
            cur[name + ".sum"], cur[name + ".cnt"] = selection_print(out)
        elif name.endswith(".layer"):
            layer = name[:-len(".layer")]
            cur[layer + ".hs.norm"], cur[layer + ".hs.proj"] = fingerprint(output[0])
            cur[layer + ".mlp.norm"], cur[layer + ".mlp.proj"] = fingerprint(output[1])
            if module.layer_idx == _STATE["last"]:
                _flush()
        else:
            cur[name + ".norm"], cur[name + ".proj"] = fingerprint(out)
    return hook


def _start_step(module, args, kwargs):
    import numpy as np

    pos = kwargs.get("positions", args[3] if len(args) > 3 else None)
    qsl, ids = kwargs.get("query_start_loc"), kwargs.get("input_ids")
    _STATE["cur"] = {"positions": pos.detach().cpu().numpy() if pos is not None else np.zeros(0),
                     "input_ids": ids.detach().cpu().numpy() if ids is not None else np.zeros(0),
                     "query_start_loc": qsl.detach().cpu().numpy() if qsl is not None else np.zeros(0)}


def _flush():
    import numpy as np

    cur, _STATE["cur"] = _STATE["cur"], None
    out = Path(_STATE["dir"]) / f"step_{_STATE['step']:06d}.npz"
    _STATE["step"] += 1
    try:
        np.savez(out, **cur)
    except OSError as exc:  # a full disk must not kill serving
        log.warning("arc2_fnx_plugins: layer dump write failed: %r", exc)


def install(path: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.models.qwen4_exp.nvidia import model as m

    Path(path).mkdir(parents=True, exist_ok=True)
    _STATE["dir"] = path
    orig_init = m.Qwen4ExpDecoderLayer.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != 0:
            return
        L = self.layer_idx
        _STATE["last"] = max(_STATE.get("last", -1), self.config.num_hidden_layers - 1)
        if L == 0:
            self.register_forward_pre_hook(_start_step, with_kwargs=True)
        if getattr(self, "linear_attn", None) is not None:
            self.linear_attn.register_forward_hook(_site(f"{L}.gdn"))
        attn = getattr(self, "self_attn", None)
        if attn is not None:
            if getattr(attn, "indexer", None) is not None:
                attn.indexer.register_forward_hook(_site(f"{L}.idx"))
            attn.register_forward_hook(_site(f"{L}.qsa"))
        self.register_forward_hook(_site(f"{L}.layer"))

    m.Qwen4ExpDecoderLayer.__init__ = __init__
    _INSTALLED = True
    log.warning("arc2_fnx_plugins: per-layer row fingerprints to %s (pid %d)", path, os.getpid())
