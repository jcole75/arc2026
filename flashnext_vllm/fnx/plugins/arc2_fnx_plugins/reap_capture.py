"""REAP calibration capture for MoE layers on stock vLLM 0.30 (Qwen4Exp / Flash-Next; dots3-note-prev from 10-26) (ARC2_FNX_REAP_CAPTURE=<dir>), 2026-10-22.

REAP ranks routed experts by S_e = mean over tokens routed to e of gate_e(x) * ||E_e(x)||, which needs each routed
expert's own output; the fused MoE never materialises those. So this records, for a fixed token subsample, everything
needed to recompute them offline (reap_score.py) from the dequantised checkpoint experts:
  x    the MoE block input (bf16, [m, hidden])           ids  the router's top-k expert ids (int16, [m, k])
  y    the MoE block output, routed + shared (bf16)      w    the renormalised top-k weights (fp16, [m, k])
y lets reap_score.py check its dequantised recomputation against what the server actually computed.

Sampling: the same rows in every layer of a forward. At layer 0 a running token counter picks rows with
(counter + i) % ARC2_FNX_REAP_STRIDE == 0 (default 16) among the forward's real tokens; capture stops after
ARC2_FNX_REAP_MAX rows (default 60000) per layer. Profiling / dummy forwards (no attention metadata) are skipped.
Files: <dir>/L{layer:02d}_s{session}_c{chunk:04d}.pt (a restarted server writes a new session; nothing is overwritten) every ARC2_FNX_REAP_CHUNK rows (default 4096), plus <dir>/progress.json.
TP rank 0 only (router inputs and MoE outputs are replicated across TP ranks). Run the server with --enforce-eager.
Observation only: nothing the model computes is changed.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("arc2_fnx_plugins")
_INSTALLED = False
_S: dict = {}


def _actual_tokens():
    from .routing_capture import _actual_tokens as at

    return at()


def install(path: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    import importlib

    import torch
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    # (decoder layer class, MoE block class) per supported model; the router hook (BaseRouter._select_experts, a template method that
    # every router subclass inherits) is model-agnostic.  dots3-note-prev (10-26): Dots3NoteMoE = DeepseekV2MoE routed experts + an
    # ungated shared expert; its forward returns routed + shared, which is what reap_score.py reconstructs.
    targets = []
    for mod_name, layer_cls, moe_cls in (("vllm.models.qwen4_exp.nvidia.model", "Qwen4ExpDecoderLayer", "Qwen4ExpSparseMoeBlock"),
                                         ("vllm.models.dots3_note.nvidia.model", "Dots3NoteDecoderLayer", "Dots3NoteMoE")):
        try:
            mm = importlib.import_module(mod_name)
            targets.append((mm, getattr(mm, layer_cls), getattr(mm, moe_cls)))
        except (ImportError, AttributeError):
            continue
    if not targets:
        raise ImportError("reap_capture: no supported MoE model class found")

    Path(path).mkdir(parents=True, exist_ok=True)
    _S.update(dir=path, stride=int(os.environ.get("ARC2_FNX_REAP_STRIDE", "16")),
              max=int(os.environ.get("ARC2_FNX_REAP_MAX", "60000")), chunk=int(os.environ.get("ARC2_FNX_REAP_CHUNK", "4096")),
              counter=0, session=f"{int(__import__('time').time())}_{os.getpid()}", sel=None, cur=None, pending={}, buf={}, rows={}, nchunk={}, first=None)

    def flush(layer, force=False):
        b = _S["buf"].get(layer)
        if not b or not b["x"] or (not force and sum(t.shape[0] for t in b["x"]) < _S["chunk"]):
            return
        k = _S["nchunk"].get(layer, 0)
        torch.save({key: torch.cat(v) for key, v in b.items()},
                   os.path.join(_S["dir"], f"L{layer:02d}_s{_S['session']}_c{k:04d}.pt"))
        _S["nchunk"][layer] = k + 1
        _S["buf"][layer] = {"x": [], "y": [], "ids": [], "w": []}
        if layer == _S["first"]:
            with open(os.path.join(_S["dir"], "progress.json"), "w") as fh:
                json.dump({"rows": _S["rows"], "tokens_seen": _S["counter"], "stride": _S["stride"]}, fh)

    def pre_hook(module, args):
        L = module._arc2_reap_layer
        if _S["first"] is None or L < _S["first"]:
            _S["first"] = L
        if L == _S["first"]:
            n = _actual_tokens()
            _S["sel"] = None
            if n is not None and _S["rows"].get(L, 0) < _S["max"]:
                c0 = _S["counter"]; _S["counter"] += n
                off = (-c0) % _S["stride"]
                if off < n:
                    _S["sel"] = torch.arange(off, n, _S["stride"], device=args[0].device)
        _S["cur"] = L

    def fwd_hook(module, args, output):
        L = module._arc2_reap_layer
        sel = _S["sel"]
        _S["cur"] = None
        r = _S["pending"].pop(L, None)
        if sel is None or r is None or _S["rows"].get(L, 0) >= _S["max"]:
            return
        x, y = args[0], output[0] if isinstance(output, tuple) else output
        b = _S["buf"].setdefault(L, {"x": [], "y": [], "ids": [], "w": []})
        b["x"].append(x.index_select(0, sel).to(torch.bfloat16).cpu())
        b["y"].append(y.index_select(0, sel).to(torch.bfloat16).cpu())
        b["ids"].append(r[0].index_select(0, sel).to(torch.int16).cpu())
        b["w"].append(r[1].index_select(0, sel).to(torch.float16).cpu())
        _S["rows"][L] = _S["rows"].get(L, 0) + sel.numel()
        flush(L, force=_S["rows"][L] >= _S["max"])

    stock = BaseRouter._select_experts

    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        topk_weights, topk_ids = stock(self, hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)
        L = _S["cur"]
        if L is not None and _S["sel"] is not None and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            _S["pending"][L] = (topk_ids, topk_weights)
        return topk_weights, topk_ids

    BaseRouter._select_experts = _select_experts

    def patch(layer_cls, moe_cls):
        orig_init = layer_cls.__init__

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            from vllm.distributed import get_tensor_model_parallel_rank

            if get_tensor_model_parallel_rank() != 0 or not isinstance(getattr(self, "mlp", None), moe_cls):
                return
            self.mlp._arc2_reap_layer = self.layer_idx
            self.mlp.register_forward_pre_hook(pre_hook)
            self.mlp.register_forward_hook(fwd_hook)

        layer_cls.__init__ = __init__

    for _, layer_cls, moe_cls in targets:
        patch(layer_cls, moe_cls)
    import atexit

    atexit.register(lambda: [flush(L, force=True) for L in list(_S["buf"])])
    _S["flush_all"] = lambda: [flush(L, force=True) for L in list(_S["buf"])]
    _INSTALLED = True
    log.warning("arc2_fnx_plugins: REAP capture to %s (stride %d, max %d rows/layer, pid %d)", path, _S["stride"], _S["max"], os.getpid())
