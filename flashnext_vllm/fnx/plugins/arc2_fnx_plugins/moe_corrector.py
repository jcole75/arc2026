"""Additive MoE correctors for a pruned Flash-Next (ARC2_FNX_CORRECTOR=<corrector.safetensors>, Son 23-Oct).

arc2vllm/train_corrector.py fits, per MoE layer, a small gated MLP C(x) = (silu(x G^T) * (x U^T)) D^T that re-predicts
what the pruned experts contributed: block output = pruned block(x) + C(x). This wraps Qwen3NextSparseMoeBlock.forward
(Qwen4Exp's MoE block subclasses it): the block's output is already summed over the TP group (FusedMoE reduce_results),
so every TP rank adds the full C(x) of its own (replicated) input once, and under DP each engine corrects its own tokens.
The weights are read at block construction (current CUDA device, BF16), so they count as model weights in vLLM's memory
profile, and are plain tensors (not parameters: the checkpoint loader never sees them). Layers the file has no tensors
for are left unchanged, as is every MTP block. Plain ops, so CUDA-graph capture records them like the rest of the step.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

log = logging.getLogger("arc2_fnx_plugins")
NAME = "model.language_model.layers.{}.mlp.corrector.{}.weight"
_STATE = {"installed": False, "layers": 0}


def install(path: str) -> None:
    if _STATE["installed"]:
        return
    from safetensors import safe_open
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
    from vllm.model_executor.models.utils import extract_layer_index

    fh = safe_open(path, framework="pt", device="cpu")
    names = set(fh.keys())
    stock_init, stock_forward = Qwen3NextSparseMoeBlock.__init__, Qwen3NextSparseMoeBlock.forward

    def __init__(self, *args, prefix: str = "", **kwargs):
        stock_init(self, *args, prefix=prefix, **kwargs)
        self._arc2_corrector = None
        if not prefix or "mtp" in prefix:
            return
        try:
            layer = extract_layer_index(prefix)
        except (AssertionError, ValueError):
            return
        if NAME.format(layer, "down") not in names:
            return
        dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self._arc2_corrector = tuple(fh.get_tensor(NAME.format(layer, n)).to(dev, torch.bfloat16)
                                     for n in ("gate", "up", "down"))
        _STATE["layers"] += 1

    def forward(self, hidden_states, *args, **kwargs):
        out = stock_forward(self, hidden_states, *args, **kwargs)
        c = getattr(self, "_arc2_corrector", None)
        if c is None:
            return out
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        gate, up, down = c
        corr = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
        return out + corr.view(out.shape).to(out.dtype)

    Qwen3NextSparseMoeBlock.__init__ = __init__
    Qwen3NextSparseMoeBlock.forward = forward
    _STATE["installed"] = True
    log.warning("arc2_fnx_plugins: MoE corrector from %s (%d tensors)", path, len(names))
