"""Load diagnostics for requantized checkpoints (ARC2_FNX_LOAD_DIAG=1).

1. Logs the quant method INC resolves for every dense projection of layers 0-3 (GDN and QSA) and their
   hyper-connections, with the parameter names the layer registered.
2. Wraps the module-level `load_weights` of the vLLM linear classes: a checkpoint tensor whose name is not a
   parameter of the layer raises a RuntimeError naming the layer, tensor, shard and registered parameters (stock
   vLLM falls back to the module itself and dies with "'MergedColumnParallelLinear' object has no attribute
   'data'", which names neither).
"""
from __future__ import annotations

import logging
import os
import re

import torch

log = logging.getLogger("arc2_fnx_plugins")
WATCH = re.compile(r"layers\.[0-3]\.(linear_attn|self_attn|attn_hyper_connection|mlp_hyper_connection)\.")


def _rank() -> int:
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    except ValueError:
        return 0


def install() -> None:
    from vllm.model_executor.layers import linear as L
    from vllm.model_executor.layers.quantization.inc import inc as inc_mod

    orig_gqm = inc_mod.INCConfig.get_quant_method

    def get_quant_method(self, layer, prefix: str):
        method = orig_gqm(self, layer, prefix)
        if prefix and WATCH.search(prefix):
            inner = getattr(getattr(method, "scheme", None), "linear_method", None)
            log.warning("fnx-diag quant %s [%s] -> %s%s", prefix, type(layer).__name__, type(method).__name__,
                        f"/{type(inner).__name__}" if inner is not None else "")
        return method

    inc_mod.INCConfig.get_quant_method = get_quant_method

    def wrap(cls):
        orig = cls.__dict__.get("load_weights")
        if orig is None:
            return

        def load_weights(self, weights):
            def checked():
                for name, w in weights:
                    owner_name, _, leaf = name.rpartition(".")
                    try:
                        attr = getattr(self.get_submodule(owner_name) if owner_name else self, leaf, None)
                    except AttributeError:
                        attr = None
                    # stock load_weights falls back to the module itself when the name is not an attribute
                    if (attr is None and leaf != "bias") or isinstance(attr, torch.nn.Module):
                        params = [n for n, _ in self.named_parameters(recurse=False)]
                        raise RuntimeError(
                            f"fnx-diag: {getattr(self, 'prefix', '?')} [{type(self).__name__}, quant "
                            f"{type(getattr(self, 'quant_method', None)).__name__}] got checkpoint tensor {name!r} "
                            f"{tuple(w.shape)} {w.dtype} shard={getattr(w, 'shard_id', None)}; registered params: "
                            f"{params}")
                    yield name, w

            return orig(self, checked())

        cls.load_weights = load_weights

    for cls in (L.LinearBase, L.ReplicatedLinear, L.ColumnParallelLinear, L.MergedColumnParallelLinear,
                L.QKVParallelLinear, L.RowParallelLinear):
        wrap(cls)
    if _rank() == 0:
        log.warning("arc2_fnx_plugins: load diagnostics on (pid %d)", os.getpid())
