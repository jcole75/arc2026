"""Quantized hyper-connection up projections for Qwen4Exp on stock vLLM 0.30 (ARC2_FNX_QUANT_HC=1).

Every rank holds a full copy of the HC mixers (ReplicatedLinear, built with quant_config=None): 1.28 GB read per GPU
per decode step. With this plugin each GatedResidual's input_mix_weight_up [10240 x 320] is built with the model's
quant config, so a checkpoint from `requant_dense.py --modules ...,hc_up` (INT8/INT4, group 64) serves it through
GPTQ Marlin. The merged down+inject projection (336 rows, not a Marlin width) stays BF16.
"""
from __future__ import annotations

import os

_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc_mod

    stock_init = hc_mod.GatedResidual.__init__

    def __init__(self, config, use_combine: bool = True, prefix: str = "") -> None:
        stock_init(self, config, use_combine=use_combine, prefix=prefix)
        quant_config = get_current_vllm_config().quant_config
        if quant_config is None:
            return
        up_prefix = f"{prefix}.input_mix_weight_up" if prefix else "input_mix_weight_up"
        self.input_mix_weight_up = ReplicatedLinear(
            self.lora_rank, self.hyper_hidden_size, bias=False, params_dtype=config.params_dtype,
            quant_config=quant_config, prefix=up_prefix, return_bias=False)
        if os.environ.get("ARC2_FNX_QUANT_HC_DOWN") == "1" and use_combine:
            # the merged down + inject projection (requant_dense --modules ...,hc_down); pad rows stay zero
            from vllm.model_executor.layers.linear import MergedColumnParallelLinear

            name = "input_mix_weight_down_block_inject"
            sizes = [self.lora_rank, self.hc_count] + ([self.pad_size] if self.pad_size else [])
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size, sizes, bias=False, params_dtype=config.params_dtype, quant_config=quant_config,
                prefix=f"{prefix}.{name}" if prefix else name, return_bias=False, disable_tp=True)
            for p in self.input_mix_weight_down_block_inject.parameters():
                p.data.zero_()  # the pad shard is never loaded: zero scales give 0 there, not garbage

    hc_mod.GatedResidual.__init__ = __init__
    if os.environ.get("ARC2_FNX_QUANT_HC_DOWN") == "1":
        map_quantized_hc_down()
    _INSTALLED = True


def map_quantized_hc_down() -> None:
    """Qwen4Exp's loader merges input_mix_weight_down + block_inject_weight into input_mix_weight_down_block_inject
    through substring maps that name only `.weight` (model.py _EXTRA_WEIGHTS_MAPPER, copied into each class's
    hf_to_vllm_mapper at import); a GPTQ checkpoint has .qweight/.scales/.qzeros, which then match no module
    (arc2fnx-acc-t30-k340-int8-hcd-1022). Add those names to every mapper that has the `.weight` entry."""
    import inspect

    from vllm.models.qwen4_exp.nvidia import model as m

    key = "hyper_connection.input_mix_weight_down.weight"
    mappers = [getattr(m, "_EXTRA_WEIGHTS_MAPPER", None)]
    mappers += [getattr(c, "hf_to_vllm_mapper", None) for _, c in inspect.getmembers(m, inspect.isclass)]
    n = 0
    for mp in mappers:
        stacked = getattr(mp, "orig_to_new_stacked", None)
        if isinstance(stacked, dict) and key in stacked:
            for part, shard in (("input_mix_weight_down", 0), ("block_inject_weight", 1)):
                for suffix in ("qweight", "scales", "qzeros"):
                    stacked[f"hyper_connection.{part}.{suffix}"] = (
                        f"hyper_connection.input_mix_weight_down_block_inject.{suffix}", shard)
            n += 1
    if not n:
        raise RuntimeError("ARC2_FNX_QUANT_HC_DOWN: no Qwen4Exp weights mapper with the HC down entry")
