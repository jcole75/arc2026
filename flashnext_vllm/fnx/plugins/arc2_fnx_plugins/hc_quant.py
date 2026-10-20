"""Quantized hyper-connection up projections for Qwen4Exp on stock vLLM 0.30 (ARC2_FNX_QUANT_HC=1).

Every rank holds a full copy of the HC mixers (ReplicatedLinear, built with quant_config=None): 1.28 GB read per GPU
per decode step. With this plugin each GatedResidual's input_mix_weight_up [10240 x 320] is built with the model's
quant config, so a checkpoint from `requant_dense.py --modules ...,hc_up` (INT8/INT4, group 64) serves it through
GPTQ Marlin. The merged down+inject projection (336 rows, not a Marlin width) stays BF16.
"""
from __future__ import annotations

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

    hc_mod.GatedResidual.__init__ = __init__
    _INSTALLED = True
