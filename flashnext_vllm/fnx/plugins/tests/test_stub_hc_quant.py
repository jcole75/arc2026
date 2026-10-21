"""Needs torch (CPU is fine), not vLLM. Stub-module test of arc2_fnx_plugins.hc_quant."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for n in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia", "vllm.model_executor",
          "vllm.model_executor.layers"):
    mod(n)
QC = {"qc": object()}


class ReplicatedLinear:
    def __init__(self, in_f, out_f, bias=False, params_dtype=None, quant_config=None, prefix="", return_bias=True):
        self.in_f, self.out_f, self.quant_config, self.prefix = in_f, out_f, quant_config, prefix


class GatedResidual:
    def __init__(self, config, use_combine=True, prefix=""):
        self.lora_rank, self.hyper_hidden_size = config.hc_lowrank, config.hidden_size * config.hc_count
        self.input_mix_weight_up = ReplicatedLinear(self.lora_rank, self.hyper_hidden_size, quant_config=None,
                                                    prefix=f"{prefix}.input_mix_weight_up")


mod("vllm.config", get_current_vllm_config=lambda: types.SimpleNamespace(quant_config=QC["qc"]))
mod("vllm.model_executor.layers.linear", ReplicatedLinear=ReplicatedLinear)
hc_mod = mod("vllm.models.qwen4_exp.nvidia.hyperconnection", GatedResidual=GatedResidual)

import arc2_fnx_plugins  # noqa: E402

os.environ["ARC2_FNX_QUANT_HC"] = "1"
arc2_fnx_plugins.register()
cfg = types.SimpleNamespace(hc_lowrank=320, hidden_size=2560, hc_count=4, params_dtype=None)
g = hc_mod.GatedResidual(cfg, prefix="language_model.model.layers.3.attn_hyper_connection")
up = g.input_mix_weight_up
assert up.quant_config is QC["qc"] and (up.in_f, up.out_f) == (320, 10240)
assert up.prefix == "language_model.model.layers.3.attn_hyper_connection.input_mix_weight_up", up.prefix
QC["qc"] = None
g2 = hc_mod.GatedResidual(cfg, prefix="x")
assert g2.input_mix_weight_up.quant_config is None, "unquantized model: stock module kept"
print("STUB HC QUANT TEST OK")
