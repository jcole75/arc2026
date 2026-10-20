"""Stub-module test of arc2_fnx_plugins.dp_tp_moe (no vLLM, no torch, no GPU).

Fakes the three vLLM pieces the plugin touches, with stock vLLM 0.30's logic:
  ParallelConfig.use_sequence_parallel_moe  (allgather_reducescatter + EP + TP > 1 + DP > 1)
  Qwen3NextSparseMoeBlock.__init__          (reads the flag into is_sequence_parallel)
  Qwen4ExpSparseMoeBlock / Qwen4ExpDecoderLayer (raise NotImplementedError on the flag, as model.py:166 / :191)
Each case runs in a fresh interpreter (the plugin patches classes once per process).
Usage: python test_dp_tp_moe_stub.py [plugins_dir]
"""
import subprocess
import sys
from pathlib import Path

PLUGINS = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2] / "fnx" / "plugins")

CASE = r'''
import os, sys, types
sys.path.insert(0, PLUGINS)

def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m

for n in ("vllm", "vllm.config", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia",
          "vllm.model_executor", "vllm.model_executor.models"):
    mod(n)


class ParallelConfig:
    def __init__(self, dp, tp, ep=True, backend="allgather_reducescatter"):
        self.data_parallel_size, self.tensor_parallel_size = dp, tp
        self.enable_expert_parallel, self.all2all_backend = ep, backend

    @property
    def use_sequence_parallel_moe(self) -> bool:
        """stock"""
        return (self.all2all_backend in ("allgather_reducescatter", "deepep_high_throughput")
                and self.enable_expert_parallel and self.tensor_parallel_size > 1 and self.data_parallel_size > 1)

    @property
    def use_all2all(self) -> bool:
        return self.data_parallel_size > 1 or self.use_sequence_parallel_moe


mod("vllm.config.parallel", ParallelConfig=ParallelConfig)


class Qwen3NextSparseMoeBlock:
    def __init__(self, vllm_config, prefix=""):
        self.is_sequence_parallel = vllm_config.parallel_config.use_sequence_parallel_moe
        self.n_experts = vllm_config.model_config.hf_text_config.num_experts


mod("vllm.model_executor.models.qwen3_next", Qwen3NextSparseMoeBlock=Qwen3NextSparseMoeBlock)
mod("vllm.model_executor.models.utils", extract_layer_index=lambda p: int([x for x in p.split(".") if x.isdigit()][0]))
mod("vllm.distributed", get_ep_group=lambda: types.SimpleNamespace(device_group=types.SimpleNamespace(size=lambda: 4)))


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    def __init__(self, vllm_config, prefix=""):
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError("Qwen4Exp HC does not support sequence-parallel MoE")
        super().__init__(vllm_config=vllm_config, prefix=prefix)


model_mod = mod("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpSparseMoeBlock=Qwen4ExpSparseMoeBlock)


class Qwen4ExpDecoderLayer:
    def __init__(self, vllm_config, layer_type, prefix=""):
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError("Qwen4Exp HC does not support sequence-parallel MoE")
        self.mlp = model_mod.Qwen4ExpSparseMoeBlock(vllm_config=vllm_config, prefix=prefix + ".mlp")


model_mod.Qwen4ExpDecoderLayer = Qwen4ExpDecoderLayer


def cfg(dp, tp, per_layer=None):
    text = types.SimpleNamespace(num_experts=384, num_experts_per_layer=per_layer)
    return types.SimpleNamespace(parallel_config=ParallelConfig(dp, tp), model_config=types.SimpleNamespace(hf_text_config=text))


import arc2_fnx_plugins
from arc2_fnx_plugins import dp_tp_moe, per_layer_experts

if ORDER == "per_layer_first":
    per_layer_experts.install()
if MODE:
    os.environ["ARC2_FNX_DPTP_MOE"] = MODE
    dp_tp_moe.register()
    dp_tp_moe.register()  # idempotent (the package __init__ may register it as well)
if ORDER == "per_layer_last":
    per_layer_experts.install()

dp2tp2, tp4, dp4 = cfg(2, 2), cfg(1, 4), cfg(4, 1)
assert not tp4.parallel_config.use_sequence_parallel_moe and not dp4.parallel_config.use_sequence_parallel_moe
if not MODE:
    try:
        Qwen4ExpDecoderLayer(dp2tp2, "full_attention", prefix="model.layers.3")
    except NotImplementedError:
        print("CASE OK stock refuses")
        raise SystemExit(0)
    raise AssertionError("stock stub should refuse DP2 x TP2 + EP")

layer = Qwen4ExpDecoderLayer(dp2tp2, "full_attention", prefix="model.layers.3")
want = MODE == "sp"
assert layer.mlp.is_sequence_parallel is want, (MODE, layer.mlp.is_sequence_parallel)
assert dp2tp2.parallel_config.use_sequence_parallel_moe is want  # runtime readers (forward context, FusedMoE config)
assert dp2tp2.parallel_config.use_all2all
assert dp_tp_moe._STATE["hide"] == 0
# a guard that raises mid-construction must not leave the flag hidden
class Boom(Exception):
    pass
def boom(self, *a, **k):
    raise Boom()
if MODE == "sp":
    saved = Qwen3NextSparseMoeBlock.__init__
    Qwen3NextSparseMoeBlock.__init__ = dp_tp_moe._revealing(boom)
    try:
        Qwen4ExpDecoderLayer(dp2tp2, "full_attention", prefix="model.layers.4")
    except Boom:
        pass
    Qwen3NextSparseMoeBlock.__init__ = saved
    assert dp_tp_moe._STATE["hide"] == 0 and dp2tp2.parallel_config.use_sequence_parallel_moe
# per-layer expert counts still apply through the patched constructors
uneven = cfg(2, 2, per_layer=[8] * 3 + [12] + [8] * 44)
layer = Qwen4ExpDecoderLayer(uneven, "full_attention", prefix="model.layers.3")
if ORDER != "none":
    assert layer.mlp.n_experts == 12, layer.mlp.n_experts
    assert uneven.model_config.hf_text_config.num_experts == 384
assert layer.mlp.is_sequence_parallel is want
try:
    dp_tp_moe.install("dp" if MODE == "sp" else "sp")
    raise AssertionError("mode switch must be refused")
except RuntimeError:
    pass
print("CASE OK", MODE, ORDER)
'''


def run(mode, order):
    code = f"PLUGINS = {PLUGINS!r}\nMODE = {mode!r}\nORDER = {order!r}\n" + CASE
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if r.returncode or "CASE OK" not in out:
        raise SystemExit(f"FAILED mode={mode} order={order}:\n{out}")
    print(next(l for l in out.splitlines() if l.startswith("CASE OK")))


def bad_mode():
    code = (f"import sys, types\nsys.path.insert(0, {PLUGINS!r})\nfrom arc2_fnx_plugins import dp_tp_moe\n"
            "try:\n    dp_tp_moe.install('tp')\nexcept ValueError:\n    print('CASE OK bad mode')\n")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert "CASE OK" in r.stdout, r.stdout + r.stderr
    print(r.stdout.strip())


if __name__ == "__main__":
    run("", "none")
    for mode in ("sp", "dp"):
        for order in ("none", "per_layer_first", "per_layer_last"):
            run(mode, order)
    bad_mode()
    print("STUB DP_TP_MOE TEST OK")
