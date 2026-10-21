"""Needs torch (CPU is fine), not vLLM. Stub-module test of per_layer_experts and routing_capture (no GPU / Linux needed)."""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for n in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia", "vllm.model_executor",
          "vllm.model_executor.models", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
          "vllm.model_executor.layers.fused_moe.router"):
    mod(n)


def extract_layer_index(name):
    ints = [int(x) for x in name.split(".") if x.isdigit()]
    assert len(ints) == 1
    return ints[0]


mod("vllm.model_executor.models.utils", extract_layer_index=extract_layer_index)
mod("vllm.distributed", get_ep_group=lambda: types.SimpleNamespace(device_group=types.SimpleNamespace(size=lambda: 4)))


class Block:
    def __init__(self, vllm_config, prefix=""):
        self.n = vllm_config.model_config.hf_text_config.num_experts


model_mod = mod("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpSparseMoeBlock=Block)


class BaseRouter:
    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        w, i = torch.topk(torch.softmax(router_logits, -1), 2, -1)
        return w / w.sum(-1, keepdim=True), i


class MoERunner:
    def __init__(self, layer_name, router):
        self.layer_name, self.router = layer_name, router


mod("vllm.model_executor.layers.fused_moe.router.base_router", BaseRouter=BaseRouter)
FWD = {"md": None}
mod("vllm.forward_context", is_forward_context_available=lambda: True,
    get_forward_context=lambda: types.SimpleNamespace(attn_metadata=FWD["md"]))
mod("vllm.model_executor.layers.fused_moe.layer", MoERunner=MoERunner)

import arc2_fnx_plugins  # noqa: E402

td = tempfile.mkdtemp()
os.environ.update(ARC2_FNX_PER_LAYER_EXPERTS="1", ARC2_FNX_ROUTING_CAPTURE=td, ARC2_FNX_ROUTING_EVERY="2",
                  ARC2_FNX_ROUTING_SPLIT="usage")
arc2_fnx_plugins.register()

tc = types.SimpleNamespace(num_experts=12, num_experts_per_layer=[8, 4, 12], mtp_num_experts=16)
cfg = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_text_config=tc),
                            parallel_config=types.SimpleNamespace(enable_expert_parallel=True))
B = model_mod.Qwen4ExpSparseMoeBlock
assert [B(cfg, f"language_model.model.layers.{l}.mlp").n for l in range(3)] == [8, 4, 12]
assert B(cfg, "mtp.layers.3.mlp").n == 16 and tc.num_experts == 12, "MTP uses mtp_num_experts; config restored"
tc.num_experts_per_layer = [8, 6, 12]
try:
    B(cfg, "language_model.model.layers.1.mlp")
except ValueError as exc:
    assert "EP size 4" in str(exc)
else:
    raise AssertionError("K not divisible by EP accepted")
del tc.num_experts_per_layer
assert B(cfg, "language_model.model.layers.1.mlp").n == 12, "no per-layer list: stock behaviour"

routers = [BaseRouter() for _ in range(3)]
runners = [MoERunner(f"language_model.model.layers.{l}.mlp.experts", routers[l]) for l in range(2)]
runners.append(MoERunner("mtp.layers.48.mlp.experts", routers[2]))
torch.manual_seed(0)


def step(rows=5, actual=4):
    FWD["md"] = {"a": types.SimpleNamespace(num_actual_tokens=actual), "b": types.SimpleNamespace(num_actual_tokens=actual)}
    for r in routers:
        r._select_experts(None, torch.randn(rows, 6))


FWD["md"] = None  # profiling / dummy forward: skipped
for r in routers:
    r._select_experts(None, torch.randn(5, 6))
for _ in range(4):
    step()  # 5 rows, 4 real tokens (one padding row)
snap = json.load(open(os.path.join(td, "routing_usage_rank0.json")))
assert snap["format"] == "arc2-routing-v1" and set(snap["mass"]) == {"0", "1"}, "MTP router not captured"
assert snap["tokens"]["0"] == 16 and sum(snap["counts"]["0"]) == 32 and abs(sum(snap["mass"]["0"]) - 16) < 1e-4
# split switch via split.txt: the old split is written out, counters restart
open(os.path.join(td, "split.txt"), "w").write("heldout")
step()
open(os.path.join(td, "split.txt"), "w").write("end")
os.utime(os.path.join(td, "split.txt"), ns=(1, 2))  # force a new mtime even on coarse clocks
step()
held = json.load(open(os.path.join(td, "routing_heldout_rank0.json")))
assert held["split"] == "heldout" and held["tokens"]["0"] == 4, held["tokens"]
print("STUB PLUGIN TEST 2 OK")
