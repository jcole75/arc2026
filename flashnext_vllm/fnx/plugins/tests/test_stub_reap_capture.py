"""Needs torch (CPU is fine), not vLLM. Stub-module test of reap_capture: same sampled rows in every layer, inputs /
outputs / top-k aligned per row, padding rows excluded, chunk files written and loadable."""
import glob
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
          "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe", "vllm.model_executor.layers.fused_moe.router"):
    mod(n)
mod("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0)
FWD = {"n": None}
mod("vllm.forward_context", is_forward_context_available=lambda: True,
    get_forward_context=lambda: types.SimpleNamespace(
        attn_metadata=None if FWD["n"] is None else {"a": types.SimpleNamespace(num_actual_tokens=FWD["n"])}))


class BaseRouter:
    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        w, i = torch.topk(torch.softmax(router_logits, -1), 3, -1)
        return w / w.sum(-1, keepdim=True), i


mod("vllm.model_executor.layers.fused_moe.router.base_router", BaseRouter=BaseRouter)
E, H = 8, 6


class Block(torch.nn.Module):  # stands in for Qwen4ExpSparseMoeBlock: router + a fake expert mix
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.r = torch.randn(H, E, generator=g)
        self.router = BaseRouter()

    def forward(self, x):
        w, i = self.router._select_experts(x, x @ self.r)
        return x * 2 + w.sum(-1, keepdim=True) + i.float().mean(-1, keepdim=True)  # depends on the routing


class Layer:
    def __init__(self, idx):
        self.layer_idx = idx
        self.mlp = Block(idx)


mod("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpDecoderLayer=Layer, Qwen4ExpSparseMoeBlock=Block)

d = tempfile.mkdtemp()
os.environ.update(ARC2_FNX_REAP_STRIDE="3", ARC2_FNX_REAP_MAX="1000", ARC2_FNX_REAP_CHUNK="10")
from arc2_fnx_plugins import reap_capture as rc  # noqa: E402

rc.install(d)
layers = [Layer(0), Layer(1)]
torch.manual_seed(0)
inputs = []
FWD["n"] = None
_ = [l.mlp(torch.randn(5, H)) for l in layers]          # profiling forward: skipped
for step in range(6):
    n = 7 + step
    x = torch.randn(n + 2, H)                            # 2 padding rows past num_actual_tokens
    FWD["n"] = n
    h = x
    for l in layers:
        h = l.mlp(h)
    inputs.append(x[:n])
rc._S["flush_all"]()
files = sorted(glob.glob(os.path.join(d, "L*_*.pt")))
assert files, "no chunk files"
by_layer = {}
for f in files:
    L = int(os.path.basename(f)[1:3])
    c = torch.load(f)
    for k in ("x", "y", "ids", "w"):
        by_layer.setdefault(L, {}).setdefault(k, []).append(c[k])
cat = {L: {k: torch.cat(v) for k, v in dd.items()} for L, dd in by_layer.items()}
allx = torch.cat(inputs)
total = allx.shape[0]
expect_rows = torch.arange(0, total, 3)
assert cat[0]["x"].shape[0] == len(expect_rows), (cat[0]["x"].shape, len(expect_rows))
assert cat[1]["x"].shape[0] == len(expect_rows)
assert torch.allclose(cat[0]["x"].float(), allx[expect_rows].bfloat16().float()), "layer-0 inputs are the stride rows"
# layer-1 input is layer-0 output on the same rows; y aligns with x through the block
blk0 = layers[0].mlp
y0 = blk0(allx[expect_rows])
assert torch.allclose(cat[0]["y"].float(), y0.bfloat16().float(), atol=1e-2), "outputs aligned with inputs"
w, i = blk0.router._select_experts(allx[expect_rows], allx[expect_rows] @ blk0.r)
assert torch.equal(cat[0]["ids"].long(), i), "top-k ids aligned"
assert torch.allclose(cat[0]["w"].float(), w.half().float()), "top-k weights aligned"
assert torch.allclose(cat[1]["x"].float(), y0.bfloat16().float(), atol=1e-2), "same rows sampled in layer 1"
print("reap_capture stub test OK:", len(files), "chunk files,", cat[0]["x"].shape[0], "rows per layer")
