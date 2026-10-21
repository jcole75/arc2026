"""Stub-module test of arc2_fnx_plugins.layer_dump (needs torch + numpy).
Run: python fnx/plugins/tests/test_stub_layer_dump.py [PLUGINS_DIR]"""
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


RANK = {"r": 0}
for name in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia"):
    mod(name)
mod("vllm.distributed", get_tensor_model_parallel_rank=lambda: RANK["r"])


class Indexer(nn.Module):
    def forward(self, x, positions, out=None):
        t = x.shape[0]
        sel = torch.full((t, 5), -1, dtype=torch.int32)
        sel[:, 0] = positions.int()
        sel[:, -1] = 1
        return sel


class QSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.indexer = Indexer()

    def forward(self, positions, hidden_states):
        self.indexer(hidden_states, positions)
        return hidden_states * 2


class GDN(nn.Module):
    def forward(self, hidden_states):
        return hidden_states + 1


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, layer_idx, kind):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = types.SimpleNamespace(num_hidden_layers=3)
        if kind == "gdn":
            self.linear_attn = GDN()
        else:
            self.self_attn = QSA()

    def forward(self, hidden_states, prev_block_output, prev_injection, positions, *, input_ids, query_start_loc,
                ngram_context):
        a = self.linear_attn(hidden_states=hidden_states) if hasattr(self, "linear_attn") else \
            self.self_attn(positions=positions, hidden_states=hidden_states)
        return torch.cat([hidden_states, a], dim=-1), a * 0.5, None


m = mod("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpDecoderLayer=Qwen4ExpDecoderLayer)
sys.modules["vllm.models.qwen4_exp.nvidia"].model = m

out = Path(tempfile.mkdtemp()) / "dump"
os.environ["ARC2_FNX_LAYER_DUMP"] = str(out)
import arc2_fnx_plugins  # noqa: E402

arc2_fnx_plugins.register()
layers = [m.Qwen4ExpDecoderLayer(0, "gdn"), m.Qwen4ExpDecoderLayer(1, "qsa"), m.Qwen4ExpDecoderLayer(2, "gdn")]
RANK["r"] = 1
other_rank = m.Qwen4ExpDecoderLayer(0, "gdn")  # rank 1 builds hooks for nobody


def step(t, start):
    h = torch.randn(t, 8, generator=torch.Generator().manual_seed(t))
    pos = torch.arange(start, start + t)
    ids = torch.arange(t) + 100
    qsl = torch.tensor([0, t // 2, t])
    for layer in layers:
        h, mlp, _ = layer(h[:, :8], None, None, pos, input_ids=ids, query_start_loc=qsl, ngram_context=None)
    return h


step(6, 0)
step(4, 6)
other_rank(torch.zeros(2, 8), None, None, torch.arange(2), input_ids=None, query_start_loc=None, ngram_context=None)
files = sorted(out.glob("step_*.npz"))
assert [f.name for f in files] == ["step_000000.npz", "step_000001.npz"], files
z = np.load(files[0])
keys = set(z.files)
want = {"positions", "input_ids", "query_start_loc", "0.gdn.norm", "0.gdn.proj", "0.hs.norm", "0.hs.proj",
        "0.mlp.norm", "0.mlp.proj", "1.idx.sum", "1.idx.cnt", "1.qsa.norm", "1.qsa.proj", "1.hs.norm", "1.mlp.norm",
        "2.gdn.norm", "2.hs.proj"}
assert want <= keys, want - keys
assert z["0.gdn.norm"].shape == (6,) and z["0.hs.norm"].shape == (6,) and z["positions"].tolist() == list(range(6))
assert z["1.idx.sum"].tolist() == list(range(6)) and z["1.idx.cnt"].tolist() == [1] * 6
assert z["query_start_loc"].tolist() == [0, 3, 6]
z1 = np.load(files[1])
assert z1["positions"].tolist() == [6, 7, 8, 9] and z1["1.idx.sum"].tolist() == [6, 7, 8, 9]
# deterministic fingerprints: same input, same numbers
step(6, 0)
z2 = np.load(sorted(out.glob("step_*.npz"))[2])
assert np.array_equal(z2["2.hs.proj"], z["2.hs.proj"]) and np.array_equal(z2["1.qsa.norm"], z["1.qsa.norm"])
print("STUB LAYER DUMP TEST OK")
