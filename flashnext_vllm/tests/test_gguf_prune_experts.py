"""gguf_prune_experts: kept experts' quantized bytes, router rows and bias survive exactly; counts and metadata updated."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from gguf import quants  # noqa: E402

SPEC = importlib.util.spec_from_file_location("gpe", Path(__file__).resolve().parents[1] / "arc2vllm/gguf_prune_experts.py")
gpe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpe)


def make(path, n_exp=8):
    rng = np.random.default_rng(0)
    w = gguf.GGUFWriter(path, "dots3note")
    w.add_uint32("dots3note.expert_count", n_exp)
    w.add_uint32("dots3note.expert_used_count", 2)
    w.add_array("tokenizer.ggml.tokens", ["a", "b", "c"])
    exps = rng.standard_normal((n_exp, 4, 64)).astype(np.float32)
    q = quants.quantize(exps, gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.1.ffn_gate_exps.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.1.ffn_gate_inp.weight", rng.standard_normal((n_exp, 64)).astype(np.float32))
    bias = np.arange(n_exp, dtype=np.float32)[::-1].copy()  # expert 7 has the lowest bias
    w.add_tensor("blk.1.exp_probs_b.bias", bias)
    w.add_tensor("blk.1.attn_norm.weight", rng.standard_normal(64).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return q


def test_prune_keeps_lowest_bias_experts_bytewise(tmp_path):
    src, out = tmp_path / "m.gguf", tmp_path / "p.gguf"
    q = make(src)
    gpe.main([str(src), str(out), "--keep", "3"])
    r = gguf.GGUFReader(out)
    t = {x.name: x for x in r.tensors}
    keep = [5, 6, 7]  # the three lowest exp_probs_b
    assert np.array_equal(np.asarray(t["blk.1.ffn_gate_exps.weight"].data), q[keep])
    assert list(t["blk.1.ffn_gate_exps.weight"].shape) == [64, 4, 3]
    src_r = {x.name: x for x in gguf.GGUFReader(src).tensors}
    assert np.array_equal(t["blk.1.ffn_gate_inp.weight"].data, src_r["blk.1.ffn_gate_inp.weight"].data[keep])
    assert t["blk.1.exp_probs_b.bias"].data.tolist() == [2.0, 1.0, 0.0]
    assert np.array_equal(t["blk.1.attn_norm.weight"].data, src_r["blk.1.attn_norm.weight"].data)
    assert gpe.field_value(r.fields["dots3note.expert_count"])[0] == 3
    assert gpe.field_value(r.fields["tokenizer.ggml.tokens"])[0] == ["a", "b", "c"]


def test_mask_file_and_uniformity(tmp_path):
    src, out = tmp_path / "m.gguf", tmp_path / "p.gguf"
    q = make(src)
    (tmp_path / "mask.json").write_text('{"1": [0, 2, 4, 6]}')
    gpe.main([str(src), str(out), "--mask", str(tmp_path / "mask.json")])
    t = {x.name: x for x in gguf.GGUFReader(out).tensors}
    assert np.array_equal(np.asarray(t["blk.1.ffn_gate_exps.weight"].data), q[[0, 2, 4, 6]])


def test_mask_missing_layer_falls_back_to_bias(tmp_path):
    src, out = tmp_path / "m.gguf", tmp_path / "p.gguf"
    make(src)
    (tmp_path / "mask.json").write_text('{"9": [0, 1, 2]}')  # covers no layer of this model: layer 1 is bias-ranked at K=3
    gpe.main([str(src), str(out), "--mask", str(tmp_path / "mask.json")])
    t = {x.name: x for x in gguf.GGUFReader(out).tensors}
    assert t["blk.1.exp_probs_b.bias"].data.tolist() == [2.0, 1.0, 0.0]
