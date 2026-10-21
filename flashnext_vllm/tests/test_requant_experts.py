"""Test arc2vllm/requant_experts.py (int4 -> int3 experts) on a synthetic checkpoint (needs torch + safetensors; CPU).
Run: python tests/test_requant_experts.py"""
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
sys.path.insert(0, str(ROOT / "tests"))
import requant_dense as rd  # noqa: E402
import requant_experts as rx  # noqa: E402
from test_requant_dense import write_st  # noqa: E402


def humming_pack_column(vals, bits):
    """humming's common_pack_weight (pack_weight.cuh), one 32-value group -> `bits` words."""
    out = [0] * bits
    for i in range(32):
        index = i * bits
        word, off = index // 32, index % 32
        v = vals[i] & ((1 << bits) - 1)
        out[word] |= (v << off) & 0xFFFFFFFF
        if off + bits > 32:
            out[word + 1] |= v >> (32 - off)
    return out


def main():
    torch.manual_seed(0)
    # 1. packing: matches humming's bitstream word for word, and round-trips
    q = torch.randint(0, 8, (2, 64, 5))
    packed = rx.pack_bitstream(q, 3)
    assert packed.shape == (2, 6, 5) and packed.dtype == torch.int32
    for e in range(2):
        for c in range(5):
            for grp in range(2):
                ref = humming_pack_column(q[e, grp * 32:(grp + 1) * 32, c].tolist(), 3)
                got = [int(x) & 0xFFFFFFFF for x in packed[e, grp * 3:(grp + 1) * 3, c]]
                assert got == ref, (e, c, grp, got, ref)
    assert torch.equal(rx.unpack_bitstream(packed, 3), q)
    # 2. int3 quantization: levels 0..7, scale sign puts the larger side on -4, error in the expected band
    w = torch.randn(3, 256, 64) * 0.02
    q3, s16, deq = rx.quant_int3(w, 128, clip=False)
    assert int(q3.min()) >= 0 and int(q3.max()) <= 7 and s16.shape == (3, 2, 64) and s16.dtype == torch.float16
    assert torch.equal(s16.to(torch.bfloat16).to(torch.float16), s16)  # bf16-representable
    g = w.reshape(3, 2, 128, 64)
    big_pos = g.amax(dim=2) >= (-g).amax(dim=2)
    assert torch.equal(s16 < 0, big_pos)
    rel0 = float((deq - w).norm() / w.norm())
    _, _, deq_c = rx.quant_int3(w, 128, clip=True)
    rel1 = float((deq_c - w).norm() / w.norm())
    assert rel1 <= rel0 + 1e-6 and 0.1 < rel1 < 0.3, (rel0, rel1)
    print(f"int3 rel err on gaussian weights: plain {rel0:.4f}, clip {rel1:.4f}")

    # 3. end to end: 3 layers x 3 experts, hidden 256, intermediate 128; int3 on layers 1-2 only
    hid, inter, G = 256, 128, 128
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "src", Path(td) / "out"
        src.mkdir()
        shards = {"model-00001.safetensors": {}, "model-00002.safetensors": {}}
        ref_w = {}
        for layer in range(3):
            shard = "model-00001.safetensors" if layer < 2 else "model-00002.safetensors"
            for e in range(3):
                for proj, (o, i) in (("gate_proj", (inter, hid)), ("up_proj", (inter, hid)), ("down_proj", (hid, inter))):
                    wt = torch.randn(o, i) * 0.02
                    qw, sc, qz, _ = rd.quantize(wt, 4, G, clip=False)
                    base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                    shards[shard][base + ".qweight"] = qw
                    shards[shard][base + ".scales"] = sc
                    shards[shard][base + ".qzeros"] = qz
                    ref_w[base] = rx.dequant_int4(qw[None], sc[None], G)[0]  # [in, out]
            shards[shard][f"model.language_model.layers.{layer}.mlp.gate.weight"] = torch.randn(3, hid).to(torch.bfloat16)
        wmap = {}
        for fname, tensors in shards.items():
            write_st(src / fname, tensors)
            wmap.update({n: fname for n in tensors})
        (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
        cfg = {"text_config": {"num_hidden_layers": 3},
               "quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": G, "sym": True,
                                       "packing_format": "auto_round:auto_gptq",
                                       "extra_config": {".*mlp\\.gate.*": {"bits": 16, "data_type": "float"}}}}
        (src / "config.json").write_text(json.dumps(cfg))
        (src / "quantization_config.json").write_text(json.dumps(cfg["quantization_config"]))
        (src / "tokenizer.json").write_text("{}")
        assert rx.main([str(src), str(out), "--layers", "1-2", "--clip", "--device", "cpu", "--copy-small",
                        "--chunk", "2"]) == 0
        idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        assert set(idx) == set(wmap)
        loaded = {}
        for f in set(idx.values()):
            loaded.update(load_file(str(out / f)))
        assert set(loaded) == set(wmap), set(loaded) ^ set(wmap)
        rels = []
        for base, wref in ref_w.items():
            layer = int(base.split(".")[3])
            qw, sc, qz = (loaded[base + s] for s in (".qweight", ".scales", ".qzeros"))
            if layer == 0:  # untouched: byte-identical int4
                assert torch.equal(qw, shards["model-00001.safetensors"][base + ".qweight"])
                assert idx[base + ".qweight"] == "int3-rest-model-00001.safetensors"
                continue
            k, n = wref.shape
            assert qw.shape == (k * 3 // 32, n) and sc.shape == (k // G, n) and qz.shape == (k // G, n * 3 // 32)
            assert idx[base + ".qweight"] == f"requant-int3-experts-L{layer:02d}.safetensors"
            assert bool((rx.unpack_bitstream(qz.t().contiguous(), 3) == 3).all())
            deq = (rx.unpack_bitstream(qw, 3).float() - 4) * sc.to(torch.bfloat16).float().repeat_interleave(G, 0)
            rels.append(float((deq - wref).norm() / wref.norm()))
        assert all(0.05 < r < 0.35 for r in rels), rels
        assert torch.equal(loaded["model.language_model.layers.2.mlp.gate.weight"],
                           shards["model-00002.safetensors"]["model.language_model.layers.2.mlp.gate.weight"])
        ex = json.loads((out / "config.json").read_text())["quantization_config"]["extra_config"]
        for layer in (1, 2):
            for name in (f"model.language_model.layers.{layer}.mlp.experts",
                         f"language_model.model.layers.{layer}.mlp.experts", f"model.layers.{layer}.mlp.experts"):
                assert ex[name] == {"bits": 3, "group_size": G, "data_type": "int", "sym": True}, name
        assert "model.language_model.layers.0.mlp.experts" not in ex
        side = json.loads((out / "quantization_config.json").read_text())["extra_config"]
        assert side["model.language_model.layers.1.mlp.experts"]["bits"] == 3
        assert (out / "tokenizer.json").exists()
        rec = json.loads((out / "REQUANT_EXPERTS_RECEIPT.json").read_text())
        assert rec["layers"] == [1, 2] and rec["int3_bytes"] < rec["int4_bytes"]
        print("receipt", {k: v for k, v in rec.items() if k not in ("per_tensor_rel_err_vs_int4", "src")})
    print("REQUANT EXPERTS TEST OK")


if __name__ == "__main__":
    main()
