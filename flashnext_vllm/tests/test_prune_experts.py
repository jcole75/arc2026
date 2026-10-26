"""Synthetic-checkpoint test for arc2vllm/prune_experts.py (no torch needed). Run: python tests/test_prune_experts.py"""
import json
import os
import random
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
import prune_experts  # noqa: E402
from safetensors_raw import read_header  # noqa: E402

L, E, H = 3, 8, 6  # layers, experts, hidden


def write_st(path: Path, tensors: dict):
    """tensors: name -> (dtype, shape, bytes)"""
    header, off, blobs = {}, 0, []
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def tensor_bytes(path: Path, name: str) -> bytes:
    header, data = read_header(path)
    a, b = header[name]["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(data + a)
        return fh.read(b - a)


FORMATS = {  # expert tensor suffix -> (dtype, shape)
    "nvfp4": (("gate_proj.weight", "U8", [4, 3]), ("gate_proj.weight_scale", "F8_E4M3", [4, 1]),
              ("down_proj.weight_scale_2", "F32", [])),
    "autoround": (("gate_proj.qweight", "I32", [1, 4]), ("gate_proj.qzeros", "I32", [1, 1]),
                  ("gate_proj.scales", "F16", [1, 4])),
}
SIZES = {"U8": 1, "F8_E4M3": 1, "F32": 4, "I32": 4, "F16": 2}


def run_case(fmt: str):
    parts = FORMATS[fmt]
    rnd = random.Random(0)
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "src", Path(td) / "out"
        src.mkdir()
        cfg = {"architectures": ["Qwen4ExpForConditionalGeneration"],
               "text_config": {"num_hidden_layers": L, "num_experts": E, "hidden_size": H}}
        if fmt == "autoround":  # Intel's extra_config: MTP experts by id plus whole-module regexes
            cfg["quantization_config"] = {"quant_method": "auto-round", "bits": 4, "extra_config": {
                "mtp.layers.0.mlp.experts.3.down_proj": {"bits": 16}, r".*mlp\.gate.*": {"bits": 16}}}
        (src / "config.json").write_text(json.dumps(cfg))
        (src / "tokenizer.json").write_text("{}")
        wmap, expected = {}, {}
        for layer in range(L):  # one expert file per layer (AutoRound: shared with a GDN tensor, as in Intel's shards)
            t = {}
            if fmt == "autoround":
                t[f"model.language_model.layers.{layer}.linear_attn.out_proj.weight"] = ("BF16", [H, H], bytes(2 * H * H))
            for e in range(E):
                for part, dtype, shape in parts:
                    n = 1
                    for d in shape:
                        n *= d
                    size = n * SIZES[dtype]
                    data = bytes(rnd.randrange(256) for _ in range(size))
                    name = f"model.language_model.layers.{layer}.mlp.experts.{e}.{part}"
                    t[name] = (dtype, shape, data)
                    expected[name] = data
            f = f"layer-{layer:05d}-experts.safetensors"
            write_st(src / f, t)
            wmap.update({n: f for n in t})
        mixed = {}
        for layer in range(L):  # routers share a file with other bf16 tensors
            router = bytes(rnd.randrange(256) for _ in range(E * H * 2))
            mixed[f"model.language_model.layers.{layer}.mlp.gate.weight"] = ("BF16", [E, H], router)
            expected[f"router{layer}"] = router
            mixed[f"model.language_model.layers.{layer}.input_layernorm.weight"] = ("BF16", [H], bytes(range(2 * H)))
        mixed["mtp.layers.0.mlp.gate.weight"] = ("BF16", [E, H], bytes(E * H * 2))
        write_st(src / "model-bf16-00001.safetensors", mixed)
        wmap.update({n: "model-bf16-00001.safetensors" for n in mixed})
        write_st(src / "ple.safetensors", {"model.language_model.embed_tokens.weight": ("BF16", [2, H], bytes(4 * H))})
        wmap["model.language_model.embed_tokens.weight"] = "ple.safetensors"
        (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

        keep = {str(layer): sorted(rnd.sample(range(E), 4)) for layer in range(L)}
        mask = Path(td) / "mask.json"
        mask.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
        assert prune_experts.main([str(src), str(mask), str(out), "--copy-small"]) == 0

        cfg2 = json.loads((out / "config.json").read_text())
        assert cfg2["text_config"]["num_experts"] == 4
        idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        for layer in range(L):
            for new, old in enumerate(keep[str(layer)]):
                for part, _, _ in parts:
                    nn = f"model.language_model.layers.{layer}.mlp.experts.{new}.{part}"
                    on = f"model.language_model.layers.{layer}.mlp.experts.{old}.{part}"
                    assert tensor_bytes(out / idx[nn], nn) == expected[on], (nn, on)
            assert not any(f"layers.{layer}.mlp.experts.4." in n for n in idx), "experts beyond K must be gone"
            rn = f"model.language_model.layers.{layer}.mlp.gate.weight"
            got = tensor_bytes(out / idx[rn], rn)
            want = b"".join(expected[f"router{layer}"][r * H * 2:(r + 1) * H * 2] for r in keep[str(layer)])
            assert got == want, f"router rows wrong in layer {layer}"
            hdr, _ = read_header(out / idx[rn])
            assert hdr[rn]["shape"] == [4, H]
        assert idx["mtp.layers.0.mlp.gate.weight"].startswith("nonexpert-"), "MTP tensors stay, untouched"
        assert tensor_bytes(out / idx["mtp.layers.0.mlp.gate.weight"], "mtp.layers.0.mlp.gate.weight") == bytes(E * H * 2)
        assert idx["model.language_model.embed_tokens.weight"] == "ple.safetensors"
        assert (out / "tokenizer.json").exists()
        assert len(idx) == L * 4 * 3 + L * 2 + 1 + 1 + (L if fmt == "autoround" else 0)
        hdr, _ = read_header(out / "nonexpert-model-bf16-00001.safetensors")
        assert not any(".mlp.gate.weight" in n and n.startswith("model.") for n in hdr), "routers moved out"
        if fmt == "autoround":
            gdn = "model.language_model.layers.0.linear_attn.out_proj.weight"
            assert idx[gdn].startswith("nonexpert-") and tensor_bytes(out / idx[gdn], gdn) == bytes(2 * H * H)
            assert json.loads((out / "config.json").read_text())["quantization_config"] == cfg["quantization_config"]
            # a per-expert override on a language-model layer must be refused
            cfg["quantization_config"]["extra_config"]["model.language_model.layers.1.mlp.experts.2.up_proj"] = {"bits": 8}
            (src / "config.json").write_text(json.dumps(cfg))
            try:
                prune_experts.main([str(src), str(mask), str(Path(td) / "out2"), "--copy-small"])
            except ValueError as exc:
                assert "single expert" in str(exc)
            else:
                raise AssertionError("per-expert extra_config was not refused")


def run_uneven():
    """Per-layer kept counts: refused by default, written as num_experts_per_layer with --allow-uneven."""
    rnd = random.Random(1)
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "src", Path(td) / "out"
        src.mkdir()
        cfg = {"text_config": {"num_hidden_layers": L, "num_experts": E, "hidden_size": H}}
        (src / "config.json").write_text(json.dumps(cfg))
        t, wmap = {}, {}
        for layer in range(L):
            for e in range(E):
                t[f"model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.qweight"] = ("I32", [1, 2], bytes(
                    rnd.randrange(256) for _ in range(8)))
            t[f"model.language_model.layers.{layer}.mlp.gate.weight"] = ("BF16", [E, H], bytes(2 * E * H))
        write_st(src / "all.safetensors", t)
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "all.safetensors" for n in t}}))
        counts = [8, 4, 6]
        keep = {str(layer): sorted(rnd.sample(range(E), counts[layer])) for layer in range(L)}
        mask = Path(td) / "mask.json"
        mask.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
        try:
            prune_experts.main([str(src), str(mask), str(out), "--copy-small"])
        except ValueError as exc:
            assert "same kept count" in str(exc)
        else:
            raise AssertionError("uneven mask accepted without --allow-uneven")
        assert prune_experts.main([str(src), str(mask), str(out), "--copy-small", "--allow-uneven"]) == 0
        tc = json.loads((out / "config.json").read_text())["text_config"]
        assert tc["num_experts"] == 8 and tc["num_experts_per_layer"] == counts and tc["mtp_num_experts"] == E
        idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        for layer in range(L):
            got = {int(n.split(".")[6]) for n in idx if f"layers.{layer}.mlp.experts." in n}
            assert got == set(range(counts[layer])), (layer, got)
            rn = f"model.language_model.layers.{layer}.mlp.gate.weight"
            hdr, _ = read_header(out / idx[rn])
            assert hdr[rn]["shape"] == [counts[layer], H]
        receipt = json.loads((out / "PRUNE_RECEIPT.json").read_text())
        assert receipt["per_layer"] == counts and receipt["not_divisible_by_ep4"] == [2]


def run_dsv3():
    """DeepSeek-style checkpoint (dots3-note-prev, 10-26): model.layers.L, dense layer 0 (no experts), FP8 block experts
    (weight + weight_scale_inv), router weight + e_score_correction_bias, an MTP layer (index = num_hidden_layers) with its own
    experts and router that must stay untouched, config n_routed_experts; uniform mask over the MoE layers 1..2."""
    E, K, NL = 8, 4, 3
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        src.mkdir()
        t = {"model.layers.0.mlp.gate_proj.weight": ("F8_E4M3", [2, 2], bytes(range(4))),
             "model.embed_tokens.weight": ("F32", [2, 2], bytes(16))}
        for li in (1, 2, 3):          # 3 = MTP layer (== num_hidden_layers)
            for e in range(E):
                t[f"model.layers.{li}.mlp.experts.{e}.gate_proj.weight"] = ("F8_E4M3", [2, 2], bytes([li, e, 0, 1]))
                t[f"model.layers.{li}.mlp.experts.{e}.gate_proj.weight_scale_inv"] = ("F32", [1, 1], struct.pack("<f", li * 10 + e))
            t[f"model.layers.{li}.mlp.gate.weight"] = ("F32", [E, 1], b"".join(struct.pack("<f", li * 100 + e) for e in range(E)))
            t[f"model.layers.{li}.mlp.gate.e_score_correction_bias"] = ("F32", [E], b"".join(struct.pack("<f", -e) for e in range(E)))
            t[f"model.layers.{li}.mlp.shared_experts.up_proj.weight"] = ("F8_E4M3", [2, 2], bytes([9, 9, 9, li]))
        write_st(src / "model-00001.safetensors", t)
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001.safetensors" for n in t}}))
        (src / "config.json").write_text(json.dumps({"num_hidden_layers": NL, "n_routed_experts": E, "first_k_dense_replace": 1,
                                                     "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}))
        keep = {"1": [0, 2, 5, 7], "2": [1, 2, 3, 6]}
        (Path(tmp) / "mask.json").write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
        assert prune_experts.main([str(src), str(Path(tmp) / "mask.json"), str(out), "--copy-small"]) == 0
        cfg = json.loads((out / "config.json").read_text())
        assert cfg["n_routed_experts"] == K and "num_experts" not in cfg, cfg
        wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        get = lambda n: tensor_bytes(out / wm[n], n)  # noqa: E731
        for li, ids in ((1, keep["1"]), (2, keep["2"])):
            for new, old in enumerate(ids):
                assert get(f"model.layers.{li}.mlp.experts.{new}.gate_proj.weight") == bytes([li, old, 0, 1])
                assert get(f"model.layers.{li}.mlp.experts.{new}.gate_proj.weight_scale_inv") == struct.pack("<f", li * 10 + old)
            assert f"model.layers.{li}.mlp.experts.{K}.gate_proj.weight" not in wm
            assert get(f"model.layers.{li}.mlp.gate.weight") == b"".join(struct.pack("<f", li * 100 + e) for e in ids)
            assert get(f"model.layers.{li}.mlp.gate.e_score_correction_bias") == b"".join(struct.pack("<f", -e) for e in ids)
        for e in range(E):   # MTP layer untouched
            assert get(f"model.layers.3.mlp.experts.{e}.gate_proj.weight") == bytes([3, e, 0, 1])
        assert get("model.layers.3.mlp.gate.e_score_correction_bias") == b"".join(struct.pack("<f", -e) for e in range(E))
        assert get("model.layers.0.mlp.gate_proj.weight") == bytes(range(4))
        # uneven counts are refused for this model family (no per-layer plugin)
        (Path(tmp) / "uneven.json").write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": {"1": [0, 1], "2": [1, 2, 3, 6]}}))
        try:
            prune_experts.main([str(src), str(Path(tmp) / "uneven.json"), str(Path(tmp) / "out2"), "--copy-small", "--allow-uneven"])
            raise AssertionError("uneven mask accepted for a DeepSeek-style checkpoint")
        except ValueError:
            pass


def main():
    for fmt in FORMATS:
        run_case(fmt)
        print(f"test_prune_experts[{fmt}]: OK")
    run_uneven()
    print("test_prune_experts[uneven]: OK")
    run_dsv3()
    print("test_prune_experts[dsv3]: OK")


if __name__ == "__main__":
    main()
