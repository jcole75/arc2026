"""Test arc2vllm/requant_dense.py on a synthetic checkpoint (needs torch + safetensors; CPU is fine).
Run: python tests/test_requant_dense.py"""
import json
import struct
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
import requant_dense as rq  # noqa: E402


def write_st(path: Path, tensors: dict):
    header, off, blobs = {}, 0, []
    for name, t in tensors.items():
        data = t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()
        dt = {torch.bfloat16: "BF16", torch.int32: "I32", torch.float16: "F16"}[t.dtype]
        header[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def dequant(qweight, scales, bits, group):
    q = rq.unpack_rows(qweight, bits).float()
    return ((q - (1 << (bits - 1))) * scales.float().repeat_interleave(group, dim=0)).t()  # [out, in]


def main():
    torch.manual_seed(0)
    # packing round trip and error bounds
    for bits, bound in ((8, 0.01), (4, 0.13)):
        w = torch.randn(256, 512) * 0.02
        qw, sc, qz, rel = rq.quantize(w, bits, 128, clip=False)
        assert torch.equal(rq.pack_rows(rq.unpack_rows(qw, bits), bits), qw)
        assert qw.shape == (512 * bits // 32, 256) and sc.shape == (4, 256) and qz.shape == (4, 256 * bits // 32)
        assert (rq.unpack_rows(qz.t().contiguous(), bits) == (1 << (bits - 1)) - 1).all()
        err = float((dequant(qw, sc, bits, 128) - w).norm() / w.norm())
        assert abs(err - rel) < 1e-3 and rel < bound, (bits, rel)
        _, _, _, rel_clip = rq.quantize(w, bits, 128, clip=True)
        assert rel_clip <= rel + 1e-6, (rel_clip, rel)
    # full tool on a synthetic checkpoint
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "src", Path(td) / "out"
        src.mkdir()
        cfg = {"quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128, "sym": True,
                                       "packing_format": "auto_round:auto_gptq", "extra_config": {
                                           "model.language_model.layers.0.linear_attn.out_proj": {"bits": 16},
                                           ".*linear_attn.*": {"bits": 16}}},
               "text_config": {"num_hidden_layers": 1}}
        (src / "config.json").write_text(json.dumps(cfg))
        (src / "quantization_config.json").write_text(json.dumps(cfg["quantization_config"]))
        t = {"model.language_model.layers.0.linear_attn.out_proj.weight": (torch.randn(256, 384) * 0.02).bfloat16(),
             "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(48, 256).bfloat16(),
             "model.language_model.layers.0.mlp.experts.0.up_proj.qweight": torch.arange(64, dtype=torch.int32).reshape(8, 8),
             "lm_head.weight": (torch.randn(512, 256) * 0.02).bfloat16()}
        write_st(src / "a.safetensors", {k: t[k] for k in list(t)[:3]})
        write_st(src / "b.safetensors", {"lm_head.weight": t["lm_head.weight"]})
        write_st(src / "c.safetensors", {"model.language_model.norm.weight": torch.ones(256).bfloat16()})
        wmap = {k: "a.safetensors" for k in list(t)[:3]} | {"lm_head.weight": "b.safetensors",
                                                            "model.language_model.norm.weight": "c.safetensors"}
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
        assert rq.main([str(src), str(out), "--bits", "4", "--device", "cpu", "--clip", "--copy-small"]) == 0
        idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        assert "model.language_model.layers.0.linear_attn.out_proj.weight" not in idx and "lm_head.weight" not in idx
        q = load_file(str(out / idx["lm_head.qweight"]))
        lm = dequant(q["lm_head.qweight"], q["lm_head.scales"], 4, 128)
        assert float((lm - t["lm_head.weight"].float()).norm() / t["lm_head.weight"].float().norm()) < 0.13
        rest = load_file(str(out / idx["model.language_model.layers.0.linear_attn.in_proj_a.weight"]))
        assert torch.equal(rest["model.language_model.layers.0.linear_attn.in_proj_a.weight"],
                           t["model.language_model.layers.0.linear_attn.in_proj_a.weight"]), "untouched tensors stay"
        assert torch.equal(rest["model.language_model.layers.0.mlp.experts.0.up_proj.qweight"],
                           t["model.language_model.layers.0.mlp.experts.0.up_proj.qweight"])
        assert idx["model.language_model.norm.weight"] == "c.safetensors"
        ex = json.loads((out / "config.json").read_text())["quantization_config"]["extra_config"]
        assert ex["model.language_model.layers.0.linear_attn.out_proj"] == {"bits": 4, "group_size": 128,
                                                                            "data_type": "int", "sym": True}
        assert ex["lm_head"]["bits"] == 4 and ex[".*linear_attn.*"] == {"bits": 16}
        side = json.loads((out / "quantization_config.json").read_text())["extra_config"]
        assert side["lm_head"]["bits"] == 4
        rec = json.loads((out / "REQUANT_RECEIPT.json").read_text())
        assert rec["tensors"] == 2 and rec["rel_err_max"] < 0.13
    print("test_requant_dense: OK")


if __name__ == "__main__":
    main()
