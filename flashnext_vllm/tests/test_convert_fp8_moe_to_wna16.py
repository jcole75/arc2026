"""CPU test of arc2vllm/convert_fp8_moe_to_wna16.py on a tiny dots3-style checkpoint (2026-10-26):
- routed experts: weight_packed unpacks (compressed_tensors.unpack_from_int32) to codes in range whose q * weight_scale reconstructs the
  FP8-dequantised weight to int4 accuracy; weight_shape is right;
- FP8 dense tensors keep their bytes, weight_scale_inv is renamed weight_scale; router / router bias / norms copied;
- MTP-layer experts (layer == num_hidden_layers) stay FP8;
- the written quantization_config validates as a compressed-tensors QuantizationConfig and targets the experts by regex.

    python flashnext_vllm/tests/test_convert_fp8_moe_to_wna16.py   (torch, safetensors, compressed-tensors; CPU)
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOOL = Path(__file__).resolve().parents[1] / "arc2vllm" / "convert_fp8_moe_to_wna16.py"
H, I, E, NL = 256, 256, 3, 3
g = torch.Generator().manual_seed(0)


def fp8_block(w):
    out_f, in_f = w.shape
    b = w.reshape(out_f // 128, 128, in_f // 128, 128)
    s = (b.abs().amax((1, 3)) / 448).clamp_min(1e-8)
    return (b / s[:, None, :, None]).to(torch.float8_e4m3fn).reshape(out_f, in_f), s.float()


def main() -> int:
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    from compressed_tensors.quantization import QuantizationConfig

    tmp = Path(tempfile.mkdtemp())
    src, out = tmp / "src", tmp / "out"
    src.mkdir()
    t = {"model.embed_tokens.weight": torch.randn(16, H, generator=g).to(torch.bfloat16),
         "lm_head.weight": torch.randn(16, H, generator=g).to(torch.bfloat16)}
    q0, s0 = fp8_block(torch.randn(H * 2, H, generator=g) * 0.02)
    t["model.layers.0.mlp.gate_proj.weight"], t["model.layers.0.mlp.gate_proj.weight_scale_inv"] = q0, s0
    for li in (1, 2, 3):   # 3 = MTP layer
        for e in range(E):
            for p, (o, i_) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                q, s = fp8_block(torch.randn(o, i_, generator=g) * 0.02)
                t[f"model.layers.{li}.mlp.experts.{e}.{p}.weight"], t[f"model.layers.{li}.mlp.experts.{e}.{p}.weight_scale_inv"] = q, s
        t[f"model.layers.{li}.mlp.gate.weight"] = torch.randn(E, H, generator=g).to(torch.bfloat16)
        t[f"model.layers.{li}.mlp.gate.e_score_correction_bias"] = torch.randn(E, generator=g)
        q, s = fp8_block(torch.randn(I, H, generator=g) * 0.02)
        t[f"model.layers.{li}.mlp.shared_experts.up_proj.weight"], t[f"model.layers.{li}.mlp.shared_experts.up_proj.weight_scale_inv"] = q, s
        t[f"model.layers.{li}.input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    half = sorted(t)
    files = {"model-00001.safetensors": half[: len(half) // 2], "model-00002.safetensors": half[len(half) // 2:]}
    # keep each weight with its scale in the same shard
    files = {"model-00001.safetensors": [n for n in half if ".layers.1." in n or ".layers.0." in n or "embed" in n],
             "model-00002.safetensors": [n for n in half if not (".layers.1." in n or ".layers.0." in n or "embed" in n)]}
    wm = {}
    for f, ns in files.items():
        save_file({n: t[n] for n in ns}, str(src / f))
        wm.update({n: f for n in ns})
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (src / "config.json").write_text(json.dumps({"num_hidden_layers": NL, "n_routed_experts": E,
                                                 "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}))
    (src / "tokenizer.json").write_text("{}")
    r = subprocess.run([sys.executable, str(TOOL), str(src), str(out), "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((out / "CONVERT_RECEIPT.json").read_text())
    print(json.dumps({"expert_rel_err": rec["expert_rel_err"]}))
    assert rec["layers_converted"] == 2 and all(0.02 < v < 0.15 for v in rec["expert_rel_err"].values()), rec
    owm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]

    def get(n):
        with safe_open(str(out / owm[n]), framework="pt") as fh:
            return fh.get_tensor(n)

    for li in (1, 2):
        for e in range(E):
            for p, (o, i_) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                base = f"model.layers.{li}.mlp.experts.{e}.{p}"
                assert base + ".weight" not in owm and base + ".weight_scale_inv" not in owm
                packed, scale, shape = get(base + ".weight_packed"), get(base + ".weight_scale"), get(base + ".weight_shape")
                assert packed.dtype == torch.int32 and tuple(packed.shape) == (o, i_ * 4 // 32) and shape.tolist() == [o, i_]
                assert scale.dtype == torch.bfloat16 and tuple(scale.shape) == (o, i_ // 128)
                q = unpack_from_int32(packed, 4, torch.Size([o, i_]))
                assert int(q.min()) >= -8 and int(q.max()) <= 7
                deq = (q.float().reshape(o, i_ // 128, 128) * scale.float()[..., None]).reshape(o, i_)
                ref = t[base + ".weight"].float() * t[base + ".weight_scale_inv"].repeat_interleave(128, 0).repeat_interleave(128, 1)
                rel = float((deq - ref).norm() / ref.norm())
                assert rel < 0.15, (base, rel)
    # MTP experts untouched (FP8, scale renamed), dense FP8 bytes kept, scale renamed
    assert get("model.layers.3.mlp.experts.0.gate_proj.weight").dtype == torch.float8_e4m3fn
    assert torch.equal(get("model.layers.0.mlp.gate_proj.weight").view(torch.uint8), t["model.layers.0.mlp.gate_proj.weight"].view(torch.uint8))
    assert torch.equal(get("model.layers.0.mlp.gate_proj.weight_scale"), t["model.layers.0.mlp.gate_proj.weight_scale_inv"])
    assert "model.layers.0.mlp.gate_proj.weight_scale_inv" not in owm
    assert torch.equal(get("model.layers.1.mlp.gate.e_score_correction_bias"), t["model.layers.1.mlp.gate.e_score_correction_bias"])
    assert torch.equal(get("model.layers.1.mlp.shared_experts.up_proj.weight_scale"), t["model.layers.1.mlp.shared_experts.up_proj.weight_scale_inv"])
    cfg = json.loads((out / "config.json").read_text())
    qc = QuantizationConfig.model_validate(cfg["quantization_config"])
    rx = qc.config_groups["group_0"].targets[0]
    assert re.match(rx[3:], "model.layers.5.mlp.experts.0.gate_proj") and not re.match(rx[3:], "model.layers.5.mlp.shared_experts.gate_up_proj")
    assert (out / "tokenizer.json").exists()
    print("convert_fp8_moe_to_wna16 test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
