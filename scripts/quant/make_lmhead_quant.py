#!/usr/bin/env python3
"""Add a quantized lm_head (compressed-tensors pack-quantized) to the RedHat W4A16 Qwen3.8-27B checkpoint.
usage: make_lmhead_quant.py <src_dir> <dst_dir> <bits:8|4> [group_size or 0 for per-channel]"""
import json, os, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

src, dst, bits = sys.argv[1], sys.argv[2], int(sys.argv[3]); gs = int(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.set_num_threads(24)
os.makedirs(dst, exist_ok=True); t0 = time.time()
for name in os.listdir(src):  # copy small files; shards handled below
    p = os.path.join(src, name)
    if os.path.isfile(p) and not name.endswith(".safetensors") and name not in ("config.json", "model.safetensors.index.json"):
        shutil.copy2(p, os.path.join(dst, name))
if os.path.exists(os.path.join(src, "model_mtp.safetensors")) and not os.path.exists(os.path.join(dst, "model_mtp.safetensors")):
    os.symlink(os.path.join(src, "model_mtp.safetensors"), os.path.join(dst, "model_mtp.safetensors"))

args = QuantizationArgs(num_bits=bits, type="int", symmetric=True,
                        strategy=("group" if gs else "channel"), group_size=(gs or None), observer="minmax")
scheme = QuantizationScheme(targets=["lm_head"], weights=args)

tensors = {}
with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
    keys = list(f.keys())
    scale_dtype = next((f.get_slice(k).get_dtype() for k in keys if k.endswith("weight_scale")), "BF16")
    for k in keys:
        if k != "lm_head.weight":
            tensors[k] = f.get_tensor(k)
    W = f.get_tensor("lm_head.weight")
print("loaded", len(tensors), "tensors in", round(time.time() - t0), "s; lm_head", tuple(W.shape), W.dtype, "| scale dtype", scale_dtype, flush=True)

qmax = (1 << (bits - 1)) - 1
Wf = W.float()
if gs:
    g = Wf.reshape(Wf.shape[0], -1, gs)
    scale = (g.abs().amax(dim=-1) / qmax).clamp(min=1e-8)            # [out, in/gs]
else:
    scale = (Wf.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)  # [out, 1]
sdt = torch.bfloat16 if "BF16" in str(scale_dtype).upper() else torch.float16
scale = scale.to(sdt)
out = PackedQuantizationCompressor.compress({"weight": W, "weight_scale": scale}, scheme)
for k, v in out.items():
    tensors[f"lm_head.{k}"] = v.contiguous()
print("lm_head compressed:", {k: (tuple(v.shape), str(v.dtype)) for k, v in out.items()}, flush=True)

# reconstruction + top-1 agreement on random hidden states (sanity, not a quality measurement)
dec = PackedQuantizationCompressor.decompress({k: v for k, v in out.items()}, scheme)["weight"].float()
rel = ((dec - Wf).norm() / Wf.norm()).item()
h = torch.randn(256, Wf.shape[1]) * Wf.norm(dim=1).mean().item() / Wf.shape[1] ** 0.5 * 3
agree = (torch.argmax(h @ Wf.T, dim=1) == torch.argmax(h @ dec.T, dim=1)).float().mean().item()
print(f"relative weight error {rel:.4f} | top-1 agreement on random hidden states {agree:.3f}", flush=True)

save_file(tensors, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
wm = idx["weight_map"]; wm.pop("lm_head.weight", None)
for k in out: wm[f"lm_head.{k}"] = "model.safetensors"
json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
cfg = json.load(open(os.path.join(src, "config.json")))
q = cfg["quantization_config"]
q["ignore"] = [x for x in q.get("ignore", []) if x != "lm_head"]
q["config_groups"]["group_lm_head"] = {"targets": ["lm_head"], "weights": args.model_dump(),
                                       "input_activations": None, "output_activations": None, "format": "pack-quantized"}
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
print("DONE", dst, "in", round(time.time() - t0), "s", flush=True)
