#!/usr/bin/env python3
"""Splice two compressed-tensors Qwen3.8-27B checkpoints by module class (3090 quant-fidelity study, 2026-10-05).

Which part of NVFP4's ARC accuracy edge over W4A16-AutoRound comes from its fine-grained 4-bit MLPs (NVFP4, 16-weight
groups) and which from its FP8 attention/linear-attention projections? Build:
  C = MLPs from NVFP4 + attention/linear-attention projections from AutoRound (fits a 3090 with KV room)
  D = MLPs from AutoRound + attention/linear-attention projections from NVFP4 (FP8)
  E = NVFP4 everywhere except the 48 linear-attention (Gated DeltaNet) projections, which come from AutoRound;
      the 16 full-attention layers stay FP8 (~0.8 GB more than C)
The config keeps the MLP source's groups for its tensors and adds the attention source's scheme with explicit
regex targets, so no module matches two groups.
usage: splice_quant.py C|D <out_dir>
"""
import copy
import json
import os
import re
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file

NV = os.environ.get("SPLICE_NV", "/home/jcole75/models/qwen38-27b-nvfp4-hf-snapshot-v2")
AR = os.environ.get("SPLICE_AR", "/home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8")
ATTN = re.compile(r"^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.")
ATTN_TARGETS = [r"re:.*layers\.\d+\.self_attn\.(q|k|v|o)_proj$",
                r"re:.*layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"]


def tensors_of(src):
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, f in idx.items():
        by_file.setdefault(f, []).append(k)
    return by_file


def main():
    mode, out = sys.argv[1], sys.argv[2]
    body, attn = (NV, AR) if mode in ("C", "E") else (AR, NV)
    swap = ATTN if mode != "E" else re.compile(r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.")
    os.makedirs(out, exist_ok=True)
    plan = [(body, lambda k: not swap.match(k)), (attn, lambda k: bool(swap.match(k)))]
    shard, size, n, wmap = {}, 0, 0, {}

    def flush():
        nonlocal shard, size, n
        if shard:
            name = f"model-{n:05d}.safetensors"
            save_file(shard, os.path.join(out, name), metadata={"format": "pt"})
            for k in shard:
                wmap[k] = name
            print("wrote", name, len(shard), f"{size / 1e9:.2f} GB", flush=True)
            n += 1; shard, size = {}, 0

    for src, keep in plan:
        for f, keys in tensors_of(src).items():
            with safe_open(os.path.join(src, f), "pt") as fh:
                for k in keys:
                    if not keep(k):
                        continue
                    t = fh.get_tensor(k)
                    shard[k] = t; size += t.numel() * t.element_size()
                    if size > 4e9:
                        flush()
    flush()
    json.dump({"metadata": {}, "weight_map": dict(sorted(wmap.items()))},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
    for fn in os.listdir(body):  # tokenizer, templates, generation config
        if fn.endswith((".json", ".jinja", ".txt")) and fn not in ("config.json", "model.safetensors.index.json") \
                and not os.path.exists(os.path.join(out, fn)):
            shutil.copy2(os.path.join(body, fn), os.path.join(out, fn))
    cfg = json.load(open(os.path.join(body, "config.json")))
    q = cfg["quantization_config"]
    aq = json.load(open(os.path.join(attn, "config.json")))["quantization_config"]
    if mode == "C":   # NVFP4 body: FP8 group keeps lm_head + last-8 MLPs; AutoRound W4A16 group for attention
        g0 = q["config_groups"]["group_0"]
        g0["targets"] = [t for t in g0["targets"] if "self_attn" not in t and "linear_attn" not in t]
        w4 = copy.deepcopy(aq["config_groups"]["group_0"]); w4["targets"] = ATTN_TARGETS; w4["format"] = "pack-quantized"
        q["config_groups"]["group_w4_attn"] = w4
    elif mode == "E":  # NVFP4 body, FP8 group keeps self_attn + lm_head + last-8 MLPs; W4A16 for linear attention
        g0 = q["config_groups"]["group_0"]
        g0["targets"] = [t for t in g0["targets"] if "linear_attn" not in t]
        w4 = copy.deepcopy(aq["config_groups"]["group_0"]); w4["targets"] = ATTN_TARGETS[1:]; w4["format"] = "pack-quantized"
        q["config_groups"]["group_w4_linear_attn"] = w4
    else:             # AutoRound body: W4A16 group for MLPs only; NVFP4's FP8 scheme for attention
        g0 = q["config_groups"]["group_0"]
        g0["targets"] = [r"re:.*mlp\.(gate|up|down)_proj$"]
        f8 = copy.deepcopy(aq["config_groups"]["group_0"]); f8["targets"] = ATTN_TARGETS; f8["format"] = "float-quantized"
        q["config_groups"]["group_fp8_attn"] = f8
        q["format"] = "mixed-precision"
    cfg["arc3090_splice"] = {"mode": mode, "mlp_and_rest_from": body, "attention_from": attn}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    print("DONE", out, len(wmap), "tensors")


if __name__ == "__main__":
    main()
