#!/usr/bin/env python3
"""Build a do-nothing LoRA adapter (B = 0) for a Qwen3.5/3.8 checkpoint from tensor shapes alone, in vLLM naming
(base_model.model.model.language_model.layers.N.<module>), to probe serving compatibility without training.

usage: make_null_adapter.py --base DIR --out DIR [--r 32] [--alpha 64]
"""
import argparse, json, os, re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--r", type=int, default=32); ap.add_argument("--alpha", type=int, default=64)
a = ap.parse_args()
idx = json.load(open(os.path.join(a.base, "model.safetensors.index.json")))["weight_map"]
pat = re.compile(r"^model\.language_model\.layers\.\d+\.(?:self_attn|linear_attn|mlp)\.(" + "|".join(TARGETS) + r")\.weight$")
keys = [k for k in idx if pat.match(k)]
out = {}
for shard in sorted({idx[k] for k in keys}):
    with safe_open(os.path.join(a.base, shard), "pt") as f:
        for k in [k for k in keys if idx[k] == shard]:
            o, i = f.get_slice(k).get_shape()
            mod = "base_model.model." + k[:-len(".weight")]
            out[mod + ".lora_A.weight"] = torch.randn(a.r, i, dtype=torch.bfloat16) * 0.01
            out[mod + ".lora_B.weight"] = torch.zeros(o, a.r, dtype=torch.bfloat16)
os.makedirs(a.out, exist_ok=True)
save_file(out, os.path.join(a.out, "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "r": a.r, "lora_alpha": a.alpha, "target_modules": TARGETS, "lora_dropout": 0.0,
           "bias": "none", "task_type": "CAUSAL_LM", "base_model_name_or_path": a.base}, open(os.path.join(a.out, "adapter_config.json"), "w"))
print(json.dumps({"modules": len(keys), "out": a.out}))
