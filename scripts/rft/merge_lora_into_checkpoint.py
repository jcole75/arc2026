#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into an HF safetensors checkpoint in place of names, keeping every other tensor (MTP head,
vision tower, norms) and file untouched. Qwen3.5/3.8 checkpoints store the text model under model.language_model.*,
while PEFT on *ForCausalLM names modules model.layers.*.

W' = W + (alpha / r) * B @ A   (computed in fp32, cast back to W's dtype)

usage: merge_lora_into_checkpoint.py --base DIR --adapter DIR --out DIR
"""
import argparse, json, os, re, shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"] if not cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"] ** 0.5
    lora = load_file(os.path.join(a.adapter, "adapter_model.safetensors"))
    pairs = {}
    for k, v in lora.items():
        m = re.match(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight$", k)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = v
    idx = json.load(open(os.path.join(a.base, "model.safetensors.index.json")))["weight_map"]
    names = set(idx)

    def ckpt_name(mod):
        cands = [mod + ".weight", mod.replace("model.layers.", "model.language_model.layers.", 1) + ".weight"]
        hit = [c for c in cands if c in names]
        if len(hit) != 1:
            raise SystemExit(f"cannot map {mod}: {cands}")
        return hit[0]

    targets = {ckpt_name(m): ab for m, ab in pairs.items()}
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.base):
        if not f.endswith(".safetensors"):
            src = os.path.join(a.base, f)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(a.out, f))
    done = 0
    for shard in sorted(set(idx.values())):
        sd = load_file(os.path.join(a.base, shard))
        with safe_open(os.path.join(a.base, shard), "pt") as fh:
            meta = fh.metadata() or {"format": "pt"}
        for k in [k for k in sd if k in targets]:
            A, B = targets[k]["A"].float(), targets[k]["B"].float()
            sd[k] = (sd[k].float() + scale * (B @ A)).to(sd[k].dtype); done += 1
        save_file(sd, os.path.join(a.out, shard), metadata=meta)
    if done != len(targets):
        raise SystemExit(f"merged {done} of {len(targets)} targets")
    print(json.dumps({"merged_modules": done, "scale": scale, "out": a.out}))


if __name__ == "__main__":
    main()
