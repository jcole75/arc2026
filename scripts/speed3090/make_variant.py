#!/usr/bin/env python3
"""Build a serving variant of a sharded compressed-tensors W4A16 Qwen3.8-27B checkpoint (3090 speed study, 2026-10-04).

Untouched shards are symlinked; only the shard holding lm_head (and, with --drop-layers, the shards holding dropped
layers) is rewritten. Options:
  --lmhead-bits 8|4 [--lmhead-group 0|128]  int symmetric lm_head (pack-quantized, Marlin W8A16/W4A16 on Ampere)
  --drop-layers 40,41,...                   remove whole decoder layers and renumber the rest; config.num_hidden_layers
                                            and layer_types are rewritten (the "radical" arm: fewer weights read per step,
                                            and dropping full-attention layers also shrinks the KV cache)
usage: make_variant.py <src> <dst> [--lmhead-bits 8] [--drop-layers ...]
"""
import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYER = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..*)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--lmhead-bits", type=int, default=0)
    ap.add_argument("--lmhead-group", type=int, default=0)
    ap.add_argument("--drop-layers", default="")
    a = ap.parse_args(); a.src = os.path.abspath(a.src); a.dst = os.path.abspath(a.dst)
    t0 = time.time(); torch.set_num_threads(16)
    os.makedirs(a.dst, exist_ok=True)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    tc = cfg.get("text_config", cfg)
    nl = tc["num_hidden_layers"]
    drop = sorted({int(x) for x in a.drop_layers.split(",") if x.strip()})
    keep = [i for i in range(nl) if i not in drop]
    remap = {old: new for new, old in enumerate(keep)}
    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    wm = idx["weight_map"]

    def new_name(k):
        m = LAYER.match(k)
        if not m:
            return k
        old = int(m.group(2))
        return None if old in drop else f"{m.group(1)}{remap[old]}{m.group(3)}"

    touched = {wm["lm_head.weight"]} if a.lmhead_bits else set()
    for k, shard in wm.items():
        nk = new_name(k)
        if nk != k:
            touched.add(shard)
    for name in os.listdir(a.src):
        p = os.path.join(a.src, name)
        if os.path.isfile(p) and name not in ("config.json", "model.safetensors.index.json") and name not in touched:
            d = os.path.join(a.dst, name)
            if not os.path.lexists(d):
                (os.symlink(p, d) if name.endswith(".safetensors") else shutil.copy2(p, d))
    new_wm = {}
    for shard in sorted(touched):
        tensors = {}
        with safe_open(os.path.join(a.src, shard), "pt") as f:
            for k in f.keys():
                nk = new_name(k)
                if nk is None:
                    continue
                if k == "lm_head.weight" and a.lmhead_bits:
                    tensors.update(quant_lmhead(f.get_tensor(k), a.lmhead_bits, a.lmhead_group))
                    continue
                tensors[nk] = f.get_tensor(k)
        save_file(tensors, os.path.join(a.dst, shard), metadata={"format": "pt"})
        for k in tensors:
            new_wm[k] = shard
        print("rewrote", shard, len(tensors), "tensors", round(time.time() - t0), "s", flush=True)
    for k, shard in wm.items():
        if shard in touched:
            continue
        nk = new_name(k)
        if nk is not None:
            new_wm[nk] = shard
    idx["weight_map"] = dict(sorted(new_wm.items()))
    json.dump(idx, open(os.path.join(a.dst, "model.safetensors.index.json"), "w"), indent=2)
    q = cfg["quantization_config"]
    if drop:
        tc["num_hidden_layers"] = len(keep)
        tc["layer_types"] = [tc["layer_types"][i] for i in keep]
        ig = []
        for x in q.get("ignore", []):
            nx = new_name(x + ".weight")
            if nx is not None:
                ig.append(nx[: -len(".weight")])
        q["ignore"] = ig
    if a.lmhead_bits:
        from compressed_tensors.quantization import QuantizationArgs
        args = QuantizationArgs(num_bits=a.lmhead_bits, type="int", symmetric=True,
                                strategy=("group" if a.lmhead_group else "channel"),
                                group_size=(a.lmhead_group or None), observer="minmax")
        q["ignore"] = [x for x in q.get("ignore", []) if x != "lm_head"]
        q["config_groups"]["group_lm_head"] = {"targets": ["re:.*lm_head"], "weights": args.model_dump(),
                                               "input_activations": None, "output_activations": None,
                                               "format": "pack-quantized"}
    cfg["arc3090_variant"] = {"src": a.src, "lmhead_bits": a.lmhead_bits, "lmhead_group": a.lmhead_group, "dropped_layers": drop}
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=2)
    print("DONE", a.dst, "layers", len(keep), "in", round(time.time() - t0), "s", flush=True)


def quant_lmhead(W, bits, gs):
    from compressed_tensors.compressors import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    args = QuantizationArgs(num_bits=bits, type="int", symmetric=True, strategy=("group" if gs else "channel"),
                            group_size=(gs or None), observer="minmax")
    scheme = QuantizationScheme(targets=["lm_head"], weights=args)
    qmax = (1 << (bits - 1)) - 1
    Wf = W.float()
    if gs:
        scale = (Wf.reshape(Wf.shape[0], -1, gs).abs().amax(dim=-1) / qmax).clamp(min=1e-8)
    else:
        scale = (Wf.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
    out = PackedQuantizationCompressor.compress({"weight": W, "weight_scale": scale.to(torch.bfloat16)}, scheme)
    dec = PackedQuantizationCompressor.decompress(dict(out), scheme)["weight"].float()
    print(f"lm_head int{bits} g{gs or 'channel'}: relative weight error {((dec - Wf).norm() / Wf.norm()).item():.4f}",
          flush=True)
    return {f"lm_head.{k}": v.contiguous() for k, v in out.items()}


if __name__ == "__main__":
    main()
