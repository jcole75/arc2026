#!/usr/bin/env python3
"""Average several RL LoRA adapters into one dense overlay (Lattice 31-Oct, Jack: "can you average them?").

The adapters must share a base (e.g. all continue keep192 RL step 40). LoRA A and B are NOT averaged: B.A is bilinear, so
mean(B).mean(A) != mean(B.A). Instead each adapter's delta (B @ A) * alpha / r is formed in fp32 and averaged (optionally
weighted), then added to the base W:
    merged = bf16(W.float() + sum_i w_i * delta_i / sum_i w_i)
The output is the same arc2-dense-overlay-v1 format merge_lora_overlay.py writes (one tensor per adapted module), so it drops
into FNX_ACC_DENSE_OVERLAY / apply_dense_overlay.py. Imports merge_lora_overlay.py from the same directory.

usage: average_lora_overlay.py MODEL_DIR OUT.safetensors ADAPTER_DIR[:WEIGHT] ADAPTER_DIR[:WEIGHT] ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_lora_overlay import header, read, write  # noqa: E402


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    ads = []
    for s in sys.argv[3:]:
        p, _, w = s.partition(":")
        ads.append((Path(p), float(w or 1.0)))
    cfgs = [json.loads((p / "adapter.json").read_text()) for p, _ in ads]
    mods = sorted(cfgs[0]["modules"])
    if any(sorted(c["modules"]) != mods for c in cfgs):
        raise SystemExit("adapters adapt different modules")
    wm = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    heads: dict = {}
    ahs = [header(p / "adapter.safetensors") for p, _ in ads]
    tot = sum(w for _, w in ads)
    res = {}
    for m in mods:
        name = f"{m}.weight"
        f = model / wm[name]
        heads.setdefault(f, header(f))
        w0 = read(f, name, heads[f])
        acc = None
        for (p, wt), c, ah in zip(ads, cfgs, ahs):
            ap = p / "adapter.safetensors"
            d = (read(ap, f"{m}.lora_B", ah).float() @ read(ap, f"{m}.lora_A", ah).float()) * (c["alpha"] / c["r"]) * (wt / tot)
            acc = d if acc is None else acc + d
        res[name] = (w0.float() + acc).to(torch.bfloat16)
    meta = {"format": "arc2-dense-overlay-v1", "rl_step": "avg",
            "averaged": json.dumps([{"adapter": str(p), "step": c.get("step"), "weight": w} for (p, w), c in zip(ads, cfgs)])}
    write(out, res, meta)
    print(f"wrote {len(res)} tensors to {out}: mean of {len(ads)} adapter deltas", [c.get("step") for c in cfgs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
