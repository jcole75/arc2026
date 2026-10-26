#!/usr/bin/env python3
"""Speed-only uniform keep-K mask for a DeepSeek-style noaux_tc checkpoint (dots3-note-prev, 10-26): per MoE layer keep the K experts
with the LOWEST gate.e_score_correction_bias (aux-loss-free balancing raises the bias of under-used experts, so low bias ~ heavily
used).  No capture; arc2-keep-v1 over the layers that have a router bias (< num_hidden_layers).
usage: mask_by_bias.py MODEL_DIR K OUT.json"""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

src, k, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
cfg = json.loads((src / "config.json").read_text())
tc = cfg.get("text_config", cfg)
n_layers, E = tc["num_hidden_layers"], tc.get("n_routed_experts") or tc["num_experts"]
wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
keep = {}
for n, f in wm.items():
    m = re.match(r"^model\.layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$", n)
    if m and int(m[1]) < n_layers:
        with safe_open(str(src / f), framework="pt") as fh:
            b = fh.get_tensor(n).float()
        keep[m[1]] = sorted(torch.argsort(b)[:k].tolist())
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "name": f"keep{k}_bias", "keep": dict(sorted(keep.items(), key=lambda x: int(x[0]))),
                           "note": "speed-only: lowest e_score_correction_bias per layer (no capture)"}) + "\n")
print(json.dumps({"layers": len(keep), "k": k, "experts": E}))
