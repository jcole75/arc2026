#!/usr/bin/env python3
"""REAP expert scores for the next pruning round, from the MoE capture (router-weighted expert activation).

Jack (22-Oct): on the 35B, ranking experts by REAP gave ~4x lower KL than ranking by routing mass; our ARC-3 notes
call REAP-style rankings catastrophic on Flash-Next. The repair round A/B tests the two on the same held-out check.
For each MoE layer, with the model the capture ran on (the hybrid pruned with --mask, router rows from --patch where it
has them): route the captured block inputs (softmax top-10 over the kept experts, renormalized), run each chosen expert
on its token (the same INT4 values, dequantized), and score
    REAP(e) = mean over tokens routed to e of  w_e(x) * ||E_e(x)||_2,
zero for an expert no captured token reached. Written as arc2-routing-v1 over the 512 ids ("mass" = REAP scores, so
make_uneven_masks.py ranks and allocates with them; "counts" = routed tokens), plus the routing mass the same pass sees.

Usage: reap_scores.py TEACHER_DIR CAPTURE_SPLIT_DIR OUT.json --mask MASK [--patch PATCH] [--max-rows 65536]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_moe as rm  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher", type=Path)
    ap.add_argument("capture", type=Path, help="one split of an ARC2_FNX_MOE_CAPTURE dir (L<layer>_*.pt)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--mask", type=Path, required=True, help="the mask the captured model was pruned with")
    ap.add_argument("--patch", type=Path, help="that model's repair patch (router rows); else the teacher's rows")
    ap.add_argument("--layers", default="0-47")
    ap.add_argument("--max-rows", type=int, default=65536)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from safetensors.torch import load_file

    dev = torch.device(a.device)
    ck = rm.Checkpoint(a.teacher)
    cfg = json.loads((a.teacher / "config.json").read_text())
    n_experts = int(cfg.get("text_config", cfg)["num_experts"])
    keep = {int(k): sorted(v) for k, v in json.loads(a.mask.read_text())["keep"].items()}
    patch = load_file(str(a.patch)) if a.patch else {}
    out = {"format": "arc2-routing-v1", "score": "reap_mean", "mask": a.mask.name,
           "patch": a.patch.name if a.patch else None, "tokens": {}, "mass": {}, "counts": {}, "routing_mass": {}}
    t_all = time.time()
    for layer in rm.parse_layers(a.layers):
        x, _ = rm.load_capture(a.capture, layer)
        if x is None:
            continue
        x = x[:a.max_rows].to(dev)
        ex = rm.load_experts(ck, layer, n_experts, dev)
        name = rm.PRE.format(layer) + "gate.weight"
        kept = torch.tensor(keep[layer], device=dev)
        router = (patch[name] if name in patch else ck.get(name)[keep[layer]]).to(dev, torch.bfloat16)
        reap = torch.zeros(n_experts, dtype=torch.float64, device=dev)
        mass = torch.zeros_like(reap)
        counts = torch.zeros(n_experts, dtype=torch.int64, device=dev)
        for i in range(0, x.shape[0], a.batch):
            xb = x[i:i + a.batch]
            w, j = rm.route(xb @ router.T)
            gids = kept[j]
            norms = rm.expert_outputs(xb, gids, ex).float().norm(dim=-1)  # [T, 10]
            flat = gids.reshape(-1)
            reap.index_add_(0, flat, (w * norms).reshape(-1).double())
            mass.index_add_(0, flat, w.reshape(-1).double())
            counts.index_add_(0, flat, torch.ones_like(flat))
        score = torch.where(counts > 0, reap / counts.clamp(min=1), torch.zeros_like(reap))
        out["mass"][str(layer)] = score.tolist()
        out["counts"][str(layer)] = counts.tolist()
        out["routing_mass"][str(layer)] = mass.tolist()
        out["tokens"][str(layer)] = int(x.shape[0])
        del ex
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        print(json.dumps({"layer": layer, "rows": int(x.shape[0]), "routed_experts": int((counts > 0).sum())}), flush=True)
    out["seconds"] = round(time.time() - t_all, 1)
    a.out.write_text(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
