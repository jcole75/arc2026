#!/usr/bin/env python3
"""Super-expert check (2026-10-20): a handful of experts produce extreme down-projection output outliers (attention-sink
makers); pruning just those collapses reasoning (Qwen3-30B-A3B AIME24 80 -> 0, "Super Experts" via the user's MoE
pruning brief). Measures each expert's largest |output coordinate| over routed tokens on --n calib traces, flags experts
whose peak exceeds --factor x the median peak of all experts (global; dominated by the last layer, whose outputs are
largest) and x the median peak of its own layer (per-layer), and reports which capture masks drop any of them.
Output: capture/super_experts.json {"flagged": [[layer, expert, maxabs]], "dropped_by": {mask: [[layer, expert]]}}
usage: super_experts.py --model DIR --capture DIR --traces calib.jsonl --challenges C [--n 40] [--factor 10]
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
from gen_client import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--capture", required=True)
ap.add_argument("--traces", required=True); ap.add_argument("--challenges", required=True)
ap.add_argument("--n", type=int, default=40); ap.add_argument("--factor", type=float, default=10.0)
a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
seqs = ml.load_traces(a.traces, tok, build_prompt, json.load(open(a.challenges)))[:a.n]
model = ml.load_text_model(a.model); blocks = ml.install(model); E = blocks[0][1].gate.weight.shape[0]
for li, b in blocks:
    b.arc_stats = ml.new_stats(E); b.arc_stats["maxabs"] = torch.zeros(E, dtype=torch.float64, device="cuda")
with torch.no_grad():
    for s in seqs:
        model.model(input_ids=torch.tensor([s["ids"]], device="cuda"))
peaks = torch.stack([b.arc_stats["maxabs"].cpu() for _, b in blocks])          # [L, E]
med = peaks[peaks > 0].median().item()
flag = [(li, e, peaks[i, e].item()) for i, (li, _) in enumerate(blocks) for e in range(E) if peaks[i, e] > a.factor * med]
flag.sort(key=lambda x: -x[2])
lmed = peaks.clamp_min(1e-12).median(dim=1).values                              # per-layer median peak
flag_layer = [(li, e, peaks[i, e].item(), (peaks[i, e] / lmed[i]).item()) for i, (li, _) in enumerate(blocks)
              for e in range(E) if peaks[i, e] > a.factor * lmed[i]]
out = {"median_peak": med, "factor": a.factor, "flagged": flag, "flagged_per_layer": flag_layer,
       "peaks": peaks.tolist(), "top20": sorted(
    [(li, e, peaks[i, e].item()) for i, (li, _) in enumerate(blocks) for e in range(E)], key=lambda x: -x[2])[:20], "dropped_by": {}}
for fn in sorted(os.listdir(f"{a.capture}/masks")):
    keep = json.load(open(f"{a.capture}/masks/{fn}"))["keep"]
    out["dropped_by"][fn] = [[li, e] for li, e, _ in flag if str(li) in keep and e not in set(keep[str(li)])]
    out.setdefault("dropped_by_per_layer", {})[fn] = [[li, e] for li, e, _, _ in flag_layer
                                                      if str(li) in keep and e not in set(keep[str(li)])]
json.dump(out, open(f"{a.capture}/super_experts.json", "w"), indent=1)
print("median peak", med, "flagged", len(flag), flag[:10])
for fn, d in out["dropped_by"].items():
    print(fn, "drops", len(d), d[:8])
