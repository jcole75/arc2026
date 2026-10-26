#!/usr/bin/env python3
"""REAP-ranked Flash-Next keep masks from reap_score.py statistics (2026-10-22, moeprune carry-over).

Within a layer, experts are ranked by REAP saliency S_e = reap_e / (count_e + C0): the mean router-weighted output norm
over the tokens routed to e (REAP, arXiv 2510.13999), shrunk toward 0 for rarely routed experts (C0 = --shrink, default
5) so a handful of noisy activations cannot keep an expert. On Qwen3.6-35B-A3B (moeprune PoC) REAP ranking had 4x
lower held-out KL than routing mass at 50 %, and fixed Flash-Next's 50 % collapse in ARC-3's harness.
Super-expert guard: experts whose peak |output| exceeds --super-factor x their layer's median peak (at most
--super-max per layer, largest first) are always kept.
Per-layer counts (same total as a uniform keep-K cut; multiples of --align for EP4):
  uniform    K in every layer
  tau        make_uneven_masks.py's equal-tau allocation on routing mass (front 0)
Writes arc2-keep-v1 masks <out>/keep{K}_reap_{uniform,tau}.json and a report vs a reference mask (default
keep384_jack.json): Jaccard per layer, kept routing-mass share and kept REAP share.
usage: make_reap_masks.py REAP_STATS.json --keep 384,320 --out masks/reap/ [--ref masks/keep384_jack.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_uneven_masks import allocate  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stats", type=Path)
    ap.add_argument("--keep", default="384,320")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=Path(__file__).resolve().parents[1] / "masks/keep384_jack.json")
    ap.add_argument("--shrink", type=float, default=5.0)
    ap.add_argument("--super-factor", type=float, default=10.0)
    ap.add_argument("--super-max", type=int, default=8)
    ap.add_argument("--align", type=int, default=4)
    ap.add_argument("--min-keep", type=int, default=64)
    ap.add_argument("--criteria", default="reap,mass,reapsum",
                    help="within-layer ranking: reap (REAP mean, shrunk), mass (routing mass, the keep384_jack criterion), "
                         "reapsum (sum of gate*||out||: REAP x frequency)")
    a = ap.parse_args(argv)
    st = json.loads(a.stats.read_text())
    E = st["num_experts"]
    layers = sorted(int(l) for l in st["layers"])
    S, mass, reap, protect = {}, {}, {}, {}
    for l in layers:
        d = st["layers"][str(l)]
        S[l] = [r / (c + a.shrink) for r, c in zip(d["reap"], d["count"])]
        mass[l], reap[l] = d["mass"], d["reap"]
        peaks = d["maxabs"]
        med = sorted(peaks)[len(peaks) // 2] or 1e-12
        sup = sorted((e for e in range(E) if peaks[e] > a.super_factor * med), key=lambda e: -peaks[e])[:a.super_max]
        protect[l] = sup
    keyf = {"reap": lambda l, e: S[l][e], "mass": lambda l, e: mass[l][e], "reapsum": lambda l, e: reap[l][e]}
    crits = [c for c in a.criteria.split(",") if c]
    ranked_by = {c: {l: sorted(range(E), key=lambda e: (e not in protect[l], -keyf[c](l, e), -mass[l][e], e)) for l in layers}
                 for c in crits}
    routing = {l: (mass[l], st["layers"][str(l)]["count"]) for l in layers}
    ref = json.loads(a.ref.read_text()) if a.ref and a.ref.exists() else None
    if ref and (ref.get("experts") != E or set(map(int, ref["keep"])) != set(layers)):   # another model (e.g. dots3 vs Flash-Next)
        ref = None
    a.out.mkdir(parents=True, exist_ok=True)
    report = []
    for K in (int(x) for x in a.keep.split(",")):
        counts_sets = {"uniform": [K] * len(layers),
                       "tau": allocate(routing, K * len(layers), 0.0, a.align, a.min_keep, E)}
        for crit, tag in [(c, t) for c in crits for t in counts_sets]:
            counts = counts_sets[tag]
            keep = {str(l): sorted(ranked_by[crit][l][:counts[i]]) for i, l in enumerate(layers)}
            name = f"keep{K}_{crit}_{tag}"
            m = {"format": "arc2-keep-v1", "experts": E, "name": name,
                 "note": f"{crit}-ranked (REAP shrink {a.shrink:g}; super-expert guard x{a.super_factor:g}), {tag} per-layer counts",
                 "source": f"{a.stats.name} (fnx_reap capture, ARC-2 training tasks)",
                 "kept_per_layer": K if tag == "uniform" else counts, "keep": keep}
            p = a.out / f"{name}.json"
            p.write_text(json.dumps(m, separators=(",", ":")) + "\n")
            mshare = [sum(mass[l][e] for e in keep[str(l)]) / (sum(mass[l]) or 1) for l in layers]
            rshare = [sum(reap[l][e] for e in keep[str(l)]) / (sum(reap[l]) or 1) for l in layers]
            r = {"name": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:12],
                 "kept_routing_mass_mean": round(sum(mshare) / len(mshare), 4), "kept_routing_mass_min": round(min(mshare), 4),
                 "kept_reap_share_mean": round(sum(rshare) / len(rshare), 4),
                 "protected_super_experts": sum(len(protect[l]) for l in layers)}
            if ref:
                jac = [len(set(keep[str(l)]) & set(ref["keep"][str(l)])) / len(set(keep[str(l)]) | set(ref["keep"][str(l)]))
                       for l in layers]
                r["jaccard_vs_ref_mean"] = round(sum(jac) / len(jac), 3)
                rm = [sum(mass[l][e] for e in ref["keep"][str(l)]) / (sum(mass[l]) or 1) for l in layers]
                rr = [sum(reap[l][e] for e in ref["keep"][str(l)]) / (sum(reap[l]) or 1) for l in layers]
                r["ref_kept_routing_mass_mean"] = round(sum(rm) / len(rm), 4)
                r["ref_kept_reap_share_mean"] = round(sum(rr) / len(rr), 4)
            report.append(r)
            print(json.dumps(r))
    (a.out / "reap_masks_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
