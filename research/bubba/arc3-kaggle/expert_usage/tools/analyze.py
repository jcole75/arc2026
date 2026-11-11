"""
Author: Claude Opus 5.5 (Bubba sub-agent, arc-expert-usage)
Date: 28-September-2026
PURPOSE: Turn the measurement hook's counters (stats_<tag>.pt, converted to JSON by the caller) into
  per-layer expert rankings and keep lists: ARC keep-320 (a subset of Son's served 384, ranked by
  measured router-weight mass), an ARC keep-384 drawn from all 512 (ranked by the ORIGINAL 512 router
  applied to the pruned model's hidden states - an approximation, see doc), protected outlier
  ("super") experts, and overlaps with Son's mask and the public coding (REAP) mask.
SRP/DRY check: Pass - analysis only; counters come from the server hook in model_eu.py.
"""
import json, sys, math
stats = json.load(open(sys.argv[1]))
son = {int(k): v for k, v in json.load(open(sys.argv[2]))["kept"].items() if k != "mtp"}
reap = {int(k): v for k, v in json.load(open(sys.argv[3])).items()}
out_dir = sys.argv[4]
L, E = 48, 512
S = {k: v for k, v in stats.items()}
tok = S["tokens"]


def rank(vals, pool):
    return sorted(pool, key=lambda e: (-vals[e], e))


protected, keep320, keep384, report = {}, {}, {}, {}
for l in range(L):
    T = tok[l]
    kept = son[l]; cut = sorted(set(range(E)) - set(kept))
    aw, ac = S["act_wsum"][l], S["act_count"][l]
    fw, fc = S["full_wsum"][l], S["full_count"][l]
    oo, lot = S["out_outlier"][l], S["layer_outlier_tokens"][l]
    # Outlier ("super") experts: present in at least half of this layer's extreme-output tokens.
    sup = [e for e in kept if lot >= 10 and oo[e] >= 0.5 * lot]
    # Plus the single most-weighted expert of the layer in the served model, as a cheap guard.
    top = rank(aw, kept)[0]
    prot = sorted(set(sup) | {top})
    protected[l] = prot
    r = rank(aw, kept)
    k320 = list(prot) + [e for e in r if e not in prot]
    keep320[l] = sorted(k320[:320])
    rf = rank(fw, range(E))
    k384 = list(prot) + [e for e in rf if e not in prot]
    keep384[l] = sorted(k384[:384])
    cut_mass = sum(fw[e] for e in cut) / T
    reap_cut = sorted(set(range(E)) - set(reap[l]))
    reap_cut_mass = sum(fw[e] for e in reap_cut) / T
    arc_cut_mass = sum(fw[e] for e in set(range(E)) - set(keep384[l])) / T
    never = sum(1 for e in kept if ac[e] == 0)
    top_rank = {e: i for i, e in enumerate(rf)}
    wanted_cut = [e for e in cut if top_rank[e] < 256]
    report[l] = dict(
        tokens=T,
        full_mass_on_son_cut=round(cut_mass, 4), full_mass_on_reap_cut=round(reap_cut_mass, 4),
        full_mass_on_arc384_cut=round(arc_cut_mass, 4),
        son_cut_in_arc_top256=len(wanted_cut), son_cut_in_arc_top256_ids=wanted_cut,
        arc384_overlap_son=len(set(keep384[l]) & set(kept)), arc384_overlap_reap=len(set(keep384[l]) & set(reap[l])),
        arc320_subset_of_son=set(keep320[l]) <= set(kept),
        served_never_used=never, protected=prot,
        outlier_tokens=lot, layer_out_amax=S["layer_out_amax"][l], gate_mismatch_tokens=S["gate_mismatch"][l],
        top10_served_share=round(sum(sorted(aw[e] for e in kept)[-10:]) / T, 4),
        bottom64_served_share=round(sum(aw[e] for e in r[-64:]) / T, 4),
    )
json.dump({"method": "rank Son's 384 by summed top-10 router weight on ARC training transcripts; protected experts first",
           "keep": {str(l): v for l, v in keep320.items()}}, open(f"{out_dir}/arc_keep320.json", "w"))
json.dump({"method": "rank all 512 by summed top-10 weight of the ORIGINAL 512 router applied to the pruned model's hidden states (approximation); protected experts first",
           "keep": {str(l): v for l, v in keep384.items()}}, open(f"{out_dir}/arc_keep384.json", "w"))
json.dump({str(l): v for l, v in protected.items()}, open(f"{out_dir}/protected_experts.json", "w"))
json.dump({str(l): v for l, v in report.items()}, open(f"{out_dir}/per_layer_report.json", "w"), indent=1)
agg = lambda k: sum(report[l][k] for l in range(L)) / L
print("mean full-router mass on Son cut", round(agg("full_mass_on_son_cut"), 4),
      "| on REAP cut", round(agg("full_mass_on_reap_cut"), 4), "| on ARC-384 cut", round(agg("full_mass_on_arc384_cut"), 4))
print("Son-cut experts in ARC top-256 per layer:", [report[l]["son_cut_in_arc_top256"] for l in range(L)])
print("ARC384 overlap Son:", [report[l]["arc384_overlap_son"] for l in range(L)])
print("ARC384 overlap REAP:", [report[l]["arc384_overlap_reap"] for l in range(L)])
print("served never used:", [report[l]["served_never_used"] for l in range(L)])
print("protected:", {l: protected[l] for l in range(L) if len(protected[l]) > 1})
print("outlier tokens:", [int(report[l]["outlier_tokens"]) for l in range(L)])
print("bottom64 served share:", [report[l]["bottom64_served_share"] for l in range(L)])
print("gate mismatch total:", sum(report[l]["gate_mismatch_tokens"] for l in range(L)), "tokens/layer", tok[0])
