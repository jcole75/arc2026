"""
Author: Claude Opus 5.5 (Bubba sub-agent, idle-experts-what-they-do)
Date: 29-September-2026
PURPOSE: Answer "what are the experts ARC never uses for?" from the per-domain routing counters
  (drive_domains.py + make_patch_full.py hook, full 512-expert Flash-Next) against the ARC control
  (raw/stats_full_combined.json, same model, same hook, 7.07M tokens of training-game turns).
  Usage measure: rel[L,e] = summed renormalised top-10 router weight / tokens x 512, i.e. an expert's share
  of the layer's routing relative to an average expert (1.0 = average, 0 = never picked).
  Expert sets: ARC-never (0 picks on ARC), ARC-barely (rel_ARC < 0.01), Son-cut (the 128/layer his
  prune384 removed). Outputs (DOMAINS_DIR):
    per_domain_expert_usage.json.gz  rel and pick counts for every domain x layer x expert (+ ARC)
    domain_summary.json           per domain: share of its routing that lands on each expert set,
                                  overall and per layer; # of cut experts it drives to >= average use
    idle_expert_profiles.json     per ARC-never / ARC-barely / Son-cut expert: rel in every domain, top
                                  domains, lift vs ARC and vs its cross-domain median, and a "home"
                                  domain when the evidence floor is met
    arc_adjacent_risk.json        Son-cut experts that ARC-adjacent probes (digit grids, coordinates,
                                  spatial sentences, numeric tables) drive to >= average use
  Evidence floor for naming a domain as an expert's home: >= 50 picks in that domain, rel >= 0.5, and
  rel >= 3 x the expert's median rel across all probe domains.
  Usage: python3 analyze_domains.py STATS_JSON_DIR EXPERT_USAGE_DIR OUT_DIR
SRP/DRY check: Pass - analysis only; reads counters written by the hook (same keys as analyze_full.py).
"""
import glob, json, os, statistics, sys

sdir, eudir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
L, E = 48, 512
GROUP = {
    "lang_": "natural language", "code_": "code", "math_latex": "math/LaTeX", "chem_smiles": "chemistry",
    "poetry": "literary prose/poetry", "fiction": "literary prose/poetry", "legal": "legal/medical prose",
    "medical": "legal/medical prose", "casual_chat": "casual chat (chat template)", "json_data": "JSON/markup",
    "markup": "JSON/markup", "social_emoji": "emoji social posts", "numeric_tables": "ARC-adjacent: numbers",
    "grids_coords": "ARC-adjacent: grids/coords", "image_": "images (vision path)",
    "gridkind_": "ARC-adjacent: grids/coords",
}
ADJ = ["grids_coords", "numeric_tables"]
# Side checks: reported in the domain summary, but kept out of medians / home assignment because they
# re-use another domain's text (English wrapped in the chat template; grids_coords split by kind).
SIDE = ("lang_en_chat", "gridkind_")


def group(d):
    return next(v for k, v in GROUP.items() if d.startswith(k))


def load(path):
    s = json.load(open(path))
    tok = s["tokens"]
    rel = [[s["wsum"][l][e] / tok[l] * E if tok[l] else 0.0 for e in range(E)] for l in range(L)]
    return {"tokens": tok[0], "rel": rel, "count": s["count"]}


arc = load(os.path.join(eudir, "raw/stats_full_combined.json"))
kept = json.load(open(os.path.join(eudir, "son_prune384_kept.json")))["kept"]
cut = {l: sorted(set(range(E)) - set(kept[str(l)])) for l in range(L)}
doms, side = {}, {}
for p in sorted(glob.glob(os.path.join(sdir, "stats_*.json"))):
    d = os.path.basename(p)[6:-5]
    if d.startswith("idle"):
        continue
    (side if d.startswith(SIDE) else doms)[d] = load(p)
names = sorted(doms)
print("domains:", len(names), {d: int(doms[d]["tokens"]) for d in names})

never = {(l, e) for l in range(L) for e in range(E) if arc["count"][l][e] == 0}
barely = {(l, e) for l in range(L) for e in range(E) if arc["rel"][l][e] < 0.01 and (l, e) not in never}
soncut = {(l, e) for l in range(L) for e in cut[l]}
SETS = {"arc_never": never, "arc_barely": barely, "son_cut": soncut}
print({k: len(v) for k, v in SETS.items()}, "never within son_cut:", len(never & soncut), "barely within:", len(barely & soncut))

import gzip
with gzip.open(os.path.join(out, "per_domain_expert_usage.json.gz"), "wt") as f:
    json.dump({"measure": "rel = router-weight share x 512 (1.0 = average expert); count = top-10 picks",
               "arc": {"tokens": arc["tokens"], "rel": arc["rel"], "count": arc["count"]},
               "domains": {d: {"tokens": src[d]["tokens"], "rel": [[round(x, 5) for x in r] for r in src[d]["rel"]],
                               "count": src[d]["count"]} for src in (doms, side) for d in sorted(src)}}, f)

# ---- per-domain summary: how much of each domain's routing lands on the idle sets
summary = {}
allsrc = {"ARC (control)": arc, **doms, **side}
for d, s in allsrc.items():
    row = {"tokens": int(s["tokens"]), "group": "ARC control" if d.startswith("ARC") else group(d)}
    for k, S in SETS.items():
        per_layer = [sum(s["rel"][l][e] for (ll, e) in S if ll == l) / E for l in range(L)]
        row[k + "_weight_share_mean"] = round(sum(per_layer) / L, 5)
        row[k + "_weight_share_per_layer"] = [round(x, 5) for x in per_layer]
        row[k + "_weight_share_max"] = round(max(per_layer), 5)
        row[k + "_worst_layer"] = per_layer.index(max(per_layer))
        row[k + "_experts_at_or_above_average"] = sum(1 for (l, e) in S if s["rel"][l][e] >= 1.0)
        row[k + "_experts_at_or_above_half"] = sum(1 for (l, e) in S if s["rel"][l][e] >= 0.5)
    summary[d] = row
json.dump(summary, open(os.path.join(out, "domain_summary.json"), "w"), indent=1)

# ---- per idle expert profile
profiles = {}
for (l, e) in sorted(never | barely | soncut):
    rels = {d: doms[d]["rel"][l][e] for d in names}
    med = statistics.median(rels.values())
    top = sorted(rels, key=rels.get, reverse=True)[:5]
    homes = [d for d in top if doms[d]["count"][l][e] >= 50 and rels[d] >= 0.5 and rels[d] >= 3 * max(med, 1e-9)]
    profiles[f"{l}:{e}"] = {
        "layer": l, "expert": e, "sets": [k for k, S in SETS.items() if (l, e) in S],
        "arc_rel": round(arc["rel"][l][e], 6), "arc_picks": int(arc["count"][l][e]),
        "median_rel_across_domains": round(med, 5), "max_rel": round(rels[top[0]], 4),
        "top": [{"domain": d, "rel": round(rels[d], 4), "picks": int(doms[d]["count"][l][e]),
                 "lift_vs_median": round(rels[d] / med, 2) if med > 0 else None,
                 "lift_vs_arc": round(rels[d] / arc["rel"][l][e], 1) if arc["rel"][l][e] > 0 else None} for d in top],
        "home": homes[0] if homes else None, "home_group": group(homes[0]) if homes else None,
        "broad": med >= 0.5,  # used at >= half-average by the median domain: a general-purpose expert
    }
json.dump(profiles, open(os.path.join(out, "idle_expert_profiles.json"), "w"), indent=1)

# ---- ARC-adjacent risk
risk = []
for (l, e) in sorted(soncut):
    for d in ADJ:
        if d in doms and doms[d]["rel"][l][e] >= 1.0 and doms[d]["count"][l][e] >= 50:
            risk.append({"layer": l, "expert": e, "domain": d, "rel": round(doms[d]["rel"][l][e], 3),
                         "picks": int(doms[d]["count"][l][e]), "arc_rel": round(arc["rel"][l][e], 4),
                         "en_rel": round(doms["lang_en"]["rel"][l][e], 3) if "lang_en" in doms else None,
                         "median_rel": profiles[f"{l}:{e}"]["median_rel_across_domains"]})
spec = sorted([p for p in profiles.values() if "son_cut" in p["sets"] and p["home"] in ADJ],
              key=lambda p: -p["max_rel"])
risk_summary = {
    "rule": "Son-cut expert at >= average use (rel >= 1, >= 50 picks) in an ARC-adjacent probe",
    "rows": len(risk), "distinct_experts": len({(r["layer"], r["expert"]) for r in risk}),
    "specialists_note": "Son-cut experts whose home domain (evidence floor) is an ARC-adjacent probe",
    "specialists": [{"layer": p["layer"], "expert": p["expert"], "home": p["home"], "max_rel": p["max_rel"],
                     "arc_rel": p["arc_rel"], "median_rel": p["median_rel_across_domains"],
                     "en_rel": round(doms["lang_en"]["rel"][p["layer"]][p["expert"]], 3)} for p in spec],
    "by_kind": {d: {k: summary[d][k] for k in ["tokens", "son_cut_weight_share_mean", "son_cut_weight_share_max",
                                               "son_cut_worst_layer", "son_cut_experts_at_or_above_average"]}
                for d in ADJ + sorted(x for x in side if x.startswith("gridkind_"))},
    "rows_detail": risk,
}
json.dump(risk_summary, open(os.path.join(out, "arc_adjacent_risk.json"), "w"), indent=1)


# ---- console digest for the write-up
def band(l):
    return "0-3" if l < 4 else "4-15" if l < 16 else "16-31" if l < 32 else "32-41" if l < 42 else "42-47"


print("\nDOMAIN: share of routing weight on Son-cut / ARC-never / ARC-barely (mean over layers; worst layer)")
for d in sorted(summary, key=lambda k: -summary[k]["son_cut_weight_share_mean"]):
    r = summary[d]
    print(f"{d:16s} {r['tokens']:>9} cut {100*r['son_cut_weight_share_mean']:5.1f}% (max {100*r['son_cut_weight_share_max']:5.1f}% L{r['son_cut_worst_layer']:2d}) "
          f"never {100*r['arc_never_weight_share_mean']:5.2f}% barely {100*r['arc_barely_weight_share_mean']:5.2f}% "
          f"cut>=avg {r['son_cut_experts_at_or_above_average']:5d} never>=avg {r['arc_never_experts_at_or_above_average']:3d}")
for k in ["arc_never", "arc_barely", "son_cut"]:
    ks = [p for p in profiles.values() if k in p["sets"]]
    from collections import Counter
    homes = Counter(p["home_group"] or ("broad (no single home)" if p["broad"] else "no clear home") for p in ks)
    print(f"\n{k}: {len(ks)} experts; home groups: {homes.most_common()}")
    byband = {}
    for p in ks:
        byband.setdefault(band(p["layer"]), Counter())[p["home_group"] or "none"] += 1
    for b in ["0-3", "4-15", "16-31", "32-41", "42-47"]:
        if b in byband:
            print(f"   layers {b}: {byband[b].most_common(6)}")
print("\nARC-never experts:")
for key, p in profiles.items():
    if "arc_never" in p["sets"]:
        print(f"  L{p['layer']:2d} E{p['expert']:3d} max_rel {p['max_rel']:.3f} home {p['home']} top {[(t['domain'], t['rel'], t['picks']) for t in p['top'][:3]]}")
print("\nARC-adjacent: rows", len(risk), "distinct cut experts", risk_summary["distinct_experts"],
      "specialists", len(spec))
for d, r in risk_summary["by_kind"].items():
    print("  ", d, r)
for p in risk_summary["specialists"][:25]:
    print("   spec", p)
