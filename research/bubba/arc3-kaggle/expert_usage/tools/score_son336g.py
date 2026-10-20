"""
Author: Claude Opus 5.5 (Bubba sub-agent, score-son-336g-mask)
Date: 01-October-2026
PURPOSE: Score Son's per-layer "giant336g" cut (son_prune336g_kept.json, recovered by recover_son336g.py)
  on our ARC-3 routing counters from the full 512-expert Flash-Next (raw/stats_full_combined.json), with the
  same definitions as analyze_full.py so the numbers extend the 28-Sep table:
    weight lost       = share of a layer's renormalised top-10 router weight on ARC that lands on cut experts
    contribution lost = same for router weight x expert output norm (frequency-weighted REAP saliency)
  Compares with Son's prune384, ARC keep-384 and ARC keep-320, and with three ARC-chosen references at the
  SAME total number of kept experts as Son's cut (48 x 336 = 16,128):
    arc_soncounts : Son's own per-layer counts, but the ARC-best experts in each layer (selection headroom)
    arc_uniform336: 336 in every layer, ARC-best experts
    arc_alloc     : ARC-optimal per-layer allocation - every expert scored by its share of ITS OWN layer's
                    contribution (dimensionless, so layers with larger output norms do not win by scale),
                    protected experts forced in, then the top 16,128 taken across all layers. This greedy is
                    exactly optimal for "minimise the summed (= mean) per-layer contribution lost at a fixed
                    total". It is a routing-mass optimum, NOT a measured quality optimum.
  Also: protected experts kept/cut, cut experts ARC uses at >= half an average expert's rate, pass-1 vs
  pass-2 stability, per-layer allocation vs where cuts cost most, and (domain probe,
  domains/per_domain_expert_usage.json.gz) how much digit-row / grid / coordinate / numeric-table routing
  lands on the cut, vs the 384 cut, plus the grids/numbers specialists (home rule of analyze_domains.py).
  Usage: python3 score_son336g.py EXPERT_USAGE_DIR
  Writes: son336g_score.json, arc_alloc336_full.json (the ARC-optimal allocation list).
SRP/DRY check: Pass - analysis only; reuses analyze_full.py's saliency/loss definitions and tie-break and
  analyze_domains.py's rel measure and home rule rather than new ones; reads lists those tools wrote.
"""
import gzip, json, statistics, sys

eu = sys.argv[1]
L, E = 48, 512
J = lambda p: json.load(open(f"{eu}/{p}"))
S = J("raw/stats_full_combined.json")
P1, P2 = J("raw/stats_full_v1.json"), J("raw/stats_full_v2.json")
son336 = {int(k): v for k, v in J("son_prune336g_kept.json")["kept"].items() if k != "mtp"}
son384 = {int(k): v for k, v in J("son_prune384_kept.json")["kept"].items() if k != "mtp"}
arc384 = {int(k): v for k, v in J("arc_keep384_full.json")["keep"].items()}
arc320 = {int(k): v for k, v in J("arc_keep320_full.json")["keep"].items()}
prot = {int(k): v for k, v in J("protected_experts_full.json").items()}
counts = [len(son336[l]) for l in range(L)]
TOTAL = sum(counts)

wsum = S["wsum"]
contrib = [[S["sal_sum"][l][e] / max(S["sal_tokens"][l], 1) for e in range(E)] for l in range(L)]
tot_w = [sum(wsum[l]) or 1.0 for l in range(L)]
tot_c = [sum(contrib[l]) or 1.0 for l in range(L)]
cshare = [[contrib[l][e] / tot_c[l] for e in range(E)] for l in range(L)]   # share of own layer's contribution
wshare = [[wsum[l][e] / tot_w[l] for e in range(E)] for l in range(L)]
rel = [[wsum[l][e] / S["tokens"][l] * E for e in range(E)] for l in range(L)]  # 1.0 = average expert


def ranked(l, score):
    # analyze_full.py's tie-break: score, then routed weight, then index
    return sorted(range(E), key=lambda e: (-score[e], -wsum[l][e], e))


def best(l, n):
    pr = prot[l]["all"]
    order = list(pr) + [e for e in ranked(l, contrib[l]) if e not in pr]
    return sorted(order[:n])


# ---- ARC references at the same total
arc_soncounts = {l: best(l, counts[l]) for l in range(L)}
arc_uniform = {l: best(l, TOTAL // L) for l in range(L)}
forced = {(l, e) for l in range(L) for e in prot[l]["all"]}
pool = sorted(((l, e) for l in range(L) for e in range(E) if (l, e) not in forced),
              key=lambda t: (-cshare[t[0]][t[1]], -wshare[t[0]][t[1]], t[0], t[1]))
chosen = forced | set(pool[:TOTAL - len(forced)])
arc_alloc = {l: sorted(e for (ll, e) in chosen if ll == l) for l in range(L)}
assert sum(len(v) for v in arc_alloc.values()) == TOTAL
# variant: same greedy on router-weight share (no output norms), for the weight-lost column
pool_w = sorted(((l, e) for l in range(L) for e in range(E) if (l, e) not in forced),
                key=lambda t: (-wshare[t[0]][t[1]], t[0], t[1]))
chosen_w = forced | set(pool_w[:TOTAL - len(forced)])
arc_alloc_w = {l: sorted(e for (ll, e) in chosen_w if ll == l) for l in range(L)}

MASKS = {"son336g": son336, "son384": son384, "arc384": arc384, "arc320": arc320,
         "arc_soncounts": arc_soncounts, "arc_uniform336": arc_uniform, "arc_alloc": arc_alloc,
         "arc_alloc_weight": arc_alloc_w}
cutset = lambda keep, l: set(range(E)) - set(keep[l])
lost_w = lambda keep, l, st=None: (sum((st or S)["wsum"][l][e] for e in cutset(keep, l)) / (sum((st or S)["wsum"][l]) or 1.0))
lost_c = lambda keep, l: sum(contrib[l][e] for e in cutset(keep, l)) / tot_c[l]


def spearman(a, b):
    def rk(x):
        o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rk(a), rk(b); n = len(a); ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


summary = {}
for name, keep in MASKS.items():
    w = [lost_w(keep, l) for l in range(L)]
    c = [lost_c(keep, l) for l in range(L)]
    summary[name] = {
        "kept_total": sum(len(keep[l]) for l in range(L)),
        "kept_per_layer": [len(keep[l]) for l in range(L)],
        "weight_lost_mean": sum(w) / L, "weight_lost_max": max(w), "weight_lost_worst_layer": w.index(max(w)),
        "contribution_lost_mean": sum(c) / L, "contribution_lost_max": max(c), "contribution_lost_worst_layer": c.index(max(c)),
        "weight_lost_per_layer": w, "contribution_lost_per_layer": c,
        "weight_lost_mean_pass1": sum(lost_w(keep, l, P1) for l in range(L)) / L,
        "weight_lost_mean_pass2": sum(lost_w(keep, l, P2) for l in range(L)) / L,
        "protected_cut": sorted([l, e] for l in range(L) for e in prot[l]["all"] if e not in keep[l]),
        "cut_at_or_above_half_average": sum(1 for l in range(L) for e in cutset(keep, l) if rel[l][e] >= 0.5),
        "cut_at_or_above_average": sum(1 for l in range(L) for e in cutset(keep, l) if rel[l][e] >= 1.0),
        "cut_at_or_above_half_average_per_layer": [sum(1 for e in cutset(keep, l) if rel[l][e] >= 0.5) for l in range(L)],
    }

# ---- Son's 336g vs his 384 and vs the ARC lists
n_prot = sum(len(prot[l]["all"]) for l in range(L))
prot384cut = [(l, e) for l, e in map(tuple, summary["son384"]["protected_cut"])]
vs = {
    "protected_total": n_prot,
    "protected_kept_by_son336g": n_prot - len(summary["son336g"]["protected_cut"]),
    "protected_kept_by_son384": n_prot - len(prot384cut),
    "protected_cut_by_384_restored_in_336g": sorted([l, e] for (l, e) in prot384cut if e in son336[l]),
    "peak_norm_protected_kept": {str(l): [e in son336[l] for e in prot[l]["peak_norm"]] for l in range(L) if prot[l]["peak_norm"]},
    "outlier_position_protected": {str(l): {"n": len(prot[l]["outlier_position"]),
                                             "kept_336g": sum(1 for e in prot[l]["outlier_position"] if e in son336[l]),
                                             "kept_384": sum(1 for e in prot[l]["outlier_position"] if e in son384[l])}
                                    for l in range(L) if prot[l]["outlier_position"]},
    "son336g_outside_son384_per_layer": [len(set(son336[l]) - set(son384[l])) for l in range(L)],
    "son336g_overlap_arc_soncounts_per_layer": [len(set(son336[l]) & set(arc_soncounts[l])) for l in range(L)],
    "son336g_overlap_arc_alloc_per_layer": [len(set(son336[l]) & set(arc_alloc[l])) for l in range(L)],
    "never_routed_kept_by_son336g": sum(1 for l in range(L) for e in son336[l] if S["count"][l][e] == 0),
    "worst_cut_experts": sorted(([l, e, round(rel[l][e], 3)] for l in range(L) for e in cutset(son336, l)),
                                key=lambda t: -t[2])[:15],
}
# what a uniform cut costs per layer (how "expensive" each layer is on our data), vs where Son spent experts
cost320 = summary["arc320"]["contribution_lost_per_layer"]
cost336 = summary["arc_uniform336"]["contribution_lost_per_layer"]
alloc_counts = summary["arc_alloc"]["kept_per_layer"]
vs["allocation"] = {
    "son_counts": counts, "arc_alloc_counts": alloc_counts, "arc_alloc_weight_counts": summary["arc_alloc_weight"]["kept_per_layer"],
    "spearman_son_counts_vs_arc_alloc_counts": spearman(counts, alloc_counts),
    "spearman_son_counts_vs_uniform336_cost": spearman(counts, cost336),
    "spearman_son_counts_vs_arc320_cost": spearman(counts, cost320),
    "band_mean_counts": {b: {"son": sum(counts[l] for l in ls) / len(ls), "arc_alloc": sum(alloc_counts[l] for l in ls) / len(ls),
                             "son_contribution_lost": sum(summary["son336g"]["contribution_lost_per_layer"][l] for l in ls) / len(ls),
                             "son384_contribution_lost": sum(summary["son384"]["contribution_lost_per_layer"][l] for l in ls) / len(ls),
                             "arc_alloc_contribution_lost": sum(summary["arc_alloc"]["contribution_lost_per_layer"][l] for l in ls) / len(ls)}
                         for b, ls in {"0-3": range(0, 4), "4-15": range(4, 16), "16-31": range(16, 32),
                                       "32-41": range(32, 42), "42-47": range(42, 48)}.items()},
}

# ---- domain probe: ARC-adjacent text on the cut, 336g vs 384
D = json.load(gzip.open(f"{eu}/domains/per_domain_expert_usage.json.gz"))["domains"]
SIDE = ("lang_en_chat", "gridkind_")
names = sorted(d for d in D if not d.startswith(SIDE))
ADJ = ["grids_coords", "numeric_tables"]


def cut_share(dom, keep):
    per = [sum(D[dom]["rel"][l][e] for e in cutset(keep, l)) / E for l in range(L)]
    return {"mean": sum(per) / L, "max": max(per), "worst_layer": per.index(max(per)), "per_layer": [round(x, 5) for x in per]}


def home(l, e):
    rels = {d: D[d]["rel"][l][e] for d in names}
    med = statistics.median(rels.values())
    top = sorted(rels, key=rels.get, reverse=True)[:5]
    hs = [d for d in top if D[d]["count"][l][e] >= 50 and rels[d] >= 0.5 and rels[d] >= 3 * max(med, 1e-9)]
    return (hs[0] if hs else None), rels


probe = {}
for dom in ["gridkind_dense", "gridkind_coords", "gridkind_prose", "gridkind_spaced", "grids_coords", "numeric_tables",
            "math_latex", "code_python", "lang_en", "lang_zh", "image_photos", "image_text", "casual_chat"]:
    a, b = cut_share(dom, son336), cut_share(dom, son384)
    c = cut_share(dom, arc_alloc)
    probe[dom] = {"son336g": a, "son384": b, "arc_alloc": c, "ratio_336g_over_384": a["mean"] / b["mean"] if b["mean"] else None}
arc_ratio = summary["son336g"]["weight_lost_mean"] / summary["son384"]["weight_lost_mean"]
spec = {"son336g": [], "son384": []}
for name, keep in (("son336g", son336), ("son384", son384)):
    for l in range(L):
        for e in sorted(cutset(keep, l)):
            h, rels = home(l, e)
            if h in ADJ:
                spec[name].append({"layer": l, "expert": e, "home": h, "rel_home": round(rels[h], 3), "arc_rel": round(rel[l][e], 4)})
s336 = {(x["layer"], x["expert"]) for x in spec["son336g"]}
s384 = {(x["layer"], x["expert"]) for x in spec["son384"]}
new_spec = sorted([x for x in spec["son336g"] if (x["layer"], x["expert"]) not in s384], key=lambda x: -x["rel_home"])
domain = {
    "cut_share": probe, "arc_weight_lost_ratio_336g_over_384": arc_ratio,
    "average_cut_per_layer": {"son336g": E - TOTAL / L, "son384": 128, "ratio": (E - TOTAL / L) / 128},
    "specialists_cut": {"son384": len(s384), "son336g": len(s336), "in_both": len(s336 & s384),
                        "restored_in_336g": len(s384 - s336), "newly_cut_in_336g": len(s336 - s384),
                        "son336g_by_home": {h: sum(1 for x in spec["son336g"] if x["home"] == h) for h in ADJ},
                        "son384_by_home": {h: sum(1 for x in spec["son384"] if x["home"] == h) for h in ADJ},
                        "newly_cut_arc_rel_at_or_above_half": sum(1 for x in new_spec if x["arc_rel"] >= 0.5),
                        "newly_cut_arc_rel_at_or_above_tenth": sum(1 for x in new_spec if x["arc_rel"] >= 0.1),
                        "newly_cut_per_layer": [sum(1 for x in new_spec if x["layer"] == l) for l in range(L)],
                        "newly_cut_top": new_spec[:20]},
}

json.dump({"total_kept": TOTAL, "summary": summary, "son336g_vs": vs, "domain_probe": domain}, open(f"{eu}/son336g_score.json", "w"), indent=1)
json.dump({
    "method": ("ARC-optimal per-layer allocation at Son's 336g total (48 x 336 = 16,128 kept): every expert scored by its "
               "share of its own layer's frequency-weighted REAP contribution (sum over ARC tokens of router weight x "
               "||expert output||, divided by the layer total - dimensionless across layers), protected experts forced in, "
               "top 16,128 taken across all 48 layers. Exactly minimises the mean per-layer contribution lost at that "
               "total. Routing-mass optimum on ARC-3 training-game transcripts (full 512-expert Flash-Next, 7.07M tokens); "
               "NOT a measured quality optimum and untested in play. 48 main layers only (draft-token layer not measured)."),
    "total_kept": TOTAL, "kept_per_layer": alloc_counts,
    "contribution_lost_mean": summary["arc_alloc"]["contribution_lost_mean"],
    "weight_lost_mean": summary["arc_alloc"]["weight_lost_mean"],
    "keep": {str(l): arc_alloc[l] for l in range(L)}}, open(f"{eu}/arc_alloc336_full.json", "w"))

# ---- console digest
pc = lambda x: f"{100 * x:5.2f}%"
print("total kept", TOTAL, "protected", n_prot)
for k, r in summary.items():
    print(f"{k:16s} kept {r['kept_total']:6d} | weight lost {pc(r['weight_lost_mean'])} (worst {pc(r['weight_lost_max'])} L{r['weight_lost_worst_layer']}) "
          f"| contribution lost {pc(r['contribution_lost_mean'])} (worst {pc(r['contribution_lost_max'])} L{r['contribution_lost_worst_layer']}) "
          f"| p1 {pc(r['weight_lost_mean_pass1'])} p2 {pc(r['weight_lost_mean_pass2'])} | prot cut {len(r['protected_cut'])} "
          f"| cut>=half {r['cut_at_or_above_half_average']} cut>=avg {r['cut_at_or_above_average']}")
for k in ["protected_total", "protected_kept_by_son336g", "protected_kept_by_son384", "protected_cut_by_384_restored_in_336g",
          "peak_norm_protected_kept", "outlier_position_protected", "son336g_outside_son384_per_layer", "never_routed_kept_by_son336g", "worst_cut_experts"]:
    print(k, vs[k])
print("son336g protected cut", summary["son336g"]["protected_cut"])
print("overlap son336g with ARC-best at Son's counts (kept / count):", [f"{a}/{b}" for a, b in zip(vs["son336g_overlap_arc_soncounts_per_layer"], counts)])
print("allocation", {k: v for k, v in vs["allocation"].items() if k.startswith("spearman")})
print("bands", json.dumps(vs["allocation"]["band_mean_counts"], indent=1))
print("layer | son kept | arc_alloc kept | son336 w/c lost | son384 w/c | arc384 c | arc320 c | arc_soncounts c | arc_alloc c | cut>=half")
for l in range(L):
    g = lambda n, k: 100 * summary[n][k][l]
    print(f"{l:2d} | {counts[l]} | {alloc_counts[l]} | {g('son336g','weight_lost_per_layer'):.1f}/{g('son336g','contribution_lost_per_layer'):.1f} | "
          f"{g('son384','weight_lost_per_layer'):.1f}/{g('son384','contribution_lost_per_layer'):.1f} | {g('arc384','contribution_lost_per_layer'):.1f} | "
          f"{g('arc320','contribution_lost_per_layer'):.1f} | {g('arc_soncounts','contribution_lost_per_layer'):.1f} | {g('arc_alloc','contribution_lost_per_layer'):.1f} | "
          f"{summary['son336g']['cut_at_or_above_half_average_per_layer'][l]}")
print("ARC ratio 336g/384 weight lost", round(arc_ratio, 2), "| cut-count ratio", round((E - TOTAL / L) / 128, 3))
for dom, r in probe.items():
    print(f"{dom:16s} 336g {pc(r['son336g']['mean'])} (worst {pc(r['son336g']['max'])} L{r['son336g']['worst_layer']}) | 384 {pc(r['son384']['mean'])} "
          f"(worst {pc(r['son384']['max'])} L{r['son384']['worst_layer']}) | x{r['ratio_336g_over_384']:.2f} | arc_alloc {pc(r['arc_alloc']['mean'])}")
print("specialists", {k: v for k, v in domain["specialists_cut"].items() if k != "newly_cut_top"})
for x in new_spec[:12]:
    print("  new spec", x)
