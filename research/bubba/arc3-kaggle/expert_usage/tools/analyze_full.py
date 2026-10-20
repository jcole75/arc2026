"""
Author: Claude Opus 5.5 (Bubba sub-agent, two-spark-full-flashnext-expert-count)
Date: 28-September-2026
PURPOSE: Turn the full-model hook's counters (make_patch_full.py; stats_<tag>.pt converted to JSON)
  into per-layer expert rankings and ARC-calibrated keep lists for Flash-Next:
    - REAP saliency per expert = mean over the tokens routed to it of (router weight x ||expert output||)
      (arXiv 2510.13999), measured on the real 512-expert model;
    - keep-384 and keep-320 drawn from all 512 by frequency-weighted REAP saliency (plain REAP as a variant),
      protected experts forced in;
    - protected ("super") experts: in >=half of a layer's extreme-output tokens, or with a peak output
      norm >10x the layer's median expert peak, or the layer's top expert by routed weight;
    - comparisons with Son's prune384 mask, the public coding REAP-384 mask, and this morning's
      workaround (pruned model + original router replay, raw/stats_combined.json).
  Usage: python3 analyze_full.py STATS_FULL.json SON_KEPT.json REAP_KEPT.json OLD_STATS.json OUT_DIR
SRP/DRY check: Pass - analysis only; the pruned-model analysis stays in analyze.py.
"""
import json, sys, statistics

stats = json.load(open(sys.argv[1]))
son = {int(k): v for k, v in json.load(open(sys.argv[2]))["kept"].items() if k != "mtp"}
reap_pub = {int(k): v for k, v in json.load(open(sys.argv[3])).items()}
old = json.load(open(sys.argv[4]))
out = sys.argv[5]
L, E = 48, 512
S = stats


def spearman(a, b):
    ra = {e: i for i, e in enumerate(sorted(range(len(a)), key=lambda e: -a[e]))}
    rb = {e: i for i, e in enumerate(sorted(range(len(b)), key=lambda e: -b[e]))}
    n = len(a)
    return 1 - 6 * sum((ra[e] - rb[e]) ** 2 for e in range(n)) / (n * (n * n - 1))


def ranked(score, pool, tie=None):
    # Explicit tie-break (never-routed experts all score 0): routed weight, then index.
    return sorted(pool, key=lambda e: (-score[e], -(tie[e] if tie else 0), e))


keep384, keep320, protected, report = {}, {}, {}, {}
reapmean384, reapmean320 = {}, {}
for l in range(L):
    T = S["tokens"][l]
    wsum, cnt = S["wsum"][l], S["count"][l]
    sal_n, sal_sum, norm_sum, norm_max = S["sal_n"][l], S["sal_sum"][l], S["norm_sum"][l], S["norm_max"][l]
    # REAP saliency: mean over routed (subsampled) tokens of weight x output norm. Never-routed -> 0.
    reap = [sal_sum[e] / sal_n[e] if sal_n[e] > 0 else 0.0 for e in range(E)]
    # Expected contribution per token (frequency-weighted): the quantity a cut actually removes.
    contrib = [sal_sum[e] / max(S["sal_tokens"][l], 1) for e in range(E)]
    lot, oo = S["layer_outlier_tokens"][l], S["out_outlier"][l]
    peaks = [norm_max[e] for e in range(E) if sal_n[e] > 0]
    med_peak = statistics.median(peaks) if peaks else 0.0
    sup_outlier = [e for e in range(E) if lot >= 10 and oo[e] >= 0.5 * lot]
    sup_norm = [e for e in range(E) if med_peak > 0 and norm_max[e] > 10 * med_peak]
    top = max(range(E), key=lambda e: wsum[e])
    prot = sorted(set(sup_outlier) | set(sup_norm) | {top})
    protected[l] = {"all": prot, "outlier_position": sorted(sup_outlier), "peak_norm": sorted(sup_norm), "top_weight": top}
    # Primary ranking: expected contribution per ARC token = routing frequency x REAP saliency
    # (what a cut actually removes). Plain REAP (mean over routed tokens only) is kept as a variant:
    # on this data it favours rarely-routed experts with large outputs (see doc section 8).
    def keep(score, n, protect=True):
        pr = prot if protect else []
        order = list(pr) + [e for e in ranked(score, range(E), wsum) if e not in pr]
        return sorted(order[:n])
    keep384[l], keep320[l] = keep(contrib, 384), keep(contrib, 320)
    variants = {"reapmean384": keep(reap, 384), "reapmean320": keep(reap, 320),
                "contrib384_noprot": keep(contrib, 384, False), "reapmean384_noprot": keep(reap, 384, False)}
    reapmean384[l], reapmean320[l] = variants["reapmean384"], variants["reapmean320"]
    tot_c = sum(contrib) or 1.0
    tot_w = sum(wsum) or 1.0
    cut = lambda keep: sorted(set(range(E)) - set(keep))
    lost_c = lambda keep: sum(contrib[e] for e in cut(keep)) / tot_c
    lost_w = lambda keep: sum(wsum[e] for e in cut(keep)) / tot_w
    son_cut = cut(son[l])
    rk = {e: i for i, e in enumerate(ranked(reap, range(E)))}
    report[l] = dict(
        tokens=T, saliency_tokens=S["sal_tokens"][l],
        recon_rel_err=S["recon_err_sum"][l] / max(S["recon_ref_sum"][l], 1e-30),
        never_routed=sum(1 for e in range(E) if cnt[e] == 0),
        weight_lost=dict({"son384": lost_w(son[l]), "reap_public384": lost_w(reap_pub[l]),
                          "arc384": lost_w(keep384[l]), "arc320": lost_w(keep320[l])},
                         **{k: lost_w(v) for k, v in variants.items()}),
        contribution_lost=dict({"son384": lost_c(son[l]), "reap_public384": lost_c(reap_pub[l]),
                                "arc384": lost_c(keep384[l]), "arc320": lost_c(keep320[l])},
                               **{k: lost_c(v) for k, v in variants.items()}),
        arc320_overlap_son_subset=len(set(keep320[l]) & set(son[l])),
        arc384_overlap={"son": len(set(keep384[l]) & set(son[l])), "reap_public": len(set(keep384[l]) & set(reap_pub[l]))},
        arc320_outside_son=sorted(set(keep320[l]) - set(son[l])),
        son_cut_in_reap_top256=[e for e in son_cut if rk[e] < 256],
        workaround_vs_true_weight_spearman=spearman(old["full_wsum"][l], wsum),
        workaround_mass_on_son_cut=sum(old["full_wsum"][l][e] for e in son_cut) / max(sum(old["full_wsum"][l]), 1e-30),
        reap_vs_weight_spearman=spearman(reap, wsum),
        reap_vs_contribution_top384_overlap=len(set(ranked(reap, range(E))[:384]) & set(ranked(contrib, range(E))[:384])),
        protected=protected[l],
        outlier_tokens=lot, layer_out_amax=S["layer_out_amax"][l],
        median_peak_norm=med_peak,
    )

meth = ("Frequency-weighted REAP saliency: per expert, sum over ARC tokens routed to it of router weight x "
        "||expert output|| / all tokens (= routing frequency x REAP saliency), measured on the FULL 512-expert "
        "Flash-Next, ARC-3 training-game transcripts only; protected experts forced in; ties by routed weight; "
        "48 main layers only (draft-token layer not measured)")
meth_rm = ("Plain REAP saliency (mean over routed tokens of router weight x ||expert output||, arXiv 2510.13999) on "
           "the FULL 512-expert Flash-Next, ARC-3 training games only; protected experts forced in. VARIANT - "
           "favours rarely-routed experts; the arc_keep*_full.json lists are the recommended ones")
json.dump({"method": meth, "keep": {str(l): v for l, v in keep384.items()}}, open(f"{out}/arc_keep384_full.json", "w"))
json.dump({"method": meth, "keep": {str(l): v for l, v in keep320.items()}}, open(f"{out}/arc_keep320_full.json", "w"))
json.dump({"method": meth_rm, "keep": {str(l): v for l, v in reapmean384.items()}}, open(f"{out}/arc_keep384_full_reapmean.json", "w"))
json.dump({"method": meth_rm, "keep": {str(l): v for l, v in reapmean320.items()}}, open(f"{out}/arc_keep320_full_reapmean.json", "w"))
json.dump({str(l): v for l, v in protected.items()}, open(f"{out}/protected_experts_full.json", "w"), indent=1)
json.dump({str(l): v for l, v in report.items()}, open(f"{out}/per_layer_report_full.json", "w"), indent=1)

m = lambda f: sum(f(report[l]) for l in range(L)) / L
mx = lambda f: max(f(report[l]) for l in range(L))
print("tokens/layer", S["tokens"][0], "saliency tokens/layer", S["sal_tokens"][0])
print("recon rel err mean/max", round(m(lambda r: r["recon_rel_err"]), 5), round(mx(lambda r: r["recon_rel_err"]), 5))
for key in ["son384", "reap_public384", "arc384", "arc320", "reapmean384", "reapmean320", "contrib384_noprot", "reapmean384_noprot"]:
    print(f"{key:15s} weight lost mean {m(lambda r: r['weight_lost'][key]):.4f} max {mx(lambda r: r['weight_lost'][key]):.4f} | "
          f"contribution lost mean {m(lambda r: r['contribution_lost'][key]):.4f} max {mx(lambda r: r['contribution_lost'][key]):.4f}")
print("workaround est. of Son-cut weight (mean)", round(m(lambda r: r["workaround_mass_on_son_cut"]), 4))
print("workaround vs true weight ranking spearman mean/min", round(m(lambda r: r["workaround_vs_true_weight_spearman"]), 3),
      round(min(report[l]["workaround_vs_true_weight_spearman"] for l in range(L)), 3))
print("REAP vs weight ranking spearman mean", round(m(lambda r: r["reap_vs_weight_spearman"]), 3))
print("REAP vs contribution top-384 overlap mean", round(m(lambda r: r["reap_vs_contribution_top384_overlap"]), 1))
print("arc384 overlap Son mean/min", round(m(lambda r: r["arc384_overlap"]["son"]), 1), min(report[l]["arc384_overlap"]["son"] for l in range(L)))
print("arc384 overlap public REAP mean", round(m(lambda r: r["arc384_overlap"]["reap_public"]), 1))
print("arc320 inside Son's 384 per layer mean", round(m(lambda r: r["arc320_overlap_son_subset"]), 1))
print("arc320 experts outside Son's 384 per layer", [len(report[l]["arc320_outside_son"]) for l in range(L)])
print("Son-cut experts in REAP top-256 per layer", [len(report[l]["son_cut_in_reap_top256"]) for l in range(L)])
print("never routed per layer", [report[l]["never_routed"] for l in range(L)])
print("protected per layer", {l: protected[l]["all"] for l in range(L) if len(protected[l]["all"]) > 1})
print("peak-norm supers", {l: protected[l]["peak_norm"] for l in range(L) if protected[l]["peak_norm"]})
