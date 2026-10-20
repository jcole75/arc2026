#!/usr/bin/env python3
"""KL of each prune level against the reference, from fnx_quality teacher-forced dumps (run locally).

  mc_kl     mean over the reference's own sampled tokens of log p_ref(x) - log p_level(x): a Monte-Carlo estimate
            of KL(ref || level) on the held-out reasoning (exact per token; only the sampling is approximate).
  top20_kl  sum over the reference's top-20 tokens of p_ref (log p_ref - log p_level); a level logprob outside the
            level's own top-20 is bounded by its 20th logprob, so this slightly underestimates.
  argmax    share of positions where both models put the same token first.
  nll_ref / nll_level   mean negative logprob of the trace tokens.
By position bucket too (reasoning depth matters for QSA and pruning alike).

Usage: kl_report.py REF_DIR LEVEL_DIR [LEVEL_DIR ...] [--md] [--exclude=task1,task2]
  (--exclude drops tasks, e.g. ones inside another mask's ranking set: Jack's prune25 usage set has a8c38be5)
  (dirs holding <key>.npz files, e.g. .../working/tf_keep512_bf16 and .../working/tf_keep100_int4)
"""
import sys
from pathlib import Path

import numpy as np

BUCKETS = [(0, 2048), (2048, 8192), (8192, 16384), (16384, 1 << 30)]


def load(d: Path) -> dict:
    return {p.stem: np.load(p) for p in sorted(d.glob("*.npz"))}


def per_item(ref, lvl):
    n = min(len(ref["actual"]), len(lvl["actual"]))
    assert np.array_equal(ref["ids"][:n], lvl["ids"][:n]), "different token streams"
    ra, la = ref["actual"][:n].astype(np.float64), lvl["actual"][:n].astype(np.float64)
    ok = np.isfinite(ra) & np.isfinite(la)
    r_ids, r_lp = ref["top_ids"][:n], ref["top_lp"][:n].astype(np.float64)
    l_ids, l_lp = lvl["top_ids"][:n], lvl["top_lp"][:n].astype(np.float64)
    floor = np.where(np.isfinite(l_lp[:, -1]), l_lp[:, -1], -30.0)
    kl = np.zeros(n)
    for j in range(n):
        lut = dict(zip(l_ids[j].tolist(), l_lp[j].tolist()))
        pr = np.exp(r_lp[j])
        lp_l = np.array([lut.get(t, floor[j]) for t in r_ids[j].tolist()])
        good = r_ids[j] >= 0
        kl[j] = float(np.sum(pr[good] * (r_lp[j][good] - lp_l[good])))
    argmax = (r_ids[:, 0] == l_ids[:, 0])
    return {"pos": np.arange(n), "ok": ok, "mc": ra - la, "kl": kl, "argmax": argmax, "nll_r": -ra, "nll_l": -la}


def summarize(rows, lo=0, hi=1 << 30):
    sel = [(r, (r["pos"] >= lo) & (r["pos"] < hi)) for r in rows]
    n = sum(int(m.sum()) for _, m in sel)
    if not n:
        return None
    cat = lambda k, need_ok=False: np.concatenate([r[k][m & r["ok"]] if need_ok else r[k][m] for r, m in sel])  # noqa: E731
    return {"positions": n, "mc_kl": round(float(cat("mc", True).mean()), 4), "top20_kl": round(float(cat("kl").mean()), 4),
            "argmax": round(float(cat("argmax").mean()), 4), "nll_ref": round(float(cat("nll_r", True).mean()), 4),
            "nll_level": round(float(cat("nll_l", True).mean()), 4)}


def main():
    exclude = {x for a in sys.argv[1:] if a.startswith("--exclude=") for x in a.split("=", 1)[1].split(",")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ref = load(Path(args[0]))
    out = []
    for d in args[1:]:
        lvl = load(Path(d))
        keys = sorted(k for k in set(ref) & set(lvl) if k.split("_")[0] not in exclude)
        rows = [per_item(ref[k], lvl[k]) for k in keys]
        res = {"level": Path(d).name, "items": len(keys), "all": summarize(rows)}
        for lo, hi in BUCKETS:
            res[f"pos_{lo}_{hi if hi < 1 << 30 else 'end'}"] = summarize(rows, lo, hi)
        out.append(res)
    if "--md" in sys.argv:
        print("| level | items | positions | MC KL | top-20 KL | argmax agree | NLL ref | NLL level |")
        print("|---|---|---|---|---|---|---|---|")
        for r in out:
            a = r["all"] or {}
            print(f"| {r['level']} | {r['items']} | {a.get('positions')} | {a.get('mc_kl')} | {a.get('top20_kl')} | "
                  f"{a.get('argmax')} | {a.get('nll_ref')} | {a.get('nll_level')} |")
    else:
        import json
        for r in out:
            print(json.dumps(r))


if __name__ == "__main__":
    main()
