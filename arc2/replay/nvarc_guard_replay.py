"""
Author: Claude Opus 5.5 Medium
Date: 15-October-2026
PURPOSE: Offline replay of NVARC candidate selection on saved candidate pools (the bz2 pickles NVARC's
  notebook writes to /kaggle/inference_outputs), with and without Kajetan Schweighofer's symbolic guards
  (transductARC WRITEUP, "Symbolic Guards"). No GPU: it reads each pool, ranks candidates the way the
  public 33.89 notebook does (score_kgmon = the submitted rule, score_full_probmul_3 = the other rule),
  optionally demotes candidates that break a regularity every demo pair of the task shares, then scores
  top-2 against the known answers. Also reports the pool ceiling (right answer anywhere in the pool).
  Guards demote, never delete, so a task always keeps two attempts.
  Inputs: one or more pool dirs, the matching challenges + solutions json. Output: printed table + json.
SRP/DRY check: Pass - ranking getters are copied verbatim from the notebook's arc_decoder.py (cell 4 of
  arc2/kaggle_kernel_public3389/arc2-public3389-plus.ipynb) so the replay matches what Kaggle submits;
  overlap_check.py (11-Oct scratchpad) only re-implemented probmul3 and had no guards.
Usage: python -I nvarc_guard_replay.py --pools DIR [DIR ...] --challenges C.json --solutions S.json [--out r.json]
"""
import argparse
import bz2
import collections
import json
import os
import pickle
from fractions import Fraction

import numpy as np


# ---------------- NVARC ranking (verbatim from the notebook's arc_decoder.py) ----------------
def hashable(g):
    return tuple(map(tuple, np.asarray(g).tolist()))


def getter_full_probmul_3(guesses, baseline=3):
    inf_score = np.sum([baseline - g["beam_score"] for g in guesses])
    aug_score = np.mean([np.sum([baseline - s for s in g["score_aug"]]) for g in guesses])
    return inf_score + aug_score


def getter_kgmon(guesses):
    inf_score = len(guesses)
    aug_score = np.mean([np.mean(g["score_aug"]) for g in guesses])
    return inf_score - aug_score


def rank(samples, getter):
    groups = {}
    for g in samples:
        h = hashable(g["solution"])
        groups.setdefault(h, [[], np.asarray(g["solution"])])[0].append(g)
    scored = sorted(((getter(sc), o) for sc, o in groups.values()), key=lambda x: x[0], reverse=True)
    return [o for _, o in scored]


# ---------------- Symbolic guards (Kajetan's list) ----------------
BG = 0  # ARC background; the writeup's guards use the background colour, which is 0 in nearly all tasks


def colors(a):
    return set(np.unique(a).tolist())


def nonbg_counts(a):
    v, c = np.unique(a, return_counts=True)
    return {int(x): int(n) for x, n in zip(v, c) if x != BG}


def is_crop(out, inp):
    oh, ow = out.shape
    ih, iw = inp.shape
    if oh > ih or ow > iw:
        return False
    for r in range(ih - oh + 1):
        for c in range(iw - ow + 1):
            if np.array_equal(inp[r:r + oh, c:c + ow], out):
                return True
    return False


def derive_guards(train, exclude=()):
    """Each guard is active only if EVERY demo pair satisfies it. Returns list of (name, check(cand, test_in)).
    exclude: guard-name prefixes to leave out (e.g. "drop", whose truth-violation rate on the ARC-AGI-2
    training set is 5% against <=2% for the rest; measured 15-Oct, see LEDGER)."""
    pairs = [(np.asarray(p["input"]), np.asarray(p["output"])) for p in train]
    guards = []
    # 1. fixed size ratio per axis
    for ax, nm in ((0, "ratio_h"), (1, "ratio_w")):
        rs = {Fraction(o.shape[ax], i.shape[ax]) for i, o in pairs}
        if len(rs) == 1:
            r = rs.pop()
            guards.append((nm, lambda c, t, r=r, ax=ax: Fraction(c.shape[ax], t.shape[ax]) == r))
    # 2. identical colour sets of input and output
    if all(colors(i) == colors(o) for i, o in pairs):
        guards.append(("same_colors", lambda c, t: colors(c) == colors(t)))
    # 3. preserved per-colour non-background counts
    if all(nonbg_counts(i) == nonbg_counts(o) for i, o in pairs):
        guards.append(("same_counts", lambda c, t: nonbg_counts(c) == nonbg_counts(t)))
    # 4. output is a crop of the input
    if all(is_crop(o, i) for i, o in pairs):
        guards.append(("crop", lambda c, t: is_crop(c, t)))
    # 5. single non-background output colour
    if all(len(colors(o) - {BG}) == 1 for _, o in pairs):
        guards.append(("single_color", lambda c, t: len(colors(c) - {BG}) == 1))
    # 6. a fixed colour present in every input is dropped from every output
    dropped = set.intersection(*[colors(i) - colors(o) for i, o in pairs])
    for d in dropped:
        guards.append((f"drop_{d}", lambda c, t, d=d: d not in colors(c) or d not in colors(t)))
    # 7. reject all-background / verbatim-input outputs unless a demo does exactly that
    if not any(colors(o) == {BG} for _, o in pairs):
        guards.append(("not_all_bg", lambda c, t: colors(c) != {BG}))
    if not any(i.shape == o.shape and np.array_equal(i, o) for i, o in pairs):
        guards.append(("not_copy", lambda c, t: not (c.shape == t.shape and np.array_equal(c, t))))
    return [(n, f) for n, f in guards if not any(n.startswith(e) for e in exclude)]


def apply_guards(ranked, guards, test_in, stats):
    ok, bad = [], []
    for cand in ranked:
        failed = [n for n, f in guards if not f(cand, test_in)]
        (bad if failed else ok).append(cand)
        for n in failed:
            stats[n] += 1
    return ok + bad  # demote, never drop


# ---------------- replay ----------------
def load_pools(dirs):
    res = collections.defaultdict(list)
    for d in dirs:
        for key in sorted(os.listdir(d)):
            with bz2.BZ2File(os.path.join(d, key)) as f:
                res[key.split(".")[0]].extend(pickle.load(f))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--out")
    ap.add_argument("--exclude", nargs="*", default=[], help="guard-name prefixes to disable, e.g. drop")
    a = ap.parse_args()
    ch, so = json.load(open(a.challenges)), json.load(open(a.solutions))
    pools = load_pools(a.pools)
    tasks = sorted({k.split("_")[0] for k in pools} & set(so))
    getters = {"kgmon": getter_kgmon, "probmul3": getter_full_probmul_3}
    variants = [(g, gd) for g in getters for gd in (False, True)]
    pts = {v: 0.0 for v in variants}
    per_task = {v: {} for v in variants}
    ceiling, guard_hits, n_demoted_right = 0.0, collections.Counter(), 0
    for t in tasks:
        n_out = len(so[t])
        guards = derive_guards(ch[t]["train"], a.exclude)
        for name, _ in guards:
            guard_hits["active:" + name] += 1
        for gname, gd in variants:
            s = 0.0
            for i in range(n_out):
                samples = pools.get(f"{t}_{i}", [])
                ans = np.asarray(so[t][i])
                ranked = rank(samples, getters[gname]) if samples else []
                if gd:
                    stats = collections.Counter()
                    ranked = apply_guards(ranked, guards, np.asarray(ch[t]["test"][i]["input"]), stats)
                    if gname == "kgmon":
                        guard_hits.update(stats)
                if any(c.shape == ans.shape and np.array_equal(c, ans) for c in ranked[:2]):
                    s += 1 / n_out
            pts[(gname, gd)] += s
            per_task[(gname, gd)][t] = s
        # ceiling and "did a guard demote a right answer" (kgmon pools)
        for i in range(n_out):
            ans = np.asarray(so[t][i])
            cands = rank(pools.get(f"{t}_{i}", []), getter_kgmon) if pools.get(f"{t}_{i}") else []
            if any(c.shape == ans.shape and np.array_equal(c, ans) for c in cands):
                ceiling += 1 / n_out
                ti = np.asarray(ch[t]["test"][i]["input"])
                if any(not f(ans, ti) for _, f in guards):
                    n_demoted_right += 1
    print(f"tasks with pools: {len(tasks)}")
    for v in variants:
        print(f"  {v[0]:9s} guards={'on ' if v[1] else 'off'}  points {pts[v]:6.2f}")
    print(f"  pool ceiling (answer anywhere in pool): {ceiling:6.2f}")
    print(f"  right answers that a guard would demote: {n_demoted_right}")
    print("  guard activity:", dict(sorted(guard_hits.items())))
    for g in getters:
        off, on = per_task[(g, False)], per_task[(g, True)]
        ch_ = {t: (off[t], on[t]) for t in tasks if off[t] != on[t]}
        print(f"  {g}: tasks changed by guards: {ch_}")
    if a.out:
        json.dump({"tasks": len(tasks), "ceiling": ceiling, "demoted_right": n_demoted_right,
                   "points": {f"{g}_{'guard' if gd else 'base'}": p for (g, gd), p in pts.items()},
                   "per_task": {f"{g}_{'guard' if gd else 'base'}": d for (g, gd), d in per_task.items()},
                   "guard_activity": dict(guard_hits)}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
