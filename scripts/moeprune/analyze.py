#!/usr/bin/env python3
"""Tabulate moeprune eval arms (2026-10-20): accuracy, paired difference vs a reference arm (sign test on discordant
tasks), accuracy on the "base-solvable" subset (tasks the J1 screening solved at least once in 4 samples), mean
completion tokens, cap-hit rate.
usage: analyze.py ARM_DIR [ARM_DIR ...] --ref ARM_DIR [--screen J1/evalcand.jsonl] [--md]
Each ARM_DIR holds evalcand.jsonl (gen_client.py records, 1 sample per task).
"""
import argparse, json, math, os


def load(d):
    r = {}
    for l in open(os.path.join(d, "evalcand.jsonl")):
        x = json.loads(l); r[x["task"]] = x
    return r


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="+"); ap.add_argument("--ref", required=True); ap.add_argument("--screen", default=None)
ap.add_argument("--md", action="store_true")
a = ap.parse_args()
ref = load(a.ref)
solv = None
if a.screen:
    s = {}
    for l in open(a.screen):
        x = json.loads(l); s[x["task"]] = s.get(x["task"], False) or x["correct"]
    solv = {t for t, v in s.items() if v}
rows = []
for d in a.arms:
    r = load(d); common = sorted(set(r) & set(ref))
    acc = sum(r[t]["correct"] for t in common) / max(1, len(common))
    b = sum(r[t]["correct"] and not ref[t]["correct"] for t in common)
    c = sum(ref[t]["correct"] and not r[t]["correct"] for t in common)
    sub = [t for t in common if solv is None or t in solv]
    rows.append({"arm": os.path.basename(d.rstrip("/")), "n": len(common), "acc": acc,
                 "d_vs_ref": acc - sum(ref[t]["correct"] for t in common) / max(1, len(common)), "gain": b, "loss": c,
                 "p": sign_p(b, c), "acc_solvable": sum(r[t]["correct"] for t in sub) / max(1, len(sub)), "n_solvable": len(sub),
                 "tok": sum(r[t]["completion_tokens"] for t in common) / max(1, len(common)),
                 "cap": sum(r[t]["finish"] == "length" for t in common) / max(1, len(common))})
if a.md:
    print("| arm | n | acc | vs ref | +/- | p | acc (base-solvable) | mean tokens | cap hits |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for x in rows:
        print(f"| {x['arm']} | {x['n']} | {x['acc']:.3f} | {x['d_vs_ref']:+.3f} | {x['gain']}/{x['loss']} | {x['p']:.2g} | "
              f"{x['acc_solvable']:.3f} ({x['n_solvable']}) | {x['tok']:.0f} | {x['cap']:.1%} |")
else:
    for x in rows:
        print(json.dumps(x))
