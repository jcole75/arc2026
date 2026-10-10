#!/usr/bin/env python3
"""Score prompt-variant runs (codex_arm.py records): per variant and task split, attempt-1 and pass@2 solves
(attempt 2 = the second guess when it differs) and generated tokens (output_tokens, which include reasoning) by turn kind.
usage: score.py RUNS_DIR [--tasks dev60.json] [VARIANT ...]
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("runs"); ap.add_argument("variants", nargs="*"); ap.add_argument("--tasks")
ap.add_argument("--common", action="store_true", help="only outputs present in every listed variant")
a = ap.parse_args()
keep = set(json.load(open(a.tasks))) if a.tasks else None
names = a.variants or sorted(p.name for p in Path(a.runs).iterdir() if (p / "records.jsonl").exists())


def load(v):
    out = {}
    for r in map(json.loads, open(Path(a.runs) / v / "records.jsonl")):
        if keep and r["task"] not in keep:
            continue
        k = (r["task"], r["test_index"])
        d = out.setdefault(k, {})
        d[r["kind"] if r["kind"] not in ("chain", "joint") else "first"] = r
    return out


data = {v: load(v) for v in names}
keys = set.intersection(*(set(k for k, d in D.items() if "first" in d) for D in data.values())) if a.common else None
print(f"{'variant':24s}{'outputs':>8s}{'a1':>5s}{'pass2':>7s}{'SG+':>5s}{'tools':>6s}{'err':>5s}"
      f"{'gen first':>11s}{'gen SG':>9s}{'gen total':>11s}{'tok/out':>9s}{'in tok':>9s}")
for v, D in data.items():
    ks = [k for k, d in D.items() if "first" in d and (keys is None or k in keys)]
    a1 = sum(D[k]["first"]["correct"] for k in ks)
    sg = [D[k].get("second") for k in ks]
    p2 = sum(D[k]["first"]["correct"] or bool(s and not s["same_as_first"] and s["correct"]) for k, s in zip(ks, sg))
    g = lambda r: (r or {}).get("usage", {}).get("output_tokens", 0) if r else 0
    i = lambda r: (r or {}).get("usage", {}).get("input_tokens", 0) if r else 0
    gf = sum(g(D[k]["first"]) for k in ks); gs = sum(g(s) for s in sg)
    tools = sum(bool(D[k]["first"]["tools"]) + bool(s and s["tools"]) for k, s in zip(ks, sg))
    err = sum(bool(D[k]["first"]["error"]) + bool(s and s["error"]) for k, s in zip(ks, sg))
    it = sum(i(D[k]["first"]) + i(s) for k, s in zip(ks, sg))
    n = max(len(ks), 1)
    print(f"{v:24s}{len(ks):8d}{a1:5d}{p2:7d}{p2 - a1:5d}{tools:6d}{err:5d}{gf:11,d}{gs:9,d}{gf + gs:11,d}{(gf + gs) / n:9,.0f}{it:9,d}")
