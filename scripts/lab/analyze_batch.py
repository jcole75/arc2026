#!/usr/bin/env python3
"""Summarize lab batch arms: accuracy, cap hits, tokens, truth-seen-in-reasoning, and a repetition score (share of
substantial reasoning lines that repeat an earlier line: re-deriving / looping). Also writes
per-attempt excerpt files for LLM inspection of failures.

usage: analyze_batch.py [ARM ...] [--excerpts DIR]
"""
import gzip, json, sys, statistics as st
from pathlib import Path

B = Path("/media/jcole75/8T/arc2026-runs/lab_single_item/batch")
SOL = {}
for _split in ("evaluation", "training"):
    SOL.update(json.load(open(f"/home/jcole75/arc2026/data/arc-agi-2_{_split}_solutions.json")))


def repetition(text, min_len=40):
    """Share of substantial reasoning lines (>= min_len chars, whitespace-normalized) that repeat an earlier line."""
    seen, rep, n = set(), 0, 0
    for line in text.split("\n"):
        t = " ".join(line.split())
        if len(t) < min_len:
            continue
        n += 1
        if t in seen:
            rep += 1
        seen.add(t)
    return rep / n if n else 0.0


def load(arm):
    return {f"{r['task']}_{r['test_index']}": r for r in (json.load(gzip.open(f, "rt")) for f in sorted((B / arm).glob("*.json.gz")))}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    exdir = sys.argv[sys.argv.index("--excerpts") + 1] if "--excerpts" in sys.argv else None
    arms = [a for a in args if a != exdir] or sorted(p.name for p in B.iterdir() if p.is_dir())
    data = {a: load(a) for a in arms}
    print(f"{'arm':18s} {'n':>3s} {'solved':>6s} {'parsed':>6s} {'cap':>4s} {'mean tok':>8s} {'tok/solve':>9s} {'seen':>4s} {'rep%':>5s}")
    for a, d in data.items():
        if not d:
            continue
        rs = list(d.values()); solved = sum(r["correct"] for r in rs)
        toks = [r.get("completion_tokens") or 0 for r in rs]
        cap = sum(r.get("finish") == "length" for r in rs)
        rep = st.mean(repetition(r["reasoning"]) for r in rs)
        print(f"{a:18s} {len(rs):3d} {solved:6d} {sum(r['parsed'] for r in rs):6d} {cap:4d} {st.mean(toks)/1e3:7.1f}k "
              f"{(sum(toks)/solved/1e3 if solved else float('nan')):8.0f}k {sum(r['truth_seen_in_reasoning'] for r in rs):4d} {100*rep:5.1f}")
    keys = sorted(set().union(*[d.keys() for d in data.values()]))
    print("\nper item (C=correct, w=wrong, L=hit cap, -=missing):")
    print(f"{'item':12s} " + " ".join(f"{a[:14]:>14s}" for a in arms))
    for k in keys:
        cells = []
        for a in arms:
            r = data[a].get(k)
            cells.append("-" if r is None else ("C" if r["correct"] else ("L" if r.get("finish") == "length" else "w"))
                         + f"{(r.get('completion_tokens') or 0)//1000:>4d}k" if r else "-")
        print(f"{k:12s} " + " ".join(f"{c:>14s}" for c in cells))
    if exdir:
        out = Path(exdir); out.mkdir(parents=True, exist_ok=True)
        for a, d in data.items():
            for k, r in d.items():
                if r["correct"]:
                    continue
                R = r["reasoning"]; n = len(R)
                sl = lambda f, w=2500: R[int(f * n):int(f * n) + w]
                txt = (f"ARM {a}  ITEM {k}  finish={r.get('finish')}  completion_tokens={r.get('completion_tokens')}  "
                       f"parsed={r['parsed']}  shape_ok={r.get('shape_ok')}  wrong_cells={r.get('wrong_cells')}  "
                       f"truth_seen_in_reasoning={r['truth_seen_in_reasoning']}  repetition={repetition(R):.1%}  reasoning_chars={n}\n\n"
                       "=== TRUTH (expected output grid, one row per line) ===\n" + "\n".join(json.dumps(row) for row in SOL[r['task']][r['test_index']]) + "\n"
                       f"=== REASONING START ===\n{R[:3000]}\n\n=== REASONING AT 25% ===\n{sl(0.25)}\n\n"
                       f"=== REASONING AT 50% ===\n{sl(0.5)}\n\n=== REASONING AT 75% ===\n{sl(0.75)}\n\n"
                       f"=== REASONING END ===\n{R[-4000:]}\n\n=== REPLY CONTENT ===\n{(r['content'] or '(empty)')[:3000]}\n")
                (out / f"{a}__{k}.txt").write_text(txt)
        print(f"\nexcerpts for failed attempts written to {out}")


if __name__ == "__main__":
    main()
