#!/usr/bin/env python3
"""Identical-copies test from fnx_quality's batchpair mode (run locally).

DUP_DIR holds <key>__r0..r3.npz: 4 copies of one trace sent together. For each trace this prints the top-20 KL and
argmax agreement of copies r1..r3 against r0 (do copies in one batch disagree, i.e. does the result depend on the
request's slot?) and of r0 against the 1-at-a-time pass in C1_DIR (batch shape vs no batch).
Usage: dup_report.py DUP_DIR C1_DIR
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kl_report import per_item  # noqa: E402


def main():
    dup, c1 = Path(sys.argv[1]), Path(sys.argv[2])
    groups = defaultdict(dict)
    for p in sorted(dup.glob("*__r*.npz")):
        key, rep = p.stem.rsplit("__r", 1)
        groups[key][int(rep)] = np.load(p)
    print("| trace | copy vs r0: top-20 KL (argmax) | r0 vs 1-at-a-time: top-20 KL (argmax) |")
    print("|---|---|---|")
    for key, reps in sorted(groups.items()):
        base = reps.get(0)
        cells = []
        for j in sorted(r for r in reps if r):
            row = per_item(base, reps[j])
            cells.append(f"r{j} {row['kl'].mean():.4f} ({row['argmax'].mean():.3f})")
        single = c1 / f"{key}.npz"
        ref = per_item(np.load(single), base) if single.exists() else None
        ref_cell = f"{ref['kl'].mean():.4f} ({ref['argmax'].mean():.3f})" if ref else "-"
        print(f"| {key} | {'; '.join(cells)} | {ref_cell} |")


if __name__ == "__main__":
    main()
