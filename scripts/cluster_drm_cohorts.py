#!/usr/bin/env python3
"""Reorder a challenges file so consecutive group-size cohorts are clusters of similar tasks.

The DRM cohort runner (balance off) partitions tasks into consecutive triples of the challenge
file order, so reordering is all that is needed. Similarity = cosine of the RAT CodeT5 mean-pooled
embedding (scripts/rat_retrieval_check.embed). Partition: greedy seed (most similar pair + best
third), then pairwise swap local search maximizing total within-cohort similarity.
With --mode anti the objective is negated (maximally dissimilar cohorts, a control).

Usage: cluster_drm_cohorts.py --challenges in.json --out out.json [--group 3] [--mode cluster|anti]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def cohort_score(S, groups):
    return sum(S[a, b] for g in groups for a, b in itertools.combinations(g, 2))


def partition(S, group):
    n = len(S)
    free, groups = set(range(n)), []
    while free:
        if len(free) <= group:
            groups.append(sorted(free)); break
        a, b = max(itertools.combinations(sorted(free), 2), key=lambda p: S[p])
        g = [a, b]
        while len(g) < group:
            g.append(max(free - set(g), key=lambda c: sum(S[c, x] for x in g)))
        groups.append(g); free -= set(g)
    improved = True
    while improved:
        improved = False
        for gi, gj in itertools.combinations(range(len(groups)), 2):
            for x, y in itertools.product(range(len(groups[gi])), range(len(groups[gj]))):
                A, B = groups[gi], groups[gj]
                old = cohort_score(S, [A, B])
                A2, B2 = A.copy(), B.copy()
                A2[x], B2[y] = B[y], A[x]
                if cohort_score(S, [A2, B2]) > old + 1e-9:
                    groups[gi], groups[gj] = A2, B2
                    improved = True
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--mode", choices=["cluster", "anti"], default="cluster")
    ap.add_argument("--model", default="/media/jcole75/8T/arc2026-models/gcs_layerdo/codet5_large_layerdo_encoder_pt")
    args = ap.parse_args()
    import rat_retrieval_check as R
    from src.modules.grid_utils import makeprompt
    ch = json.load(open(args.challenges))
    ids = list(ch)
    E = R.embed([makeprompt(ch[t]) for t in ids], args.model, 4096, 4, "cuda")
    S = E @ E.T
    groups = partition(S if args.mode == "cluster" else -S, args.group)
    order = [ids[i] for g in groups for i in g]
    base = [list(range(i, min(i + args.group, len(ids)))) for i in range(0, len(ids), args.group)]
    pairs = args.group * (args.group - 1) / 2
    report = {"mode": args.mode, "cohorts": [[ids[i] for i in g] for g in groups],
              "mean_within_sim_new": float(cohort_score(S, groups) / (len(groups) * pairs)),
              "mean_within_sim_input_order": float(cohort_score(S, base) / (len(base) * pairs)),
              "mean_all_pairs_sim": float((S.sum() - len(S)) / (len(S) * (len(S) - 1)))}
    Path(args.out).write_text(json.dumps({t: ch[t] for t in order}))
    Path(args.out).with_suffix(".cohorts.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
