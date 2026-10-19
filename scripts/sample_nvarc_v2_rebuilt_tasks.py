#!/usr/bin/env python3
"""Sample distinct puzzles from nvarc-augmented-rebuilt-v2-balanced as ARC task JSON.

Rows are chat lists alternating user(input grid) / assistant(output grid); the final pair is
treated as the test. One augmentation is kept per base puzzle (puzzle_name minus the trailing
-NNN index). ARC-2 training is excluded by default (too easy for the 27B). The dataset already
excludes the 30 holdout30 task ids and 144 exact holdout pair hashes.

Writes <out>/challenges.json (test outputs removed), <out>/solutions.json, <out>/manifest.json.
"""
import argparse
import collections
import glob
import json
import random
from pathlib import Path

import pyarrow.parquet as pq


def grid(text):
    rows = [r for r in text.strip().split("\n") if r]
    g = [[int(c) for c in r] for r in rows]
    if not g or len(g) > 30 or any(len(r) != len(g[0]) or len(r) > 30 for r in g):
        raise ValueError("bad grid")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train-*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-source", type=int, default=60)
    ap.add_argument("--exclude", default="arc2_training")
    ap.add_argument("--min-train", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260930)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    exclude = set(filter(None, args.exclude.split(",")))
    shards = sorted(glob.glob(f"{args.data}/train-*.parquet"))
    rng.shuffle(shards)
    picked = collections.defaultdict(dict)  # source -> base -> task
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for rg in rng.sample(range(pf.num_row_groups), pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                name = row["puzzle_name"]
                source = name.split("-", 1)[0]
                base = name.rsplit("-", 1)[0]
                if source in exclude or base in picked[source] or len(picked[source]) >= args.per_source:
                    continue
                msgs = row["messages"]
                if len(msgs) % 2 or len(msgs) < 2 * (args.min_train + 1):
                    continue
                try:
                    pairs = [{"input": grid(msgs[i]["content"]), "output": grid(msgs[i + 1]["content"])}
                             for i in range(0, len(msgs), 2)]
                except ValueError:
                    continue
                picked[source][base] = {"name": name, "train": pairs[:-1], "test": pairs[-1:]}
            if all(len(v) >= args.per_source for v in picked.values()) and len(picked) >= 8:
                break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    challenges, solutions, meta = {}, {}, collections.Counter()
    for source, tasks in picked.items():
        for base, t in tasks.items():
            tid = f"nv2_{source}_{len(meta) and meta[source]:04d}_{abs(hash(base)) % 10**6:06d}"
            meta[source] += 1
            challenges[tid] = {"train": t["train"], "test": [{"input": p["input"]} for p in t["test"]]}
            solutions[tid] = [p["output"] for p in t["test"]]
    (out / "challenges.json").write_text(json.dumps(challenges))
    (out / "solutions.json").write_text(json.dumps(solutions))
    (out / "manifest.json").write_text(json.dumps({"per_source": dict(meta), "total": len(challenges),
                                                    "exclude": sorted(exclude), "seed": args.seed}, indent=1))
    print(json.dumps(dict(meta)), len(challenges))


if __name__ == "__main__":
    main()
