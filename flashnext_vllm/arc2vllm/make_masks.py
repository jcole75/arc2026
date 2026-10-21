#!/usr/bin/env python3
"""Build arc2-keep-v1 masks from Jack's ARC-2 prune masks (arc-expert-prune-v1, ranked on ARC-2 training routing).

Real masks (ranked): keep320 = Jack's 37.5% cut, keep256 = Jack's 50% cut.
Speed-only masks (for boot / throughput checks; accuracy is meaningless until we have the full ARC-2 ranking):
  keep384_speedonly: drop 128 experts chosen from Jack's bottom-192 set (so still a low-usage cut).
  keep104_speedonly: drop Jack's bottom-256 set plus 152 more chosen deterministically from the top 256.
Jack's lists are sorted by expert ID (not by rank), so "chosen" uses a fixed hash order, not usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N_LAYERS, N_EXPERTS = 48, 512


def jack(path: Path) -> dict[int, set[int]]:
    m = json.loads(path.read_text())
    assert m["format"] == "arc-expert-prune-v1" and m["experts"] == N_EXPERTS
    return {int(k): set(v) for k, v in m["pruned"].items()}


def hash_order(layer: int, ids) -> list[int]:
    return sorted(ids, key=lambda e: hashlib.sha256(f"arc2-vllm:{layer}:{e}".encode()).hexdigest())


def keep_mask(drop: dict[int, set[int]], name: str, note: str, source: str) -> dict:
    keep = {str(l): sorted(set(range(N_EXPERTS)) - drop[l]) for l in range(N_LAYERS)}
    counts = {len(v) for v in keep.values()}
    assert len(counts) == 1, counts
    return {"format": "arc2-keep-v1", "experts": N_EXPERTS, "name": name, "kept_per_layer": counts.pop(),
            "note": note, "source": source, "keep": keep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jack375", type=Path, required=True)
    ap.add_argument("--jack50", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d375, d50 = jack(a.jack375), jack(a.jack50)
    assert all(d375[l] <= d50[l] for l in range(N_LAYERS)), "expected nested masks"
    a.out.mkdir(parents=True, exist_ok=True)
    masks = {
        "keep320_arc2": keep_mask(d375, "keep320_arc2", "Jack's ARC-2 37.5% cut (ranked)", a.jack375.name),
        "keep256_arc2": keep_mask(d50, "keep256_arc2", "Jack's ARC-2 50% cut (ranked)", a.jack50.name),
        "keep384_speedonly": keep_mask({l: set(hash_order(l, d375[l])[:128]) for l in range(N_LAYERS)},
                                       "keep384_speedonly", "SPEED ONLY: 128 of Jack's bottom-192, hash order", a.jack375.name),
        "keep104_speedonly": keep_mask({l: d50[l] | set(hash_order(l, set(range(N_EXPERTS)) - d50[l])[:152])
                                        for l in range(N_LAYERS)},
                                       "keep104_speedonly", "SPEED ONLY: Jack's bottom-256 + 152 by hash order", a.jack50.name),
    }
    for name, m in masks.items():
        p = a.out / f"{name}.json"
        p.write_text(json.dumps(m, separators=(",", ":")) + "\n")
        print(name, m["kept_per_layer"], hashlib.sha256(p.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
