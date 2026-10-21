#!/usr/bin/env python3
"""Per-layer (uneven) Flash-Next keep masks from ARC-2 routing statistics.

Input routing, either format:
  arc2-routing-v1 (our vLLM capture plugin, rank-0 snapshot): {"mass": {layer: [E]}, "counts": {layer: [E]}, ...}
  Jack's C23b routing_final.json: {"splits": {"usage": {layer: {"mass": [E], "counts": [E], ...}}, "heldout": ...}}
Ranking uses the usage split only (training tasks); a held-out split, if given, is only reported.

Allocation (same total as a uniform keep-K cut, so the average expert count and memory match):
  equal-tau  keep expert e of layer l when share_l(e) * w_l >= tau, with share = routing mass / layer mass and one
             global tau, so flat layers keep more and peaked layers fewer. w_l = 1 + front * (1 - l / (L - 1))
             favours early layers (Son: keep more early, cut deep late); front=0 is plain equal-tau.
  Counts are then clamped to [min_keep, max_keep] and rounded to multiples of --align (EP4 needs K % 4 == 0),
  moving whole align-blocks between layers by marginal share until the total matches exactly.
Within a layer the top-K by mass are kept (ties: counts, then lower id).

Writes arc2-keep-v1 masks (with "kept_per_layer" as a list) plus a report comparing kept routing mass with the
uniform cut. Usage:
  make_uneven_masks.py ROUTING.json --keep 104 --front 0,0.5,1 --out masks/ [--heldout HELDOUT.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N_LAYERS, N_EXPERTS = 48, 512


def load_routing(path: Path, split: str = "usage") -> dict[int, tuple[list[float], list[int]]]:
    data = json.loads(path.read_text())
    if "splits" in data:  # Jack's C23b format
        layers = data["splits"][split]
        return {int(l): (v["mass"], v["counts"]) for l, v in layers.items()}
    if data.get("format") == "arc2-routing-v1":
        return {int(l): (data["mass"][l], data["counts"][l]) for l in data["mass"]}
    raise ValueError(f"{path}: unknown routing format")


def ranked(mass: list[float], counts: list[int]) -> list[int]:
    return sorted(range(len(mass)), key=lambda e: (-mass[e], -counts[e], e))


def shares(mass: list[float]) -> list[float]:
    total = sum(mass) or 1.0
    return [m / total for m in mass]


def allocate(routing, total: int, front: float, align: int, min_keep: int, max_keep: int) -> list[int]:
    layers = sorted(routing)
    L = len(layers)
    w = {l: 1.0 + front * (1.0 - i / max(1, L - 1)) for i, l in enumerate(layers)}
    sh = {l: sorted(shares(routing[l][0]), reverse=True) for l in layers}

    def kept_at(tau: float) -> dict[int, int]:
        return {l: sum(1 for s in sh[l] if s * w[l] >= tau) for l in layers}

    lo, hi = 0.0, max(s * w[l] for l in layers for s in sh[l]) * 2
    for _ in range(100):  # bisect tau so the unrounded total matches
        mid = (lo + hi) / 2
        if sum(kept_at(mid).values()) > total:
            lo = mid
        else:
            hi = mid
    k = kept_at(hi)
    k = {l: min(max_keep, max(min_keep, align * round(k[l] / align))) for l in layers}

    def marginal_add(l):  # weighted share of the next align-block a layer would gain
        return sum(sh[l][k[l]:k[l] + align]) * w[l] if k[l] + align <= max_keep else -1.0

    def marginal_drop(l):  # weighted share a layer would lose
        return sum(sh[l][k[l] - align:k[l]]) * w[l] if k[l] - align >= min_keep else float("inf")

    while sum(k.values()) < total:
        best = max(layers, key=marginal_add)
        if marginal_add(best) < 0:
            raise ValueError("every layer is at max_keep")
        k[best] += align
    while sum(k.values()) > total:
        worst = min(layers, key=marginal_drop)
        if marginal_drop(worst) == float("inf"):
            raise ValueError("every layer is at min_keep")
        k[worst] -= align
    if sum(k.values()) != total:
        raise ValueError("cannot hit the total with this align / bounds")
    return [k[l] for l in layers]


def mask_from_counts(routing, counts: list[int]) -> dict[str, list[int]]:
    return {str(l): sorted(ranked(*routing[l])[:counts[l]]) for l in sorted(routing)}


def kept_share(routing, keep: dict[str, list[int]]) -> list[float]:
    out = []
    for l in sorted(routing):
        s = shares(routing[l][0])
        out.append(sum(s[e] for e in keep[str(l)]))
    return out


def summarize(name, routing, heldout, keep) -> dict:
    ks = kept_share(routing, keep)
    rep = {"name": name, "kept_per_layer": [len(keep[str(l)]) for l in sorted(routing)],
           "usage_kept_share_mean": round(sum(ks) / len(ks), 5), "usage_kept_share_min": round(min(ks), 5),
           "usage_kept_share_by_layer": [round(x, 4) for x in ks]}
    if heldout:
        kh = kept_share(heldout, keep)
        rep.update(heldout_kept_share_mean=round(sum(kh) / len(kh), 5), heldout_kept_share_min=round(min(kh), 5),
                   heldout_kept_share_by_layer=[round(x, 4) for x in kh])
    return rep


def build(routing, heldout, keep: int, fronts: list[float], align: int, min_keep: int, max_keep: int, source: str):
    total = keep * len(routing)
    uniform = mask_from_counts(routing, [keep] * len(routing))
    out = {f"keep{keep}_uniform": (uniform, "uniform top-K by ARC-2 usage mass")}
    for f in fronts:
        counts = allocate(routing, total, f, align, min_keep, max_keep)
        tag = f"keep{keep}_tau" + (f"_front{f:g}" if f else "")
        out[tag] = (mask_from_counts(routing, counts), f"equal-tau per-layer allocation, front weight {f:g}")
    masks, report = {}, []
    for name, (keepmap, note) in out.items():
        masks[name] = {"format": "arc2-keep-v1", "experts": N_EXPERTS, "name": name, "note": note, "source": source,
                       "kept_per_layer": [len(keepmap[str(l)]) for l in sorted(routing)], "keep": keepmap}
        report.append(summarize(name, routing, heldout, keepmap))
    return masks, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("routing", type=Path)
    ap.add_argument("--heldout", type=Path, help="a second routing file (or Jack's file, read as split heldout)")
    ap.add_argument("--keep", type=int, required=True, help="average kept experts per layer")
    ap.add_argument("--front", default="0,0.5,1", help="comma list of early-layer weights to build")
    ap.add_argument("--align", type=int, default=4)
    ap.add_argument("--min-keep", type=int, default=32)
    ap.add_argument("--max-keep", type=int, default=N_EXPERTS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    routing = load_routing(a.routing, "usage")
    if len(routing) != N_LAYERS or any(len(m) != N_EXPERTS for m, _ in routing.values()):
        raise ValueError("expected 48 layers x 512 experts")
    heldout = None
    if a.heldout:
        heldout = load_routing(a.heldout, "heldout")
    elif "splits" in json.loads(a.routing.read_text()):
        heldout = load_routing(a.routing, "heldout")
    masks, report = build(routing, heldout, a.keep, [float(x) for x in a.front.split(",")], a.align, a.min_keep,
                          a.max_keep, a.routing.name)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, m in masks.items():
        p = a.out / f"{name}.json"
        p.write_text(json.dumps(m, separators=(",", ":")) + "\n")
        print(name, hashlib.sha256(p.read_bytes()).hexdigest()[:12], m["kept_per_layer"][:6], "...",
              m["kept_per_layer"][-6:])
    (a.out / f"keep{a.keep}_report.json").write_text(json.dumps(report, indent=1) + "\n")
    for r in report:
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("by_layer") and k != "kept_per_layer"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
