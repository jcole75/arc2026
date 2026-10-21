#!/usr/bin/env python3
"""Where does a corrupted row first diverge? Offline report for fnx_quality's probe mode (run locally).

Each pass dir holds the teacher-forced npz per trace (actual / ids / top_*) and layer_dump.npz: per-step row
fingerprints (L2 norm and a fixed random projection) at every site in forward order (L.gdn | L.idx, L.qsa; L.mlp;
L.hs), plus each step's positions, input_ids and query_start_loc. The 4-at-once pass and the 1-at-a-time pass ran on
the same server, so a row's fingerprints differ between them only by batch-shape rounding, except where the
corruption hits.
  1. rows: every dumped row is mapped to (trace, position) by matching its step segment's tokens to the trace ids;
  2. gross rows: positions whose logprob moved by more than --gross nats between the passes;
  3. noise: per site, the 99th percentile of |c4 - c1| / norm over rows of traces with no gross row;
  4. for each corrupted trace, the first c4 step that holds a gross row: that step's batch (traces, query lengths,
     start positions) and, for the trace's rows in it, the first site in forward order whose deviation exceeds
     --factor x that site's noise (median over the rows), and the deviation profile around it.
Usage: probe_report.py C4_DIR C1_DIR [--gross 2] [--factor 20] [--traces k1,k2]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SITE_RX = re.compile(r"^(\d+)\.(gdn|idx|qsa|mlp|hs)\.(norm|proj|sum|cnt)$")
ORDER = {"gdn": 0, "idx": 1, "qsa": 2, "mlp": 3, "hs": 4}


def load_traces(d: Path) -> dict:
    return {p.stem: np.load(p) for p in sorted(d.glob("*.npz")) if p.name != "layer_dump.npz"}


def sites(dump) -> list[tuple[int, str]]:
    out = {(int(m.group(1)), m.group(2)) for k in dump.files if (m := SITE_RX.match(k))}
    return sorted(out, key=lambda s: (s[0], ORDER[s[1]]))


GRAM = 8


def gram_index(arr: np.ndarray) -> dict:
    return {tuple(arr[i:i + GRAM].tolist()): i for i in range(len(arr) - GRAM, -1, -1)}


def map_rows(dump, traces: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per dump row: trace index (-1 if unmatched) and absolute position; plus each trace's offset (trace ids index =
    absolute position + offset). The trace files cover the scored part of each prompt only, after a prefix of a few
    thousand tokens, so the offset is found by an 8-gram lookup of the segment's tokens in every trace."""
    keys = list(traces)
    ids = [traces[k]["ids"].astype(np.int64) for k in keys]
    grams = [gram_index(a) for a in ids]
    pos, tok, step = dump["positions"].astype(np.int64), dump["input_ids"].astype(np.int64), dump["step"]
    qsl, off = dump["qsl"], dump["qsl_off"]
    starts = np.r_[0, np.cumsum(np.bincount(step, minlength=len(off) - 1))]
    tr = np.full(len(pos), -1, dtype=np.int64)
    offsets = {}
    for s in range(len(off) - 1):
        q = qsl[off[s]:off[s + 1]]
        for a, b in zip(q[:-1], q[1:]):
            if b - a < GRAM:
                continue
            r = np.arange(starts[s] + a, starts[s] + b)
            p, t = pos[r], tok[r]
            hit = None
            for j in range(0, len(r) - GRAM + 1, 32):  # anchors: the segment may start inside the unscored prefix
                g = tuple(t[j:j + GRAM].tolist())
                for ti, gi in enumerate(grams):
                    i = gi.get(g)
                    if i is None:
                        continue
                    o = i - int(p[j])
                    pp = p + o
                    inside = (pp >= 0) & (pp < len(ids[ti]))
                    if inside.sum() >= GRAM and np.array_equal(ids[ti][pp[inside]], t[inside]):
                        hit = (ti, o, inside)
                        break
                if hit:
                    break
            if hit:
                ti, o, inside = hit
                tr[r[inside]] = ti
                offsets[ti] = o
    return tr, pos, offsets


def aligned(dump, key: str) -> np.ndarray:
    """A site array aligned to dump rows. Sites missing in some leading steps (vLLM's startup profile forward skips
    the QSA indexer) are shorter than `positions`; their rows are the last ones, so pad the front with NaN."""
    v = dump[key]
    n = len(dump["positions"])
    if len(v) == n:
        return v
    out = np.full(n, np.nan if v.dtype.kind == "f" else -1, dtype=v.dtype if v.dtype.kind == "f" else np.int64)
    out[n - len(v):] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("c4", type=Path)
    ap.add_argument("c1", type=Path)
    ap.add_argument("--gross", type=float, default=2.0)
    ap.add_argument("--factor", type=float, default=20.0)
    ap.add_argument("--traces", default="")
    a = ap.parse_args()
    t4, t1 = load_traces(a.c4), load_traces(a.c1)
    keys = list(t1)
    d4, d1 = np.load(a.c4 / "layer_dump.npz"), np.load(a.c1 / "layer_dump.npz")
    tr4, pos4, offs4 = map_rows(d4, t1)
    tr1, pos1, _ = map_rows(d1, t1)
    print(f"rows mapped: c4 {np.mean(tr4 >= 0):.3f} of {len(tr4)}, c1 {np.mean(tr1 >= 0):.3f} of {len(tr1)}")
    # gross rows per trace (logprob index i ~ position i or i+1: kept as an index, compared with dump positions +-1)
    gross = {}
    for k in keys:
        if k not in t4:
            continue
        x, y = t1[k]["actual"].astype(float), t4[k]["actual"].astype(float)
        n = min(len(x), len(y))
        bad = np.where(np.abs(np.nan_to_num(y[:n] - x[:n])) > a.gross)[0]
        gross[k] = bad
    bad_keys = [k for k in keys if len(gross.get(k, [])) > 3]
    if a.traces:
        bad_keys = [k for k in bad_keys if k in a.traces.split(",")]
    print("gross rows per trace:", {k[:8]: len(v) for k, v in gross.items() if len(v)})
    # c1 row lookup by (trace, position)
    look1 = {(int(t), int(p)): i for i, (t, p) in enumerate(zip(tr1, pos1)) if t >= 0}
    pair = np.array([look1.get((int(t), int(p)), -1) if t >= 0 else -1 for t, p in zip(tr4, pos4)])
    ok = pair >= 0
    site_list = sites(d4)
    clean_traces = {keys.index(k) for k in keys if len(gross.get(k, [])) == 0}
    clean = ok & np.isin(tr4, list(clean_traces))

    def dev(layer, kind):
        if kind == "idx":
            s4, s1 = aligned(d4, f"{layer}.idx.sum"), aligned(d1, f"{layer}.idx.sum")
            c4, c1 = aligned(d4, f"{layer}.idx.cnt"), aligned(d1, f"{layer}.idx.cnt")
            out = np.full(len(tr4), np.nan)
            out[ok] = ((s4[ok] != s1[pair[ok]]) | (c4[ok] != c1[pair[ok]])).astype(float)
            return out
        n4, n1 = aligned(d4, f"{layer}.{kind}.norm").astype(float), aligned(d1, f"{layer}.{kind}.norm").astype(float)
        p4, p1 = aligned(d4, f"{layer}.{kind}.proj").astype(float), aligned(d1, f"{layer}.{kind}.proj").astype(float)
        out = np.full(len(tr4), np.nan)
        den = np.abs(n1[pair[ok]]) + 1e-6
        out[ok] = np.maximum(np.abs(n4[ok] - n1[pair[ok]]), np.abs(p4[ok] - p1[pair[ok]])) / den
        return out

    devs = {s: dev(*s) for s in site_list}
    noise = {s: (np.nanpercentile(v[clean], 99) if clean.any() else np.nan) for s, v in devs.items()}
    print("noise p99 (clean traces), first sites:",
          {f"{l}.{k}": round(float(noise[(l, k)]), 5) for l, k in site_list[:8]})
    step4 = d4["step"]
    qsl, off = d4["qsl"], d4["qsl_off"]
    for k in bad_keys:
        ti = keys.index(k)
        first_bad = int(gross[k][0])
        if ti not in offs4:
            print(f"\n{k}: no dump rows mapped")
            continue
        first_pos = first_bad - offs4[ti]  # absolute prompt position of the first gross logprob
        rows = np.where((tr4 == ti) & ok)[0]
        cand = rows[np.abs(pos4[rows] - first_pos) <= 1]
        if not len(cand):
            print(f"\n{k}: first gross index {first_bad} (position {first_pos}) not in the dump")
            continue
        s = int(step4[cand[0]])
        srows = np.where(step4 == s)[0]
        q = qsl[off[s]:off[s + 1]]
        segs = []
        for a0, b0 in zip(q[:-1], q[1:]):
            if b0 > a0:
                r0 = srows[a0]
                segs.append((keys[tr4[r0]][:8] if tr4[r0] >= 0 else "?", int(b0 - a0), int(pos4[r0])))
        mine = srows[tr4[srows] == ti]
        print(f"\n{k}: first gross logprob index {first_bad} (position {first_pos}); c4 step {s}, "
              f"batch (trace, rows, start pos): {segs}")
        firsts, prof = Counter(), defaultdict(list)
        for r in mine:
            f = None
            for st in site_list:
                v, nz = devs[st][r], noise[st]
                if st[1] == "idx":
                    hit = v == 1.0
                else:
                    hit = np.isfinite(v) and v > max(a.factor * nz, 0.02)
                prof[st].append(v)
                if hit and f is None:
                    f = st
            firsts[f"{f[0]}.{f[1]}" if f else "none"] += 1
        print("  first diverging site over this trace's rows in the step:", firsts.most_common(6))
        top = [s for s, _ in firsts.most_common(1)]
        if top and top[0] != "none":
            l0 = int(top[0].split(".")[0])
            around = [st for st in site_list if l0 - 2 <= st[0] <= l0 + 1]
            print("  median deviation around it (site: median over rows, noise p99):")
            for st in around:
                vals = np.array(prof[st], dtype=float)
                print(f"    {st[0]}.{st[1]}: {np.nanmedian(vals):.4f}  (noise {noise[st]:.5f})")
        # rows of this trace by offset in the step: where in the chunk does it start?
        bad_rows = [int(pos4[r]) - int(pos4[mine[0]]) for r in mine
                    if any(np.isfinite(devs[st][r]) and devs[st][r] > max(a.factor * noise[st], 0.02)
                           for st in site_list if st[1] != "idx")]
        if bad_rows:
            print(f"  rows off at any site: {len(bad_rows)} of {len(mine)}, offsets {min(bad_rows)}..{max(bad_rows)}")


if __name__ == "__main__":
    main()
