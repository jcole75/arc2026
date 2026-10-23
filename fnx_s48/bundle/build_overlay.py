#!/usr/bin/env python3
"""Describe a pruned + requantized Flash-Next checkpoint as byte ranges of the public hybrid plus a small overlay.

  build_overlay.py HYBRID FINAL MASK OUT [--name k384jack-q4] [--threads 32]

HYBRID  the unchanged W4A16 + FP8-PLE hybrid (what Kaggle mounts read-only)
FINAL   the checkpoint we serve, materialized by prune_experts.py + requant_dense.py from HYBRID
MASK    the prune mask FINAL was built with (maps renumbered experts and router rows back to HYBRID)
OUT     gets fnx_overlay.json (the manifest), overlay-*.safetensors (every FINAL tensor whose bytes are not in
        HYBRID: the INT4-requantized projections), and FINAL's small files (config, tokenizer, receipts)

Every FINAL tensor is hashed and matched to a candidate range of HYBRID (same name, the expert it was renumbered
from, or the router rows the mask kept); a tensor maps to HYBRID only if the sha256 of both are equal, otherwise it
goes to the overlay. Symlinked FINAL files are the HYBRID files themselves. So FINAL == manifest, byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1] / "arc2vllm"):  # the box bundle is flat; in the repo the helpers live in arc2vllm/
    sys.path.insert(0, str(p))
from prune_experts import EXPERT, ROUTER, load_mask, text_config  # noqa: E402
from safetensors_raw import Writer, read_header, row_bytes, tensor_names  # noqa: E402

READ = 16 << 20
SPLIT = 4 << 30  # overlay file size cap


def entries(root: Path) -> dict:
    """name -> (file name, dtype, shape, absolute offset, length) from the index + safetensors headers."""
    wmap = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for fname in sorted(set(wmap.values())):
        header, data = read_header(root / fname)
        for n in tensor_names(header):
            a, b = header[n]["data_offsets"]
            out[n] = (fname, header[n]["dtype"], list(header[n]["shape"]), data + a, b - a)
    missing = set(wmap) - set(out)
    if missing:
        raise ValueError(f"{root}: index names {len(missing)} tensors no file holds, e.g. {sorted(missing)[:2]}")
    return out


def sha(pieces) -> str:
    """sha256 over (path, offset, length) pieces, in order."""
    h = hashlib.sha256()
    for path, off, n in pieces:
        with open(path, "rb", buffering=0) as fh:
            fh.seek(off)
            left = n
            while left:
                b = fh.read(min(READ, left))
                if not b:
                    raise IOError(f"short read {path} @{off}")
                h.update(b)
                left -= len(b)
    return h.hexdigest()


def row_runs(fname, off, entry_shape, dtype, rows):
    """Pieces (fname, offset, length) for the given leading-dim rows, consecutive rows merged."""
    rb = row_bytes({"dtype": dtype, "shape": entry_shape})
    runs = []
    for r in rows:
        start = off + r * rb
        if runs and runs[-1][1] + runs[-1][2] == start:
            runs[-1][2] += rb
        else:
            runs.append([fname, start, rb])
    return [tuple(r) for r in runs]


def candidate(name, final_e, hyb, keep):
    """The HYBRID pieces this FINAL tensor should equal, or None."""
    _, dtype, shape, _, _ = final_e
    m = EXPERT.match(name)
    if m:
        layer, new = int(m["layer"]), int(m["eid"])
        old = f"{m['pre']}{keep[layer][new]}.{m['rest']}"
        h = hyb.get(old)
        return [(h[0], h[3], h[4])] if h and h[1] == dtype and h[2] == shape else None
    r = ROUTER.match(name)
    if r:
        h = hyb.get(name)
        layer = int(r["layer"])
        if h and h[1] == dtype and h[2][1:] == shape[1:] and len(keep[layer]) == shape[0]:
            return row_runs(h[0], h[3], h[2], dtype, keep[layer])
        return None
    h = hyb.get(name)
    return [(h[0], h[3], h[4])] if h and h[1] == dtype and h[2] == shape else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hybrid", type=Path)
    ap.add_argument("final", type=Path)
    ap.add_argument("mask", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="fnx-overlay")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args(argv)
    t0 = time.time()
    hyb_cfg = json.loads((a.hybrid / "config.json").read_text())
    tc = text_config(hyb_cfg)
    keep = load_mask(a.mask, int(tc["num_hidden_layers"]), int(tc["num_experts"]), allow_uneven=True)
    hyb, fin = entries(a.hybrid), entries(a.final)
    hyb_real = {p.name: p.resolve() for p in a.hybrid.glob("*.safetensors")}
    jobs = []
    for name, e in sorted(fin.items()):
        fpath = (a.final / e[0])
        if fpath.is_symlink() and fpath.resolve() == hyb_real.get(e[0]):  # the hybrid file itself
            jobs.append((name, e, [(e[0], e[3], e[4])], "link"))
            continue
        jobs.append((name, e, candidate(name, e, hyb, keep), "hash"))

    def check(job):
        name, e, cand, how = job
        if how == "link":  # the same file: identical by construction (the hybrid's SHA256SUMS covers the file)
            return name, cand, None, "link"
        fsha = sha([(a.final / e[0], e[3], e[4])])
        if cand is None:
            return name, None, fsha, "no_candidate"
        csha = sha([(a.hybrid / f, off, n) for f, off, n in cand])
        return name, (cand if csha == fsha else None), fsha, ("match" if csha == fsha else "differs")

    with ThreadPoolExecutor(a.threads) as ex:
        results = list(ex.map(check, jobs))
    a.out.mkdir(parents=True, exist_ok=True)
    tensors, overlay, stats = [], [], {}
    for name, cand, fsha, how in results:
        e = fin[name]
        stats.setdefault(how, [0, 0])
        stats[how][0] += 1
        stats[how][1] += e[4]
        if cand is None:
            overlay.append(name)
            continue
        tensors.append({"name": name, "dtype": e[1], "shape": e[2], "sha256": fsha,
                        "pieces": [["hybrid", f, off, n] for f, off, n in cand]})
    # overlay files: FINAL's bytes for every tensor HYBRID does not hold
    files, cur, cur_size = [], Writer(), 0
    for name in overlay:
        e = fin[name]
        if cur.items and cur_size + e[4] > SPLIT:
            files.append(cur)
            cur, cur_size = Writer(), 0
        header, data = read_header(a.final / e[0])
        cur.add_copy(name, a.final / e[0], header, data)
        cur_size += e[4]
    if cur.items:
        files.append(cur)
    sources = {"hybrid": {}, "overlay": {}}
    by_name = {r[0]: r for r in results}
    for i, w in enumerate(files):
        fname = f"overlay-{i + 1:05d}-of-{len(files):05d}.safetensors"
        w.write(a.out / fname)
        header, data = read_header(a.out / fname)
        for n in tensor_names(header):
            x, y = header[n]["data_offsets"]
            e = fin[n]
            tensors.append({"name": n, "dtype": e[1], "shape": e[2], "sha256": by_name[n][2],
                            "pieces": [["overlay", fname, data + x, y - x]]})
        sources["overlay"][fname] = (a.out / fname).stat().st_size
    for t in tensors:
        for src, f, _, _ in t["pieces"]:
            if src == "hybrid":
                sources["hybrid"][f] = (a.hybrid / f).stat().st_size
    tensors.sort(key=lambda t: t["name"])
    # re-verify the overlay copies against FINAL
    bad = [t["name"] for t in tensors if t["pieces"][0][0] == "overlay"
           and sha([(a.out / t["pieces"][0][1], t["pieces"][0][2], t["pieces"][0][3])]) != t["sha256"]]
    if bad:
        raise SystemExit(f"overlay copy mismatch: {bad[:3]}")
    for f in sorted(a.final.iterdir()):
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, a.out / f.name)
    manifest = {"format": "fnx_overlay/1", "name": a.name, "built_seconds": round(time.time() - t0, 1),
                "final_tensors": len(fin), "sources": sources, "tensors": tensors,
                "stats": {k: {"tensors": v[0], "gb": round(v[1] / 1e9, 3)} for k, v in stats.items()}}
    (a.out / "fnx_overlay.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    summary = {k: v for k, v in manifest.items() if k not in ("tensors", "sources")}
    summary["overlay_gb"] = round(sum(sources["overlay"].values()) / 1e9, 3)
    summary["hybrid_files"] = len(sources["hybrid"])
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
