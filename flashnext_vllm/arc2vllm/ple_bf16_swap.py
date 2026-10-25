#!/usr/bin/env python3
"""Swap a served Flash-Next directory's FP8 n-gram PLE table for the BF16 original (A/B of PLE precision, 25 Oct).

The pruned directory (prune_experts.py) symlinks the hybrid's PLE shards and lists their tensors in
model.safetensors.index.json. This script:
  1. downloads the BF16 PLE shards of Qwen/Qwen3.8-Flash-Next (the shards that hold `ple_embedding.ngram_embedding`
     tensors; ~100 GB) into BF16_DIR, unless present;
  2. extracts the PLE tensors into PLE-only safetensors files in MODEL_DIR (the BF16 shards also hold other layer
     weights, which must not be loaded) and points every PLE embedding tensor of the index at them; drops the FP8
     table's scale entries; files that then hold no listed tensor leave the index (vLLM loads index-listed files);
  3. removes `ple_embedding_dtype` from config.json so vLLM allocates the table in the model dtype (with the
     arc2_fnx_plugins ple_bf16 patch for the auto-round quant config).
Refuses if a hybrid PLE shard also holds non-PLE tensors (they would drop out of the index with it).

  python ple_bf16_swap.py MODEL_DIR BF16_DIR [--repo Qwen/Qwen3.8-Flash-Next] [--revision REV] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

PLE_KEY = ".ple_embedding.ngram_embedding.shard_"
MARK = "PLE_BF16_SWAP.json"


def header(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def ple_files(index: dict) -> dict:
    """{shard file: [tensor names]} for the PLE embedding tensors of an index."""
    out = {}
    for name, f in index["weight_map"].items():
        if PLE_KEY in name:
            out.setdefault(f, []).append(name)
    return out


def download(repo: str, revision: str | None, bf16_dir: Path, log=print) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download
    bf16_dir.mkdir(parents=True, exist_ok=True)
    idx_path = Path(hf_hub_download(repo, "model.safetensors.index.json", revision=revision, local_dir=str(bf16_dir)))
    index = json.loads(idx_path.read_text())
    files = sorted(ple_files(index))
    missing = [f for f in files if not (bf16_dir / f).exists()]
    log(f"BF16 PLE: {len(files)} shards, {len(missing)} to download")
    if missing:
        snapshot_download(repo, revision=revision, local_dir=str(bf16_dir), allow_patterns=missing, max_workers=16)
    return index


def swap(model_dir: Path, bf16_dir: Path, bf16_index: dict, dry_run=False, log=print, keep_sources=False) -> dict:
    idx_path = model_dir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    wm = index["weight_map"]
    old = ple_files(index)
    if not old:
        raise SystemExit("no PLE embedding tensors in the model index")
    # every hybrid PLE shard must hold only PLE tensors (weights + scales), else dropping it loses other weights
    for f in old:
        others = [n for n in header(model_dir / f) if PLE_KEY not in n and ".ple_embedding.ngram_embedding." not in n]
        if others:
            raise SystemExit(f"{f} also holds non-PLE tensors ({others[:3]}); refusing to swap")
    new_wm = {n: f for n, f in wm.items() if ".ple_embedding.ngram_embedding." not in n}  # drop FP8 weights + scales
    bf16_wm = bf16_index["weight_map"]
    moved, files = 0, set()
    for n in wm:
        if PLE_KEY in n and n.endswith(".weight"):
            if n not in bf16_wm:
                raise SystemExit(f"{n} not in the BF16 index")
            new_wm[n] = bf16_wm[n]
            files.add(bf16_wm[n])
            moved += 1
    if dry_run:
        log(f"would move {moved} PLE tensors onto {len(files)} BF16 shards, drop {len(wm) - len(new_wm) - 0} entries")
        return {"moved": moved, "files": sorted(files)}
    # The BF16 repo's shards hold the PLE tensors next to other layer weights (BF16 experts, projections), and vLLM
    # loads every tensor of a listed file, so the PLE tensors are extracted into PLE-only files (10-25: a BF16
    # down_proj reached the INT4 MoE layer and the load failed). Each source shard is deleted after extraction.
    from safetensors import safe_open
    from safetensors.torch import save_file
    out_files = {}
    for f in sorted(files):
        src = bf16_dir / f
        out = model_dir / ("ple-bf16-" + f)
        if not out.exists():
            if not src.exists():
                raise SystemExit(f"missing BF16 shard {src}")
            tensors = {}
            with safe_open(str(src), framework="pt") as fh:
                for n in fh.keys():
                    if PLE_KEY in n:
                        tensors[n] = fh.get_tensor(n)
            if not tensors:
                raise SystemExit(f"{f} holds no PLE tensors")
            tmp = out.with_suffix(".tmp")
            save_file(tensors, str(tmp), metadata={"format": "pt"})
            os.replace(tmp, out)
            if not keep_sources:
                src.unlink()
        out_files[f] = out.name
    for n, f in list(new_wm.items()):
        if PLE_KEY in n:
            new_wm[n] = out_files[f]
    files = set(out_files.values())
    # sanity: the extracted tensors are BF16 and 2-D, and the files hold nothing else
    h = header(model_dir / sorted(files)[0])
    if any(PLE_KEY not in k for k in h):
        raise SystemExit("PLE-only file holds other tensors")
    t = next(iter(h.values()))
    if t["dtype"] != "BF16" or len(t["shape"]) != 2:
        raise SystemExit(f"unexpected BF16 PLE tensor {t}")
    index["weight_map"] = new_wm
    idx_path.write_text(json.dumps(index, indent=1) + "\n")
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    removed = []
    for c in (cfg, cfg.get("text_config") or {}):
        if "ple_embedding_dtype" in c:
            removed.append(c.pop("ple_embedding_dtype"))
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    receipt = {"moved": moved, "bf16_files": sorted(files), "dropped_fp8_files": sorted(old), "ple_embedding_dtype_removed": removed,
               "bf16_dir": str(bf16_dir)}
    (model_dir / MARK).write_text(json.dumps(receipt, indent=1) + "\n")
    log(f"swapped {moved} PLE tensors onto {len(files)} BF16 shards; dropped {len(old)} FP8 files; "
        f"ple_embedding_dtype removed: {removed}")
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("bf16_dir", type=Path)
    ap.add_argument("--repo", default="Qwen/Qwen3.8-Flash-Next")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if (a.model_dir / MARK).exists() and not a.dry_run:
        print("already swapped:", (a.model_dir / MARK).read_text()[:200])
        return
    index = download(a.repo, a.revision, a.bf16_dir)
    swap(a.model_dir, a.bf16_dir, index, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
