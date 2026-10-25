#!/usr/bin/env python3
"""Write merged dense tensors (router_kd/sft.py's merged-dense.safetensors: W + scale B A under the checkpoint names) into a checkpoint
directory in place, before requant_dense.py (2026-10-25, FN SFT step).

Every overlay tensor must replace exactly one existing tensor with the same name, dtype and shape, else nothing is written (a silently
unapplied adapter would serve the base model).  Each affected shard is rewritten whole (unaffected tensors copied byte for byte) and replaces
the file or symlink at its path, so a pruned dir's symlinks into the downloaded hybrid never modify the hybrid itself.  The index is
unchanged (names and files stay).  Writes OVERLAY_RECEIPT.json.

usage: apply_dense_overlay.py MODEL_DIR OVERLAY.safetensors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_raw import Writer, read_header, tensor_names  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("overlay", type=Path)
    a = ap.parse_args(argv)
    t0 = time.time()
    ov_header, ov_start = read_header(a.overlay)
    ov_names = tensor_names(ov_header)
    wm = json.loads((a.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [n for n in ov_names if n not in wm]
    if missing:
        raise SystemExit(f"{len(missing)} overlay tensors are not in the checkpoint, e.g. {missing[:3]}")
    by_file = defaultdict(list)
    for n in ov_names:
        by_file[wm[n]].append(n)
    plans = []
    for fname, names in sorted(by_file.items()):
        src = a.model_dir / fname
        header, start = read_header(src)
        for n in names:
            want, got = ov_header[n], header.get(n)
            if got is None or (got["dtype"], got["shape"]) != (want["dtype"], want["shape"]):
                raise SystemExit(f"{n}: overlay {want['dtype']}{want['shape']} vs checkpoint "
                                 f"{None if got is None else (got['dtype'], got['shape'])}")
        plans.append((src, header, start, set(names)))
    replaced = 0
    for src, header, start, names in plans:
        w = Writer()
        for n in tensor_names(header):
            if n in names:
                w.add_copy(n, a.overlay, ov_header, ov_start)
                replaced += 1
            else:
                w.add_copy(n, src.resolve(), header, start)
        meta = header.get("__metadata__")
        w.write(src, meta)   # tmp + rename over the path: replaces a symlink, never its target
    if replaced != len(ov_names):
        raise SystemExit(f"replaced {replaced} of {len(ov_names)} overlay tensors")
    h = hashlib.sha256(a.overlay.read_bytes()).hexdigest()
    receipt = {"overlay": str(a.overlay), "overlay_sha256": h, "tensors": replaced, "files_rewritten": [p[0].name for p in plans],
               "metadata": ov_header.get("__metadata__", {}), "seconds": round(time.time() - t0, 1)}
    (a.model_dir / "OVERLAY_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
