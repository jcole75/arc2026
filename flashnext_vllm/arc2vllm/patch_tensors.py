#!/usr/bin/env python3
"""Overwrite tensors of a safetensors checkpoint in place with same-dtype, same-shape tensors from a patch file.

For the MoE repair (repair_moe.py): the repaired router rows and shared experts go into the pruned checkpoint that
prune_experts.py wrote. Bytes are copied at the target's own data offsets, so headers, sizes and every other tensor
stay byte-identical. A target shard that is a symlink (prune_experts links unchanged shards to the source checkpoint)
is first replaced by a real copy, so the source is never written. Every patch tensor must exist in the checkpoint
with the same dtype and shape.

Usage: patch_tensors.py CKPT_DIR PATCH.safetensors   (writes CKPT_DIR/PATCH_RECEIPT.json)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_raw import read_header, tensor_names  # noqa: E402


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    ckpt, patch = Path(argv[0]), Path(argv[1])
    t0 = time.time()
    weight_map = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    p_header, p_data = read_header(patch)
    names = tensor_names(p_header)
    by_file = defaultdict(list)
    for n in names:
        if n not in weight_map:
            raise KeyError(f"{n}: not in {ckpt.name}'s index")
        by_file[weight_map[n]].append(n)
    copied = []
    with open(patch, "rb") as src:
        for fname, tensors in sorted(by_file.items()):
            path = ckpt / fname
            if path.is_symlink():  # copy-on-write: never write through to the source checkpoint
                real = path.resolve()
                tmp = path.with_name(path.name + ".cow")
                shutil.copy2(real, tmp)
                os.replace(tmp, path)
                copied.append(fname)
            header, data = read_header(path)
            with open(path, "r+b") as dst:
                for n in tensors:
                    pe, te = p_header[n], header[n]
                    if pe["dtype"] != te["dtype"] or list(pe["shape"]) != list(te["shape"]):
                        raise ValueError(f"{n}: patch {pe['dtype']} {pe['shape']} vs checkpoint {te['dtype']} {te['shape']}")
                    a, b = pe["data_offsets"]
                    src.seek(p_data + a)
                    dst.seek(data + te["data_offsets"][0])
                    dst.write(src.read(b - a))
    receipt = {"patch": str(patch), "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
               "tensors": len(names), "files": len(by_file), "copied_from_symlink": copied,
               "seconds": round(time.time() - t0, 1)}
    (ckpt / "PATCH_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
