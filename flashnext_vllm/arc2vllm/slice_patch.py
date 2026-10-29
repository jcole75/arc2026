#!/usr/bin/env python3
"""Carry a MoE repair patch to a smaller mask: the router rows of the experts the new mask keeps, everything else as is.

repair_moe.py writes router rows in ascending expert id of its mask (prune_experts.py's order). For the next pruning
round (a new mask whose kept experts are a subset of the old one per layer), this selects those rows, so the result
patches a checkpoint pruned with the new mask: the "carried" model, the previous round's repair with no new training.
Byte-level (no torch): row ranges are copied as they are.

Usage: slice_patch.py PATCH OLD_MASK NEW_MASK OUT
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_raw import Writer, read_header, tensor_names  # noqa: E402

ROUTER = re.compile(r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.gate\.weight$")


def keep_of(path: Path) -> dict[int, list[int]]:
    return {int(k): sorted(v) for k, v in json.loads(Path(path).read_text())["keep"].items()}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        print(__doc__)
        return 2
    patch, old_mask, new_mask, out = (Path(x) for x in argv)
    old, new = keep_of(old_mask), keep_of(new_mask)
    header, data = read_header(patch)
    w = Writer()
    for n in tensor_names(header):
        m = ROUTER.match(n)
        if not m:
            w.add_copy(n, patch, header, data)
            continue
        layer = int(m["layer"])
        if header[n]["shape"][0] != len(old[layer]):
            raise ValueError(f"{n}: {header[n]['shape'][0]} rows, old mask keeps {len(old[layer])}")
        pos = {e: i for i, e in enumerate(old[layer])}
        missing = [e for e in new[layer] if e not in pos]
        if missing:
            raise ValueError(f"layer {layer}: the new mask keeps experts the old one dropped: {missing[:5]}")
        w.add_rows(n, patch, header, data, [pos[e] for e in new[layer]])
    w.write(out, metadata={"mask": new_mask.name, "sliced_from": patch.name})
    print(json.dumps({"out": str(out), "tensors": len(w.items)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
