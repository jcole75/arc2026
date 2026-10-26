#!/usr/bin/env python3
"""Prune routed experts from a (split) GGUF of a DeepSeek-style MoE (dots3note, deepseek2/3, ...) without re-quantizing.

llama.cpp stores each layer's routed experts as one stacked tensor (ggml ne = [in, out, n_expert]), so expert e's quantized
blocks are a contiguous slice along the slowest axis. Pruning keeps those slices for the kept experts in every
blk.N.ffn_{gate,up,down}_exps tensor, the matching rows of the router blk.N.ffn_gate_inp ([n_embd, n_expert]) and of the
selection bias blk.N.exp_probs_b, and sets <arch>.expert_count = K. Everything else (shared experts, attention, the DSA
indexer, norms, embeddings, the MTP/nextn layer) is copied byte for byte, and the importance-matrix calibrated quant blocks
of the kept experts are untouched. llama.cpp needs a uniform count, so every MoE layer keeps exactly K experts.

Masks: --keep K ranks each layer's experts by the GGUF's own exp_probs_b (aux-loss-free balancing raises the bias of
under-used experts, so the lowest bias is the most used; a speed/size proxy, not REAP), or --mask JSON gives
{"<layer>": [kept expert ids], ...} (e.g. from REAP scores) with the same K in every layer.

  python gguf_prune_experts.py IN-00001-of-0000N.gguf OUT.gguf --keep 160
  python gguf_prune_experts.py IN.gguf OUT.gguf --mask mask.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import gguf

EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
ROUTER = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
BIAS = re.compile(r"^blk\.(\d+)\.exp_probs_b(\.bias)?$")
SPLIT_KEYS = {"split.no", "split.count", "split.tensors.count"}


def splits_of(first: Path) -> list[Path]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(3))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def field_value(f):
    """(value, GGUFValueType, sub_type) of a reader field, for re-adding it to a writer."""
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = f.types[1] if len(f.types) > 1 else None
        if sub == gguf.GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
        else:
            vals = [f.parts[i].tolist()[0] for i in f.data]
        return vals, t, sub
    if t == gguf.GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8"), t, None
    return f.parts[f.data[0]].tolist()[0], t, None


def build_masks(tensors: dict, K: int | None, mask_file: str | None) -> dict[int, np.ndarray]:
    layers = sorted({int(EXPS.match(n).group(1)) for n in tensors if EXPS.match(n)})
    if mask_file:
        raw = json.loads(Path(mask_file).read_text())
        raw = raw.get("kept", raw)
        masks = {int(k): np.array(sorted(v), dtype=np.int64) for k, v in raw.items()}
        sizes = {len(v) for v in masks.values()}
        if len(sizes) != 1:
            raise SystemExit(f"llama.cpp needs a uniform expert count; mask sizes {sorted(sizes)}")
        K = sizes.pop()
        # layers the mask does not cover (e.g. the MTP/nextn layer, never captured) are cut to the same K by bias
        missing = [L for L in layers if L not in masks]
        masks = {L: masks[L] for L in layers if L in masks}
        masks.update(build_masks({n: t for n, t in tensors.items()
                                  if any(r.match(n) and int(r.match(n).group(1)) in missing for r in (EXPS, BIAS))}, K, None)
                     if missing else {})
        if missing:
            print(json.dumps({"bias_ranked_layers": missing}))
        return masks
    masks = {}
    for L in layers:
        b = next((tensors[n] for n in tensors if BIAS.match(n) and int(BIAS.match(n).group(1)) == L), None)
        if b is None:
            raise SystemExit(f"layer {L} has no exp_probs_b to rank by; pass --mask")
        bias = np.asarray(b.data, dtype=np.float32).reshape(-1)
        masks[L] = np.sort(np.argsort(bias, kind="stable")[:K])
    return masks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="the GGUF, or the first file of a split GGUF")
    ap.add_argument("out", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--keep", type=int)
    g.add_argument("--mask")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    readers = [gguf.GGUFReader(p, "r") for p in splits_of(a.src)]
    tensors = {t.name: t for r in readers for t in r.tensors}
    arch = field_value(readers[0].fields["general.architecture"])[0]
    n_expert = field_value(readers[0].fields[f"{arch}.expert_count"])[0]
    masks = build_masks(tensors, a.keep, a.mask)
    K = len(next(iter(masks.values())))
    if not 0 < K <= n_expert:
        raise SystemExit(f"keep {K} out of range (model has {n_expert})")
    used = field_value(readers[0].fields[f"{arch}.expert_used_count"])[0]
    if K < used:
        raise SystemExit(f"keep {K} < experts per token {used}")

    w = gguf.GGUFWriter(a.out, arch)
    for name, f in readers[0].fields.items():
        if name.startswith("GGUF.") or name in SPLIT_KEYS or name == "general.architecture":
            continue
        val, t, sub = field_value(f)
        if name == f"{arch}.expert_count":
            val = K
        if t == gguf.GGUFValueType.ARRAY:
            w.add_key_value(name, val, t, sub_type=sub)
        else:
            w.add_key_value(name, val, t)

    before = after = 0
    for name, t in tensors.items():
        data = t.data
        before += t.n_bytes
        m = EXPS.match(name) or ROUTER.match(name) or BIAS.match(name)
        if m and int(m.group(1)) in masks:
            keep = masks[int(m.group(1))]
            if data.shape[0] != n_expert:
                raise SystemExit(f"{name}: leading axis {data.shape[0]} != expert_count {n_expert}")
            data = np.ascontiguousarray(data[keep])
        after += data.nbytes
        if not a.dry_run:  # the reader's array is the byte shape for quantized types, which the writer expects
            w.add_tensor(name, data, raw_dtype=t.tensor_type)
    print(json.dumps({"arch": arch, "experts": n_expert, "keep": K, "moe_layers": len(masks), "tensors": len(tensors),
                      "gb_before": round(before / 1e9, 2), "gb_after": round(after / 1e9, 2)}))
    if a.dry_run:
        return
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    receipt = {"src": str(a.src), "keep": K, "masks": {str(L): v.tolist() for L, v in masks.items()},
               "rank": "mask file" if a.mask else "lowest exp_probs_b"}
    a.out.with_suffix(".prune.json").write_text(json.dumps(receipt) + "\n")


if __name__ == "__main__":
    sys.exit(main())
