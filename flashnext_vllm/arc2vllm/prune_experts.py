#!/usr/bin/env python3
"""Physically prune routed experts from a Qwen4Exp (Qwen3.8-Flash-Next) safetensors checkpoint.

Keeps the experts a mask lists for each target layer, renumbers them 0..K-1 in their original order, slices
the router rows (`mlp.gate.weight`) to match and sets `num_experts = K` in config.json. All other tensors are
left byte-identical: files without expert or router tensors are symlinked, mixed files are rewritten without
them. MTP (`mtp.*`) tensors are untouched; vLLM skips them unless MTP speculative decoding is on.

Expert tensor suffixes are copied whatever they are, so both checkpoint formats work:
  NVFP4 (RadixArk): weight (U8), weight_scale (F8_E4M3), weight_scale_2 / input_scale (F32)
  W4A16 AutoRound (Intel, auto_gptq packing): qweight (I32), qzeros (I32), scales (F16)
An AutoRound `extra_config` entry naming one language-model expert would go stale after renumbering, so it is
rejected (Intel's only names MTP experts and whole-module regexes).

Mask format (arc2-keep-v1): {"format": "arc2-keep-v1", "experts": 512, "keep": {"0": [ids...], ..., "47": [...]}}

Usage: prune_experts.py SRC_DIR MASK.json OUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_raw import Writer, read_header, tensor_names  # noqa: E402

# Qwen4Exp: model.language_model.layers.L...; DeepSeek-style (dots3-note-prev, 10-26): model.layers.L... with a router bias
# (gate.e_score_correction_bias, one entry per expert, sliced with the router rows)
EXPERT = re.compile(r"^(?P<pre>model\.(?:language_model\.)?layers\.(?P<layer>\d+)\.mlp\.experts\.)(?P<eid>\d+)\.(?P<rest>.+)$")
ROUTER = re.compile(r"^model\.(?:language_model\.)?layers\.(?P<layer>\d+)\.mlp\.gate\.(?:weight|e_score_correction_bias)$")


def load_mask(path: Path, n_layers, n_experts: int, allow_uneven: bool = False) -> dict[int, list[int]]:
    """n_layers: the layer count (every layer is MoE, Qwen4Exp) or the list of MoE layer ids (DeepSeek-style: dense layer 0)."""
    layers = set(range(n_layers)) if isinstance(n_layers, int) else set(n_layers)
    mask = json.loads(path.read_text())
    if mask.get("format") != "arc2-keep-v1" or mask.get("experts") != n_experts:
        raise ValueError(f"expected an arc2-keep-v1 mask over {n_experts} experts")
    keep = {int(k): sorted(v) for k, v in mask["keep"].items()}
    if set(keep) != layers:
        raise ValueError(f"mask must cover the MoE layers {min(layers)}..{max(layers)} ({len(layers)} layers), got {len(keep)}")
    for layer, ids in keep.items():
        if len(set(ids)) != len(ids) or any(not 0 <= i < n_experts for i in ids):
            raise ValueError(f"bad expert ids in layer {layer}")
    if not allow_uneven and len({len(v) for v in keep.values()}) != 1:
        raise ValueError("stock vLLM needs the same kept count in every layer (uneven: --allow-uneven + plugin)")
    return keep


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


EXTRA_EXPERT_KEY = re.compile(r"layers\\?\.\d+\\?\.mlp\\?\.experts\\?\.\d+")


def check_quant_extra_config(src: Path, cfg: dict):
    """Refuse per-expert quantization overrides on language-model layers (their ids change when pruning)."""
    configs = [cfg.get("quantization_config") or {}, text_config(cfg).get("quantization_config") or {}]
    if (src / "quantization_config.json").exists():
        configs.append(json.loads((src / "quantization_config.json").read_text()))
    for qc in configs:
        for key in qc.get("extra_config") or {}:
            if EXTRA_EXPERT_KEY.search(key) and "mtp" not in key:
                raise ValueError(f"quantization extra_config names a single expert ({key}); renumbering would break it")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("mask", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--copy-small", action="store_true", help="copy files instead of symlinking (tests)")
    ap.add_argument("--allow-uneven", action="store_true",
                    help="per-layer kept counts: writes text_config.num_experts_per_layer (needs the "
                         "ARC2_FNX_PER_LAYER_EXPERTS=1 vLLM plugin) and num_experts = max")
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = json.loads((a.src / "config.json").read_text())
    tc = text_config(cfg)
    ekey = "num_experts" if "num_experts" in tc else "n_routed_experts"
    n_layers, n_experts = int(tc["num_hidden_layers"]), int(tc[ekey])
    check_quant_extra_config(a.src, cfg)
    index = json.loads((a.src / "model.safetensors.index.json").read_text())
    # MoE layers: decoder layers with routed experts (a dense first layer and MTP layers >= num_hidden_layers are left untouched)
    moe_layers = sorted({int(m["layer"]) for n in index["weight_map"] if (m := EXPERT.match(n)) and int(m["layer"]) < n_layers})
    keep = load_mask(a.mask, moe_layers if len(moe_layers) != n_layers else n_layers, n_experts, a.allow_uneven)
    per_layer = [len(keep[layer]) for layer in moe_layers]
    if len(set(per_layer)) > 1 and ekey != "num_experts":
        raise ValueError("uneven per-layer counts need the Qwen4Exp per-layer-experts plugin; use a uniform mask for this model")
    k = max(per_layer)
    remap = {layer: {old: new for new, old in enumerate(ids)} for layer, ids in keep.items()}

    by_file = defaultdict(list)
    for name, fname in index["weight_map"].items():
        by_file[fname].append(name)

    a.out.mkdir(parents=True, exist_ok=True)
    new_map, experts_out, routers_out = {}, defaultdict(Writer), Writer()
    seen_expert = defaultdict(set)
    rewritten, linked, dropped = [], [], []
    for fname, names in sorted(by_file.items()):
        src = a.src / fname
        targeted = lambda m: m is not None and int(m["layer"]) in remap  # noqa: E731
        has_expert = any(targeted(EXPERT.match(n)) for n in names)
        has_router = any(targeted(ROUTER.match(n)) for n in names)
        if not has_expert and not has_router:
            dst = a.out / fname
            if not dst.exists():
                if a.copy_small:
                    shutil.copy2(src, dst)
                else:
                    try:
                        os.symlink(src.resolve(), dst)
                    except OSError:  # no symlink support / privilege (e.g. Windows): copy instead
                        shutil.copy2(src, dst)
            for n in names:
                new_map[n] = fname
            linked.append(fname)
            continue
        header, data = read_header(src)
        others = Writer()
        for n in tensor_names(header):
            m, r = EXPERT.match(n), ROUTER.match(n)
            m = m if m and int(m["layer"]) in remap else None
            r = r if r and int(r["layer"]) in remap else None
            if m:
                layer, eid = int(m["layer"]), int(m["eid"])
                if eid in remap[layer]:
                    new_name = f"{m['pre']}{remap[layer][eid]}.{m['rest']}"
                    experts_out[layer].add_copy(n, src, header, data, rename=new_name)
                    seen_expert[layer].add((eid, m["rest"]))
            elif r:
                layer = int(r["layer"])
                if header[n]["shape"][0] != n_experts:
                    raise ValueError(f"{n}: router has {header[n]['shape'][0]} rows, expected {n_experts}")
                routers_out.add_rows(n, src, header, data, keep[layer])
            else:
                others.add_copy(n, src, header, data)
        if others.items:
            out_name = "nonexpert-" + fname
            others.write(a.out / out_name)
            for name, *_ in others.items:
                new_map[name] = out_name
            rewritten.append(out_name)
        else:
            dropped.append(fname)

    suffixes = None
    for layer in moe_layers:
        got = seen_expert[layer]
        eids = {e for e, _ in got}
        if eids != set(keep[layer]):
            raise ValueError(f"layer {layer}: kept experts missing from the checkpoint")
        per = defaultdict(set)
        for e, rest in got:
            per[e].add(rest)
        sets = {frozenset(v) for v in per.values()}
        if len(sets) != 1:
            raise ValueError(f"layer {layer}: experts have different tensor sets")
        suffixes = suffixes or next(iter(sets))
        out_name = f"pruned-L{layer:02d}-experts.safetensors"
        experts_out[layer].write(a.out / out_name)
        for name, *_ in experts_out[layer].items:
            new_map[name] = out_name
    router_layers = {int(ROUTER.match(name)["layer"]) for name, *_ in routers_out.items if name.endswith(".gate.weight")}
    if router_layers != set(moe_layers):
        raise ValueError(f"found routers for {len(router_layers)} layers, expected {len(moe_layers)}")
    routers_out.write(a.out / "pruned-routers.safetensors")
    for name, *_ in routers_out.items:
        new_map[name] = "pruned-routers.safetensors"

    for f in a.src.iterdir():  # tokenizer, templates, quant config, ...
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "model.safetensors.index.json"):
            dst = a.out / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
    tc[ekey] = k
    if len(set(per_layer)) > 1:
        tc["num_experts_per_layer"] = per_layer
        tc.setdefault("mtp_num_experts", n_experts)  # MTP experts are untouched
    else:
        tc.pop("num_experts_per_layer", None)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    total = sum((a.out / f).stat().st_size for f in set(new_map.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=1) + "\n")
    receipt = {"src": str(a.src), "mask": str(a.mask), "mask_sha256": hashlib.sha256(a.mask.read_bytes()).hexdigest(),
               "num_experts": [n_experts, k], "per_layer": per_layer if len(set(per_layer)) > 1 else None,
               "not_divisible_by_ep4": [l for l, n in zip(moe_layers, per_layer) if n % 4], "moe_layers": [moe_layers[0], moe_layers[-1]],
               "tensors_per_expert": sorted(suffixes or []),
               "linked_files": len(linked), "rewritten_files": rewritten, "dropped_files": len(dropped),
               "weights_bytes": total, "seconds": round(time.time() - t0, 1)}
    (a.out / "PRUNE_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
