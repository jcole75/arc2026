#!/usr/bin/env python3
"""Requantize Flash-Next's routed experts in chosen layers from INT4 to INT3 (g128, sym) for stock vLLM 0.30.

Stock vLLM 0.30's INC (auto-round) loader routes any MoE layer whose extra_config says bits 2/3/5/6/7 to
HummingMoEMethod (humming-kernels 0.1.12, which vLLM itself pins) on CUDA; 4-bit layers stay on Marlin. So an int3
overlay needs no plugin: this tool rewrites the chosen layers' expert tensors in GPTQ 3-bit layout and adds exact
extra_config keys for those layers' `mlp.experts` modules (every name form vLLM may look up).

Source: the checkpoint's own INT4 experts (auto_round:auto_gptq, sym, g128, zero 8): w = (q - 8) * s. There is no
BF16 copy on the box, so this is a second quantization of the INT4 values.
INT3 per group of G inputs, per output column: levels q - 4 in [-4, 3]. The side with the larger magnitude takes the
-4 level (a negative scale when the positive side is larger, as humming's own quantizer does), the other side must fit
in 3 levels: |s| = max(big / 4, small / 3); --clip then searches |s| * f for f in 1.0 .. 0.70 by group MSE. Scales are
rounded to bf16 first (vLLM's humming path casts them to the model dtype) and stored as fp16 like the int4 scales.
Packing (GPTQ v1, humming's bitstream): along `in`, every 32 values -> 3 int32 words, value i at bit 3i (low first,
spilling into the next word); qzeros = 3 (zero - 1) per entry, packed the same way along `out`.
  qweight int32 [in * 3 / 32, out]   scales fp16 [in / G, out]   qzeros int32 [in / G, out * 3 / 32]
Untouched tensors stay byte-identical (files without targets are symlinked, mixed files rewritten, as requant_dense).

Usage: requant_experts.py SRC OUT --layers 6-23,40-43 [--group 128] [--clip] [--device cuda] [--chunk 64]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requant_dense import config_aliases  # noqa: E402
from safetensors_raw import Writer, read_header, tensor_names  # noqa: E402

EXPERT_RX = re.compile(r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)"
                       r"\.(qweight|scales|qzeros)$")
BITS = 3
SHRINK = [1.0 - 0.025 * i for i in range(13)]


def parse_layers(spec: str, n_layers: int = 48) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)


def _to_i32(x):
    import torch

    return torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)


def pack_bitstream(q, bits: int):
    """Pack unsigned ints along dim -2 into int32 words, a little-endian bitstream per 32 values (GPTQ v1 / humming):
    q int [..., R, C] with R % 32 == 0 -> int32 [..., R * bits / 32, C]."""
    import torch

    *lead, rows, cols = q.shape
    q = q.to(torch.int64).reshape(*lead, rows // 32, 32, cols)
    out = torch.zeros((*lead, rows // 32, bits, cols), dtype=torch.int64, device=q.device)
    for i in range(32):
        word, off = divmod(i * bits, 32)
        v = q[..., i, :] & ((1 << bits) - 1)
        out[..., word, :] |= (v << off) & 0xFFFFFFFF
        if off + bits > 32:
            out[..., word + 1, :] |= v >> (32 - off)
    return _to_i32(out.reshape(*lead, rows // 32 * bits, cols))


def unpack_bitstream(packed, bits: int):
    """Inverse of pack_bitstream: int32 [..., R * bits / 32, C] -> int64 [..., R, C]."""
    import torch

    *lead, prow, cols = packed.shape
    w = (packed.to(torch.int64) & 0xFFFFFFFF).reshape(*lead, prow // bits, bits, cols)
    vals = []
    for i in range(32):
        word, off = divmod(i * bits, 32)
        v = w[..., word, :] >> off
        if off + bits > 32:
            v = v | (w[..., word + 1, :] << (32 - off))
        vals.append(v & ((1 << bits) - 1))
    return torch.stack(vals, dim=-2).reshape(*lead, prow // bits * 32, cols)


def unpack_int4_rows(packed):
    """auto_gptq int4: int32 [..., K / 8, N] -> int64 [..., K, N] (8 nibbles per word, low first)."""
    import torch

    *lead, prow, cols = packed.shape
    x = packed.to(torch.int64) & 0xFFFFFFFF
    parts = [(x >> (4 * i)) & 0xF for i in range(8)]
    return torch.stack(parts, dim=-2).reshape(*lead, prow * 8, cols)


def dequant_int4(qweight, scales, group: int):
    """[E, K/8, N] int32 + [E, K/G, N] fp16 -> float32 [E, K, N] (sym, zero 8)."""
    q = unpack_int4_rows(qweight).float() - 8.0
    s = scales.float().repeat_interleave(group, dim=-2)
    return q * s


def quant_int3(w, group: int, clip: bool):
    """w float32 [E, K, N] -> (q int64 [E, K, N] in 0..7, scale16 fp16 [E, K/G, N], deq float32 [E, K, N])."""
    import torch

    e, k, n = w.shape
    g = w.reshape(e, k // group, group, n)
    pos = g.amax(dim=2, keepdim=True).clamp_min(0)
    neg = (-g).amax(dim=2, keepdim=True).clamp_min(0)
    sign = torch.where(pos >= neg, -1.0, 1.0)  # larger side -> level -4
    big, small = torch.maximum(pos, neg), torch.minimum(pos, neg)
    base = torch.maximum(big / 4, small / 3).clamp_min(1e-4)  # shrunk by <= 0.7 it stays an fp16 normal

    def snap(mag):  # bf16-representable, stored as fp16 (vLLM casts the scales to bf16)
        return (sign * mag).to(torch.bfloat16).to(torch.float16)

    def eff(s16):  # the scale the kernel applies
        return s16.to(torch.bfloat16).float()

    def err_of(s16):
        s = eff(s16)
        q = torch.clamp(torch.round(g / s) + 4, 0, 7)
        return ((q - 4) * s - g).pow(2).sum(dim=2, keepdim=True)

    best = snap(base)
    if clip:
        best_err = err_of(best)
        for f in SHRINK[1:]:
            cand = snap(base * f)
            err = err_of(cand)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best = torch.where(better, cand, best)
    s = eff(best)
    q = torch.clamp(torch.round(g / s) + 4, 0, 7)
    deq = ((q - 4) * s).reshape(e, k, n)
    return q.reshape(e, k, n).to(torch.int64), best.reshape(e, k // group, n), deq


def main(argv=None) -> int:
    import torch
    from safetensors.torch import save_file

    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", required=True, help="e.g. 6-23,40-43, or all")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--clip", action="store_true", help="MSE search of the group scale (lower error)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=64, help="experts per batch on the device")
    ap.add_argument("--copy-small", action="store_true", help="copy instead of symlink (tests)")
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = json.loads((a.src / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    if qc.get("quant_method") != "auto-round" or qc.get("packing_format", "auto_round:auto_gptq") != "auto_round:auto_gptq":
        raise ValueError("expected an auto-round (auto_gptq packing) checkpoint")
    if not qc.get("sym", True) or int(qc.get("bits", 4)) != 4 or int(qc.get("group_size", 128)) != a.group:
        raise ValueError(f"expected sym int4 g{a.group} experts, got {qc.get('bits')} g{qc.get('group_size')}")
    n_layers = int((cfg.get("text_config") or cfg).get("num_hidden_layers", 48))
    layers = set(parse_layers(a.layers, n_layers))
    index = json.loads((a.src / "model.safetensors.index.json").read_text())
    by_file = defaultdict(list)
    for name, fname in index["weight_map"].items():
        by_file[fname].append(name)
    # (layer, proj) -> expert -> {kind: (file, header entry, data start)}
    where = defaultdict(lambda: defaultdict(dict))
    target_files = set()
    for fname, names in by_file.items():
        for n in names:
            m = EXPERT_RX.match(n)
            if m and int(m.group(2)) in layers:
                where[(int(m.group(2)), m.group(4))][int(m.group(3))][m.group(5)] = (fname, n)
                target_files.add(fname)
    if not where:
        raise ValueError(f"no expert tensors found for layers {sorted(layers)}")
    a.out.mkdir(parents=True, exist_ok=True)
    headers = {f: read_header(a.src / f) for f in target_files}
    new_map, errs, sizes = {}, {}, {"int4_bytes": 0, "int3_bytes": 0}
    out_files = {}  # layer -> tensors written

    def load(fname, name, dtype, shape):
        header, data = headers[fname]
        e = header[name]
        if list(e["shape"]) != list(shape):
            raise ValueError(f"{name}: shape {e['shape']}, expected {shape}")
        a0, b0 = e["data_offsets"]
        with open(a.src / fname, "rb") as fh:
            fh.seek(data + a0)
            return torch.frombuffer(bytearray(fh.read(b0 - a0)), dtype=dtype).reshape(shape)

    replaced = set()  # names written to the int3 files
    for layer in sorted({ly for ly, _ in where}):
        tensors = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            experts = where.get((layer, proj))
            if not experts:
                continue
            ids = sorted(experts)
            missing = [i for i in ids if set(experts[i]) < {"qweight", "scales"}]
            if missing:
                raise ValueError(f"layer {layer} {proj}: experts {missing[:5]} lack qweight/scales")
            f0, n0 = experts[ids[0]]["qweight"]
            kp, n = headers[f0][0][n0]["shape"]
            k = kp * 8
            if k % 32 or k % a.group or n % 32:
                raise ValueError(f"layer {layer} {proj}: K={k} N={n} does not fit int3 g{a.group}")
            if "qzeros" in experts[ids[0]]:  # sym auto_gptq int4 stores zero - 1 = 7 everywhere
                z = unpack_int4_rows(load(*experts[ids[0]]["qzeros"], torch.int32, (k // a.group, n // 8)).t())
                if not bool((z == 7).all()):
                    raise ValueError(f"layer {layer} {proj}: int4 zero point is not 8")
            num = den = 0.0
            for c in range(0, len(ids), a.chunk):
                chunk = ids[c:c + a.chunk]
                qw = torch.stack([load(*experts[i]["qweight"], torch.int32, (kp, n)) for i in chunk]).to(a.device)
                sc = torch.stack([load(*experts[i]["scales"], torch.float16, (k // a.group, n))
                                  for i in chunk]).to(a.device)
                w = dequant_int4(qw, sc, a.group)
                q, s16, deq = quant_int3(w, a.group, a.clip)
                num += float((deq - w).pow(2).sum())
                den += float(w.pow(2).sum())
                qweight = pack_bitstream(q, BITS).cpu()
                zeros = torch.full((len(chunk), n, k // a.group), BITS, dtype=torch.int64)  # zero - 1, along N
                qzeros = pack_bitstream(zeros, BITS).transpose(-1, -2).contiguous()
                s16 = s16.cpu()
                for j, i in enumerate(chunk):
                    base = f"model.language_model.layers.{layer}.mlp.experts.{i}.{proj}"
                    tensors[base + ".qweight"] = qweight[j].contiguous()
                    tensors[base + ".scales"] = s16[j].contiguous()
                    tensors[base + ".qzeros"] = qzeros[j].contiguous()
                sizes["int4_bytes"] += qw.numel() * 4 + sc.numel() * 2
                sizes["int3_bytes"] += qweight.numel() * 4 + s16.numel() * 2
                del qw, sc, w, q, deq
            errs[f"{layer}.{proj}"] = round((num / max(den, 1e-30)) ** 0.5, 5)
        qfile = f"requant-int3-experts-L{layer:02d}.safetensors"
        save_file(tensors, str(a.out / qfile), metadata={"format": "pt"})  # one layer in RAM at a time
        for name in tensors:
            new_map[name] = qfile
        replaced.update(tensors)
        out_files[layer] = len(tensors)
        del tensors
    for fname, names in sorted(by_file.items()):
        src = a.src / fname
        if fname not in target_files:
            dst = a.out / fname
            if not dst.exists():
                try:
                    if a.copy_small:
                        raise OSError("copy requested")
                    os.symlink(src.resolve(), dst)
                except OSError:
                    shutil.copy2(src, dst)
            for n in names:
                new_map[n] = fname
            continue
        header, data = headers[fname]
        keep = Writer()
        for n in tensor_names(header):
            if n not in replaced:
                keep.add_copy(n, src, header, data)
        if keep.items:
            out_name = "int3-rest-" + fname
            keep.write(a.out / out_name)
            for name, *_ in keep.items:
                new_map[name] = out_name
    entry ={"bits": BITS, "group_size": a.group, "data_type": "int", "sym": True}
    bases = [f"model.language_model.layers.{layer}.mlp.experts" for layer in sorted(out_files)]
    ex = cfg["quantization_config"].setdefault("extra_config", {})
    for b in bases:
        ex[b] = dict(entry)
    for alias, _ in config_aliases(bases):
        ex[alias] = dict(entry)
    for f in a.src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "model.safetensors.index.json"):
            dst = a.out / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
    qjson = a.out / "quantization_config.json"
    if qjson.exists():  # keep the side file consistent with config.json
        if qjson.is_symlink():
            qjson.unlink()
            shutil.copy2(a.src / "quantization_config.json", qjson)
        side = json.loads(qjson.read_text())
        side_ex = side.setdefault("extra_config", {})
        for b in bases:
            side_ex[b] = dict(entry)
        for alias, _ in config_aliases(bases):
            side_ex[alias] = dict(entry)
        qjson.write_text(json.dumps(side, indent=2) + "\n")
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    total = sum((a.out / f).stat().st_size for f in set(new_map.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=1) + "\n")
    vals = sorted(errs.values())
    receipt = {"src": str(a.src), "layers": sorted(out_files), "group": a.group, "clip": a.clip,
               "experts_per_layer": {layer: len(where[(layer, "gate_proj")]) for layer in sorted(out_files)},
               "rel_err_vs_int4_median": vals[len(vals) // 2], "rel_err_vs_int4_max": vals[-1],
               "per_tensor_rel_err_vs_int4": errs, **sizes,
               "saved_gb": round((sizes["int4_bytes"] - sizes["int3_bytes"]) / 1e9, 3),
               "seconds": round(time.time() - t0, 1)}
    (a.out / "REQUANT_EXPERTS_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("per_tensor_rel_err_vs_int4", "experts_per_layer")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
