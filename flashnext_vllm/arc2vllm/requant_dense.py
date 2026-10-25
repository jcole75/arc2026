#!/usr/bin/env python3
"""Requantize Flash-Next's BF16 dense projections to INT8 / INT4 in the checkpoint's own AutoRound (GPTQ) format.

The W4A16 hybrid keeps every non-expert projection in BF16 (Intel's ignore list). On 4x L4 those are read every
decode step (GDN in_proj/out_proj, QSA q/k/v/o, lm_head: ~1.7 GB per GPU per step), so after expert pruning they
are about a quarter of the step's bytes. This tool writes them as sym int (bits 8 or 4, group G) in the same
auto_round:auto_gptq packing as the experts and flips their `extra_config` entries from bits 16 to bits B; stock
vLLM 0.30 then loads them through INC -> GPTQ Marlin W8A16 / W4A16 with no plugin.

Packing (auto_gptq v1, as Intel's expert tensors): for W[out, in], per group of G inputs scale = 2*max|w|/(2^b - 1)
(optionally shrunk by an MSE clip search), q = clamp(round(w / scale) + 2^(b-1), 0, 2^b - 1);
  qweight int32 [in * b / 32, out]  (packed along `in`, low bits first)
  scales  fp16  [in / G, out]
  qzeros  int32 [in / G, out * b / 32]  (zero - 1 = 2^(b-1) - 1 per entry, packed along `out`; unused by Marlin sym)
Unchanged tensors stay byte-identical; files without targets are symlinked, mixed files rewritten (as prune_experts).

Usage: requant_dense.py SRC OUT --bits 8|4 [--group 128] [--modules gdn,qsa,hc_up] (lm_head: stock Qwen4Exp loads it unquantized) [--clip] [--device cuda]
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
from safetensors_raw import Writer, read_header, tensor_names  # noqa: E402

MODULES = {
    "gdn": r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$",
    "qsa": r"^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
    "lm_head": r"^lm_head\.weight$",
    # hyper-connection up projections [10240, 320]: K=320 needs group 64; served only with the ARC2_FNX_QUANT_HC
    # plugin (stock vLLM builds HC Linears with quant_config=None). The merged down+inject (336 rows) stays BF16.
    "hc_up": r"^model\.language_model\.layers\.\d+\.(attn|mlp)_hyper_connection\.input_mix_weight_up\.weight$",
    # HC down + block inject [320 + 4, 10240], merged by vLLM (+12 pad rows) into one 336-row projection, read 96x per
    # decode step (~660 MB in BF16); served only with ARC2_FNX_QUANT_HC_DOWN (stock builds it with quant_config=None)
    "hc_down": r"^model\.language_model\.layers\.\d+\.(attn|mlp)_hyper_connection\.(input_mix_weight_down|block_inject_weight)\.weight$",
}
GROUP_OVERRIDE = {"hc_up": 64}
# vLLM fuses these checkpoint projections into one layer (Qwen4Exp packed_modules_mapping)
FUSED = {"in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz", "q_proj": "qkv_proj", "k_proj": "qkv_proj",
         "v_proj": "qkv_proj", "input_mix_weight_down": "input_mix_weight_down_block_inject",
         "block_inject_weight": "input_mix_weight_down_block_inject"}
HF_PREFIX = "model.language_model."
VLLM_PREFIXES = ("language_model.model.", "model.")  # Qwen4ExpForConditionalGeneration / ForCausalLM layer names


def config_aliases(bases):
    """(alias, base) pairs: the fused layer name and the vLLM-side prefixes for each requantized module."""
    out = []
    for base in bases:
        names = {base}
        head, _, leaf = base.rpartition(".")
        if leaf in FUSED:
            names.add(f"{head}.{FUSED[leaf]}")
        for n in list(names):
            if n.startswith(HF_PREFIX):
                names.update(p + n[len(HF_PREFIX):] for p in VLLM_PREFIXES)
        out += [(n, base) for n in sorted(names) if n != base]
    return out


def pack_rows(q, bits):
    """Pack unsigned ints along dim 0 (rows) into int32, low bits first. q: int tensor [R, C], R % (32/bits) == 0."""
    import torch

    per = 32 // bits
    q = q.to(torch.int64).reshape(q.shape[0] // per, per, q.shape[1])
    out = torch.zeros((q.shape[0], q.shape[2]), dtype=torch.int64, device=q.device)
    for i in range(per):
        out |= q[:, i, :] << (bits * i)
    return _to_i32(out)


def _to_i32(x):
    import torch

    return torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)


def unpack_rows(packed, bits):
    """Inverse of pack_rows: int32 [R / per, C] -> int64 [R, C]."""
    import torch

    per = 32 // bits
    x = packed.to(torch.int64) & 0xFFFFFFFF
    parts = [(x >> (bits * i)) & ((1 << bits) - 1) for i in range(per)]
    return torch.stack(parts, dim=1).reshape(packed.shape[0] * per, packed.shape[1])


def quantize(w, bits: int, group: int, clip: bool):
    """w: float tensor [out, in] -> (qweight, scales, qzeros, rel_err)."""
    import torch

    out_f, in_f = w.shape
    if in_f % group or in_f % (32 // bits) or out_f % (32 // bits):
        raise ValueError(f"shape {tuple(w.shape)} does not fit bits={bits} group={group}")
    maxq, zero = (1 << bits) - 1, 1 << (bits - 1)
    wt = w.float().t().contiguous()  # [in, out]
    g = wt.reshape(in_f // group, group, out_f)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)  # [in/G, 1, out]
    best_scale = 2 * amax / maxq
    if clip:  # per (group, column) MSE search over shrink factors, as GPTQ's mse quantizer
        best_err = None
        for shrink in [1.0 - 0.025 * i for i in range(13)]:
            s = 2 * amax * shrink / maxq
            q = torch.clamp(torch.round(g / s) + zero, 0, maxq)
            err = ((q - zero) * s - g).pow(2).sum(dim=1, keepdim=True)
            if best_err is None:
                best_err, best_scale = err, s
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, s, best_scale)
    scale16 = best_scale.half()  # what the kernel will use
    s = scale16.float()
    q = torch.clamp(torch.round(g / s) + zero, 0, maxq)
    deq = ((q - zero) * s).reshape(in_f, out_f)
    rel = float((deq - wt).norm() / wt.norm().clamp_min(1e-12))
    qweight = pack_rows(q.reshape(in_f, out_f).to(torch.int64), bits)
    scales = scale16.reshape(in_f // group, out_f)
    zeros = torch.full((out_f, in_f // group), zero - 1, dtype=torch.int64, device=w.device)
    qzeros = pack_rows(zeros, bits).t().contiguous()  # packed along out: [in/G, out*b/32]
    return qweight, scales, qzeros, rel


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bits", type=int, choices=(4, 8), required=True)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--modules", default="gdn,qsa,hc_up")
    ap.add_argument("--clip", action="store_true", help="MSE clip search per group (slower, lower error)")
    ap.add_argument("--module-bits", default="", help="per-module bit overrides, e.g. lm_head=8 (module must be in --modules)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--copy-small", action="store_true", help="copy instead of symlink (tests)")
    a = ap.parse_args(argv)
    t0 = time.time()
    mods = a.modules.split(",")
    rx = re.compile("|".join(f"(?:{MODULES[m]})" for m in mods))
    group_rx = [(re.compile(MODULES[m]), GROUP_OVERRIDE[m]) for m in mods if m in GROUP_OVERRIDE]

    bits_rx = [(re.compile(MODULES[m]), int(b)) for m, b in (x.split("=") for x in a.module_bits.split(",") if x)]

    def bits_for(name: str) -> int:
        return next((b for r, b in bits_rx if r.match(name)), a.bits)

    def group_for(name: str) -> int:
        return next((g for r, g in group_rx if r.match(name)), a.group)

    cfg = json.loads((a.src / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    if qc.get("quant_method") != "auto-round" or qc.get("packing_format", "auto_round:auto_gptq") != "auto_round:auto_gptq":
        raise ValueError("expected an auto-round (auto_gptq packing) checkpoint")
    if not qc.get("sym", True):
        raise ValueError("only sym checkpoints are supported")
    index = json.loads((a.src / "model.safetensors.index.json").read_text())
    by_file = defaultdict(list)
    for name, fname in index["weight_map"].items():
        by_file[fname].append(name)
    a.out.mkdir(parents=True, exist_ok=True)
    new_map, quant_out, done, errs, groups, base_bits = {}, {}, [], {}, {}, {}
    from safetensors.torch import save_file

    for fname, names in sorted(by_file.items()):
        src = a.src / fname
        targets = [n for n in names if rx.match(n)]
        if not targets:
            dst = a.out / fname
            if not dst.exists():
                try:
                    if a.copy_small:
                        raise OSError("copy requested")
                    os.symlink(src.resolve(), dst)
                except OSError:  # copy when asked or when symlinks are unavailable
                    shutil.copy2(src, dst)
            for n in names:
                new_map[n] = fname
            continue
        header, data = read_header(src)
        keep = Writer()
        with open(src, "rb") as fh:
            for n in tensor_names(header):
                if n not in targets:
                    keep.add_copy(n, src, header, data)
                    continue
                e = header[n]
                if e["dtype"] != "BF16" or len(e["shape"]) != 2:
                    raise ValueError(f"{n}: expected a 2-D BF16 weight, got {e['dtype']} {e['shape']}")
                a0, b0 = e["data_offsets"]
                fh.seek(data + a0)
                w = torch.frombuffer(bytearray(fh.read(b0 - a0)), dtype=torch.bfloat16).reshape(e["shape"]).to(a.device)
                g = group_for(n)
                nb = bits_for(n)
                qweight, scales, qzeros, rel = quantize(w, nb, g, a.clip)
                base = n[: -len(".weight")]
                groups[base] = g
                base_bits[base] = nb
                quant_out[base + ".qweight"] = qweight.cpu().contiguous()
                quant_out[base + ".scales"] = scales.cpu().contiguous()
                quant_out[base + ".qzeros"] = qzeros.cpu().contiguous()
                errs[base] = round(rel, 5)
                done.append(base)
        if keep.items:
            out_name = "requant-rest-" + fname
            keep.write(a.out / out_name)
            for name, *_ in keep.items:
                new_map[name] = out_name
    qfile = f"requant-int{a.bits}-dense.safetensors"
    save_file(quant_out, str(a.out / qfile), metadata={"format": "pt"})
    for name in quant_out:
        new_map[name] = qfile
    # extra_config: the requantized modules leave the 16-bit list
    def entry(base):
        return {"bits": base_bits[base], "group_size": groups[base], "data_type": "int", "sym": True}

    ex = cfg["quantization_config"].setdefault("extra_config", {})
    for base in done:
        ex[base] = entry(base)
    # The checkpoint also carries 16-bit regexes (.*linear_attn.*, .*hyper_connection.*). vLLM fuses
    # in_proj_qkv+in_proj_z into in_proj_qkvz and q/k/v into qkv_proj, and the fused layer only reads the per-shard
    # entries when its prefix lines up with the remapped keys; otherwise the regex wins, the layer is built 16-bit
    # and dies on qweight. Exact keys beat regexes, so pin every name form vLLM may look up.
    for alias, base in config_aliases(done):
        ex.setdefault(alias, entry(base))
    for f in a.src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "model.safetensors.index.json"):
            dst = a.out / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
    qjson = a.out / "quantization_config.json"
    if qjson.exists():  # keep the side file consistent with config.json
        side = json.loads(qjson.read_text())
        side_ex = side.setdefault("extra_config", {})
        side_ex.update({b: entry(b) for b in done})
        for alias, base in config_aliases(done):
            side_ex.setdefault(alias, entry(base))
        qjson.write_text(json.dumps(side, indent=2) + "\n")
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    total = sum((a.out / f).stat().st_size for f in set(new_map.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))}, indent=1) + "\n")
    errs_sorted = sorted(errs.values())
    receipt = {"src": str(a.src), "bits": a.bits, "module_bits": a.module_bits, "group": a.group, "clip": a.clip,
               "modules": a.modules,
               "tensors": len(done), "rel_err_median": errs_sorted[len(errs_sorted) // 2] if errs_sorted else None,
               "rel_err_max": errs_sorted[-1] if errs_sorted else None, "per_tensor_rel_err": errs,
               "seconds": round(time.time() - t0, 1)}
    (a.out / "REQUANT_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_tensor_rel_err"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
