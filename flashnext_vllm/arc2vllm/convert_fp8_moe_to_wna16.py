#!/usr/bin/env python3
"""FP8-block DeepSeek-style MoE checkpoint (dots3-note-prev, 10-26) -> compressed-tensors with int4 (or 2-8 bit) routed experts and
the FP8-block dense layers kept as they are, loadable by vLLM 0.30 (CompressedTensorsConfig: RoutedExperts take the scheme of
<layer>.0.{gate,up,down}_proj, matched by name first; every other Linear takes the "Linear" group).

Routed experts (model.layers.L.mlp.experts.E.{gate,up,down}_proj, L < num_hidden_layers; the MTP layer is left in FP8):
  W = fp8 * weight_scale_inv (per 128 x 128 block) -> sym int{bits}, groups of --group inputs, per-group clip search
  (scale = r * max|w| / (2^(bits-1) - 0.5), r over --clip-grid, minimising the group's squared error; q in [-2^(bits-1), 2^(bits-1)-1])
  -> weight_packed (compressed_tensors.pack_to_int32, along the input dim), weight_scale [out, in/group] (bf16), weight_shape [2].
Every other FP8 tensor pair: weight kept byte for byte, weight_scale_inv renamed weight_scale (compressed-tensors FP8 block uses
the same multiplier).  BF16 / F32 tensors (norms, routers, router bias, embeddings, lm_head) are copied.
config.json gets a compressed-tensors quantization_config: group_0 experts (re:.*mlp\\.experts\\..*) W{bits}A16 pack-quantized;
group_1 "Linear" FP8 block [128, 128] with dynamic per-token-group (128) FP8 activations; ignore = lm_head, routers.
Writes CONVERT_RECEIPT.json with the per-layer relative reconstruction error of the experts.

usage: convert_fp8_moe_to_wna16.py SRC_DIR OUT_DIR [--bits 4] [--group 128] [--device cuda] [--layers 1,2]  (--layers: test subset)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = re.compile(r"^model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<part>weight|weight_scale_inv)$")
CLIP_GRID = [1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79]


def dequant_fp8_block(w: torch.Tensor, scale_inv: torch.Tensor, block=(128, 128)) -> torch.Tensor:
    si = scale_inv.float().repeat_interleave(block[0], 0)[: w.shape[0]].repeat_interleave(block[1], 1)[:, : w.shape[1]]
    return w.float() * si


def quant_group_sym(w: torch.Tensor, bits: int, group: int, grid=CLIP_GRID) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [out, in] float -> (q int8 [out, in] in [-2^(b-1), 2^(b-1)-1], scale bf16 [out, in/group], dequantised float [out, in])."""
    out_f, in_f = w.shape
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    g = w.reshape(out_f, in_f // group, group)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = best_q = best_s = None
    for r in grid:
        s = (r * amax / (qmax + 0.5)).to(torch.bfloat16).float().clamp_min(1e-12)   # the stored (bf16) scale is the one used
        q = torch.clamp(torch.round(g / s), qmin, qmax)
        err = ((q * s - g) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_q, best_s = err, q, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
            best_s = torch.where(better, s, best_s)
    deq = (best_q * best_s).reshape(out_f, in_f)
    return best_q.reshape(out_f, in_f).to(torch.int8), best_s.squeeze(-1).to(torch.bfloat16), deq


def quant_config(bits: int, group: int) -> dict:
    return {
        "quant_method": "compressed-tensors", "format": "mixed-precision", "quantization_status": "compressed",
        "config_groups": {
            "group_0": {"targets": ["re:.*mlp\\.experts\\..*"], "format": "pack-quantized", "input_activations": None,
                        "weights": {"num_bits": bits, "type": "int", "symmetric": True, "strategy": "group", "group_size": group,
                                    "dynamic": False, "actorder": None, "observer": "minmax"}},
            "group_1": {"targets": ["Linear"], "format": "float-quantized",
                        "weights": {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "block", "block_structure": [128, 128],
                                    "dynamic": False, "observer": "minmax"},
                        "input_activations": {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "group",
                                              "group_size": 128, "dynamic": True, "observer": None}},
        },
        "ignore": ["lm_head", "re:.*mlp\\.gate$", "re:^(vision|audio)_encoder\\..*", "re:.*indexer\\.wk_weights_proj$"],
        "kv_cache_scheme": None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", default="", help="only these MoE layers' experts are converted (tests); others are refused")
    a = ap.parse_args(argv)
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32   # vLLM's own dependency: exact on-disk format

    t0 = time.time()
    cfg = json.loads((a.src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    block = tuple((cfg.get("quantization_config") or tc.get("quantization_config") or {}).get("weight_block_size") or (128, 128))
    wm = json.loads((a.src / "model.safetensors.index.json").read_text())["weight_map"]
    only = {int(x) for x in a.layers.split(",") if x}
    by_file = defaultdict(list)
    for n, f in wm.items():
        by_file[f].append(n)
    a.out.mkdir(parents=True, exist_ok=True)
    new_map, err = {}, defaultdict(lambda: [0.0, 0.0])
    for fname, names in sorted(by_file.items()):
        out_t = {}
        with safe_open(str(a.src / fname), framework="pt", device="cpu") as fh:
            names_set = set(names)
            for n in sorted(names):
                m = EXPERT.match(n)
                if m and int(m["layer"]) < n_layers:
                    if only and int(m["layer"]) not in only:
                        continue
                    if m["part"] == "weight_scale_inv":
                        continue
                    base = n[: -len(".weight")]
                    if base + ".weight_scale_inv" not in names_set:
                        raise SystemExit(f"{n}: scale in another shard (unsupported)")
                    w = dequant_fp8_block(fh.get_tensor(n).to(a.device), fh.get_tensor(base + ".weight_scale_inv").to(a.device), block)
                    q, s, deq = quant_group_sym(w, a.bits, a.group)
                    L = int(m["layer"])
                    err[L][0] += float(((deq - w) ** 2).sum())
                    err[L][1] += float((w ** 2).sum())
                    out_t[base + ".weight_packed"] = pack_to_int32(q.cpu(), a.bits).contiguous()
                    out_t[base + ".weight_scale"] = s.cpu().contiguous()
                    out_t[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
                elif n.endswith(".weight_scale_inv"):
                    out_t[n[: -len("_inv")]] = fh.get_tensor(n)          # FP8 block multiplier, compressed-tensors name
                else:
                    out_t[n] = fh.get_tensor(n)
        save_file(out_t, str(a.out / fname), metadata={"format": "pt"})
        new_map.update({k: fname for k in out_t})
        print(json.dumps({"file": fname, "tensors": len(out_t), "s": round(time.time() - t0)}), flush=True)
    for f in a.src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(f, a.out / f.name)
    tgt = cfg if "quantization_config" in cfg or "text_config" not in cfg else tc
    tgt["quantization_config"] = quant_config(a.bits, a.group)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (a.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": dict(sorted(new_map.items()))}, indent=1) + "\n")
    rel = {str(L): (e / max(t, 1e-30)) ** 0.5 for L, (e, t) in sorted(err.items())}
    receipt = {"src": str(a.src), "bits": a.bits, "group": a.group, "layers_converted": len(rel), "expert_rel_err": rel,
               "expert_rel_err_mean": sum(rel.values()) / max(1, len(rel)), "seconds": round(time.time() - t0)}
    (a.out / "CONVERT_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "expert_rel_err"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
