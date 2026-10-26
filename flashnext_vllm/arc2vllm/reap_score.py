#!/usr/bin/env python3
"""Offline REAP scores for Qwen3.8-Flash-Next routed experts from a reap_capture.py dump (2026-10-22).

For each MoE layer: dequantise the checkpoint's 512 routed experts (auto_gptq W4 packing: qweight [in/8, out] int32,
qzeros [in/g, out/8] int32, scales [in/g, out]; zero point auto-detected, stored 7 = legacy v1 -> 8), recompute every
captured (token, expert) output E_e(x) = down(silu(gate x) * up x), and accumulate per expert:
  count    tokens routed to e                    mass     sum of renormalised top-k weights
  reap     sum of w * ||E_e(x)||  (REAP saliency = reap / count)        ean   sum of ||E_e(x)||
  maxabs   largest |E_e(x)| coordinate (super-expert guard)
Validation: y_hat = sum_k w_k E_k(x) + sigmoid(shared_gate x) * shared(x) against the server's captured MoE output y;
reported per layer as relative error ||y_hat - y|| / ||y|| (a wrong dequantisation shows up as ~1).
Output: <out>/reap_stats.json {"format": "arc2-reap-v1", "layers": {L: {...lists of E...}}, "validation": {...}}.
usage: reap_score.py --model DIR --capture DIR --out DIR [--device cuda]
"""
import argparse, glob, json, os, re, time
from collections import defaultdict

import torch
import torch.nn.functional as F
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--capture", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--layers", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = a.device
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
cfg = json.load(open(os.path.join(a.model, "config.json"))); tc = cfg.get("text_config", cfg)
E = tc.get("num_experts") or tc["n_routed_experts"]   # Qwen4Exp / DeepSeek-style (dots3-note-prev)
L_N, K = tc["num_hidden_layers"], tc["num_experts_per_tok"]
qc = cfg.get("quantization_config") or tc.get("quantization_config") or {}
GROUP = int(qc.get("group_size", 128))
BLOCK = qc.get("weight_block_size") or [128, 128]   # FP8 block quant (dots3-note-prev): W = fp8 * scale_inv per block
prefix = next(re.match(r"(.*\.layers\.)\d+\.mlp\.experts\.", k).group(1) for k in idx if ".mlp.experts." in k)
SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)
ZERO_FIX = {}


def tensors(names):
    by_file = defaultdict(list)
    for n in names:
        by_file[idx[n]].append(n)
    out = {}
    for f, ns in by_file.items():
        with safe_open(os.path.join(a.model, f), framework="pt", device="cpu") as fh:
            for n in ns:
                out[n] = fh.get_tensor(n)
    return out


def dequant_fp8(w, scale_inv):
    """FP8 block weight [out, in] + scale_inv [ceil(out/b0), ceil(in/b1)] -> bf16 [out, in] on dev."""
    w, si = w.to(dev).float(), scale_inv.to(dev).float()
    si = si.repeat_interleave(BLOCK[0], 0)[: w.shape[0]].repeat_interleave(BLOCK[1], 1)[:, : w.shape[1]]
    return (w * si).to(torch.bfloat16)


def expert_weight(W, base, e, proj):
    if f"{base}experts.{e}.{proj}.qweight" in W:   # auto_gptq W4 (Albucino)
        return dequant(*(W[f"{base}experts.{e}.{proj}.{s}"] for s in ("qweight", "qzeros", "scales")))
    return dequant_fp8(W[f"{base}experts.{e}.{proj}.weight"], W[f"{base}experts.{e}.{proj}.weight_scale_inv"])


def dense_weight(W, name):
    w = W[name]
    if w.dtype == torch.float8_e4m3fn:
        return dequant_fp8(w, W[name + "_scale_inv"])
    return w.to(dev).to(torch.bfloat16)


def dequant(qw, qz, sc):
    """auto_gptq -> W [out, in] bf16 on dev."""
    qw, qz, sc = qw.to(dev), qz.to(dev), sc.to(dev)
    sh = SHIFTS.to(dev)
    q = ((qw.unsqueeze(1) >> sh.view(1, 8, 1)) & 0xF).reshape(-1, qw.shape[1])          # [in, out]
    z = ((qz.unsqueeze(-1) >> sh.view(1, 1, 8)) & 0xF).reshape(qz.shape[0], -1)          # [groups, out]
    if "fix" not in ZERO_FIX:
        u = z.unique().tolist()
        ZERO_FIX["fix"] = 1 if u == [7] else 0
        log("zero points stored as", u[:8], "-> +", ZERO_FIX["fix"])
    z = z + ZERO_FIX["fix"]
    g = torch.arange(q.shape[0], device=dev) // GROUP
    w = (q.float() - z[g].float()) * sc[g].float()                                        # [in, out]
    return w.t().contiguous().to(torch.bfloat16)


layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(L_N))
res = {"format": "arc2-reap-v1", "num_experts": E, "top_k": K, "layers": {}, "validation": {}}
for L in layers:
    files = sorted(glob.glob(os.path.join(a.capture, f"L{L:02d}_*.pt")))
    if not files:
        continue
    t0 = time.time()
    chunks = [torch.load(f) for f in files]
    x = torch.cat([c["x"] for c in chunks]).to(dev); y = torch.cat([c["y"] for c in chunks]).to(dev)
    ids = torch.cat([c["ids"] for c in chunks]).to(dev).long(); w = torch.cat([c["w"] for c in chunks]).to(dev).float()
    T = x.shape[0]
    base = f"{prefix}{L}.mlp."
    names = [n for e in range(E) for p in ("gate_proj", "up_proj", "down_proj")
             for t in ("qweight", "qzeros", "scales", "weight", "weight_scale_inv")
             if (n := f"{base}experts.{e}.{p}.{t}") in idx]
    # shared expert: Qwen4Exp "shared_expert" + sigmoid "shared_expert_gate"; DeepSeek-style "shared_experts", ungated (dots3)
    sh = "shared_expert" if f"{base}shared_expert.gate_proj.weight" in idx else "shared_experts"
    sh_proj = [f"{base}{sh}.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
    sh_names = [n for n in sh_proj + [x + "_scale_inv" for x in sh_proj] + [f"{base}shared_expert_gate.weight"] if n in idx]
    W = tensors(names + sh_names)
    count = torch.zeros(E, dtype=torch.float64, device=dev); mass = torch.zeros_like(count)
    reap = torch.zeros_like(count); ean = torch.zeros_like(count); maxabs = torch.zeros_like(count)
    y_hat = torch.zeros(T, x.shape[1], dtype=torch.float32, device=dev)
    for e in range(E):
        tk = (ids == e).nonzero()
        if tk.numel() == 0:
            continue
        t, k = tk[:, 0], tk[:, 1]
        g, u, d = (expert_weight(W, base, e, p) for p in ("gate_proj", "up_proj", "down_proj"))
        xe = x[t]
        o = F.linear(F.silu(F.linear(xe, g)) * F.linear(xe, u), d).float()                # [n, hidden]
        nrm = o.norm(dim=-1).double(); we = w[t, k].double()
        count[e] = t.numel(); mass[e] = we.sum(); reap[e] = (we * nrm).sum(); ean[e] = nrm.sum()
        maxabs[e] = o.abs().max().double()
        y_hat.index_add_(0, t, o * w[t, k, None])
    shared = all(n in W for n in sh_proj)
    if shared:
        sg, su, sd = (dense_weight(W, n) for n in sh_proj)
        s_out = F.linear(F.silu(F.linear(x, sg)) * F.linear(x, su), sd).float()
        gname = f"{base}shared_expert_gate.weight"
        y_hat += (torch.sigmoid(F.linear(x, W[gname].to(dev).to(torch.bfloat16)).float()) * s_out) if gname in W else s_out
    rel = ((y_hat - y.float()).norm(dim=-1) / y.float().norm(dim=-1).clamp_min(1e-6))
    res["validation"][str(L)] = {"rows": T, "rel_err_median": rel.median().item(), "rel_err_mean": rel.mean().item(),
                                 "shared_included": shared}
    res["layers"][str(L)] = {"tokens": T, "count": count.tolist(), "mass": mass.tolist(), "reap": reap.tolist(),
                             "ean": ean.tolist(), "maxabs": maxabs.tolist()}
    log(f"layer {L}: {T} rows, rel err median {rel.median().item():.4f}, experts hit {(count > 0).sum().item()}, "
        f"{time.time()-t0:.0f}s")
    json.dump(res, open(os.path.join(a.out, "reap_stats.json"), "w"))
    del W, x, y
    torch.cuda.empty_cache() if dev.startswith("cuda") else None
log("DONE")
