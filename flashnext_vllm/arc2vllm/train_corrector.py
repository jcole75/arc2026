#!/usr/bin/env python3
"""Additive MoE correctors for a pruned Flash-Next (Son, 23-Oct: "spend some on a corrector").

Per MoE layer, a small gated MLP C(x) = (silu(x Gc^T) * (x Uc^T)) Dc^T (the expert shape, its own width --width) is
added to the pruned block's output, trained so that pruned + C re-predicts the unpruned block on the same input:
    target(x) = routed_512(x) - routed_kept(x)        (the shared expert and its gate are the same in both: they cancel)
The pruned model's own experts, router rows and shared expert stay exactly as served; only C is new, so a layer whose
corrector does not beat "no corrector" on held-out rows gets none.
Inputs are MoE block inputs captured from the pruned model itself (fnx plugin ARC2_FNX_MOE_CAPTURE on the student),
so each layer learns on what the pruned model really feeds it. Teacher = the W4A16 hybrid's 512 INT4 experts and full
router; student = the same hybrid cut with MASK (router rows of the kept experts, prune_experts.py's order), computed
with repair_moe.py's block (validated against the server's captured outputs: student_vs_server_val in the report).

Training: random gate / up (fixed seed), the down projection in closed form by ridge regression on those features
(lam picked on held-out rows), then Adam on all three from there (lr --lr, warmup, gradient clipping, cosine decay;
loss ||C(x) - target||^2 / ||y_teacher||^2). The lowest held-out error of (student + C) against the teacher among no
corrector, the ridge fit and every Adam epoch wins. (23-Oct box 1: Adam alone from zero at lr 1e-3 diverged in its
first epoch on most layers and ended worse than no corrector; the ridge start rules that out.)
Output: OUT/corrector.safetensors (BF16; per layer model.language_model.layers.L.mlp.corrector.{gate,up,down}.weight,
gate / up [W, H], down [H, W]) + OUT/corrector_report.json (per layer: plain_val, corrected_val, closed, ...), served
by the arc2_fnx_plugins moe_corrector plugin (ARC2_FNX_CORRECTOR=<corrector.safetensors>).

Usage: train_corrector.py TEACHER_DIR MASK.json CAPTURE_DIR OUT_DIR [--layers 0-47] [--width 1024] [--epochs 8]
       [--lr 1e-3] [--batch 4096] [--max-train N] [--max-val N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_moe as rm  # noqa: E402

NAME = "model.language_model.layers.{}.mlp.corrector.{}.weight"


def corrector_out(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """The plugin's forward: gate / up [W, H], down [H, W] (nn.Linear orientation)."""
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def features(x, gate, up):
    return F.silu(x @ gate.T) * (x @ up.T)


@torch.no_grad()
def ridge_down(x_tr, d_tr, x_va, yt_va, ys_va, gate, up, lambdas, batch):
    """For fixed gate / up, the down projection in closed form: D^T = (F^T F + lam I)^-1 F^T d (F = the features),
    lam (relative to the mean feature energy) picked by held-out error with the BF16 weights the server runs."""
    w = gate.shape[0]
    ftf = torch.zeros(w, w, device=x_tr.device, dtype=torch.float64)
    ftd = torch.zeros(w, d_tr.shape[1], device=x_tr.device, dtype=torch.float64)
    for i in range(0, x_tr.shape[0], batch):
        f = features(x_tr[i:i + batch].float(), gate, up).double()
        ftf += f.T @ f
        ftd += f.T @ d_tr[i:i + batch].double()
    scale = float(torch.diagonal(ftf).mean())
    best = (None, None, rm.rel_err(ys_va, yt_va))
    eye = torch.eye(w, device=x_tr.device, dtype=torch.float64)
    for lam in lambdas:
        down = torch.linalg.solve(ftf + lam * scale * eye, ftd).T.float()
        wb = [t.to(torch.bfloat16) for t in (gate, up, down)]
        c = rm.batched(lambda b: corrector_out(b, *wb).float(), x_va, batch)
        val = rm.rel_err(ys_va + c, yt_va)
        if val < best[2]:
            best = (down, lam, val)
    return best


def fit_layer(x_tr, d_tr, n_tr, x_va, d_va, yt_va, ys_va, width, a, dev):
    """One layer's corrector. Random gate / up (fixed seed), then the down projection by ridge (closed form, never
    worse than no corrector on the training rows), then Adam on all three from there (warmup, clipping, cosine decay,
    a.lr); the lowest held-out error of: no corrector, the ridge fit, any Adam epoch wins. d_* = teacher - student
    (fp32), n_tr = ||y_teacher||^2 per train row. Returns (bf16 weights or None, stats)."""
    h = x_tr.shape[1]
    g = torch.Generator(device="cpu").manual_seed(20261023)
    gate = (torch.randn(width, h, generator=g) / math.sqrt(h)).to(dev)
    up = (torch.randn(width, h, generator=g) / math.sqrt(h)).to(dev)
    plain = rm.rel_err(ys_va, yt_va)
    down, lam, ridge_val = ridge_down(x_tr, d_tr, x_va, yt_va, ys_va, gate, up, a.ridge, a.batch)
    best, best_val, how = None, plain, "none"
    if down is not None:
        best, best_val, how = [t.to(torch.bfloat16) for t in (gate, up, down)], ridge_val, "ridge"
    else:
        down = torch.zeros(h, width, device=dev)
    curve, train_curve = [], []
    if a.epochs:
        params = [t.clone().requires_grad_() for t in (gate, up, down)]
        opt = torch.optim.Adam(params, lr=a.lr)
        steps = a.epochs * math.ceil(x_tr.shape[0] / a.batch)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        for ep in range(a.epochs):
            perm = torch.randperm(x_tr.shape[0], device=dev)
            tot, den = 0.0, 0.0
            for i in range(0, x_tr.shape[0], a.batch):
                idx = perm[i:i + a.batch]
                err = ((corrector_out(x_tr[idx].float(), *params) - d_tr[idx]) ** 2).sum()
                loss = err / n_tr[idx].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                tot, den = tot + err.item(), den + float(n_tr[idx].sum())
            train_curve.append(round(tot / den, 6))
            with torch.no_grad():  # held-out error with the BF16 weights the server will run
                wb = [t.detach().to(torch.bfloat16) for t in params]
                c = rm.batched(lambda b: corrector_out(b, *wb).float(), x_va, a.batch)
                val = rm.rel_err(ys_va + c, yt_va)
            curve.append(round(val, 6))
            if val < best_val:
                best_val, best, how = val, [t.clone() for t in wb], f"adam{ep + 1}"
    stats = {"plain_val": round(plain, 6), "ridge_val": round(ridge_val, 6), "ridge_lambda": lam,
             "corrected_val": round(best_val, 6), "closed": round(1 - best_val / plain, 4) if plain > 0 else 0.0,
             "won": how, "curve_val": curve, "curve_train": train_curve,
             "corr_train_target_rel": round(float((d_tr ** 2).sum() / n_tr.sum()), 6)}
    return best, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher", type=Path, help="the unpruned W4A16 hybrid dir")
    ap.add_argument("mask", type=Path, help="the pruned model's arc2-keep-v1 mask (512 expert ids)")
    ap.add_argument("capture", type=Path, help="ARC2_FNX_MOE_CAPTURE dir of the pruned model: train/ and heldout/")
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", default="0-47")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ridge", default="1e-4,1e-3,1e-2,1e-1,1",
                    help="ridge strengths (relative to the mean feature energy) tried for the closed-form down projection")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=16384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    a.ridge = [float(v) for v in str(a.ridge).split(",") if v]
    from safetensors.torch import save_file

    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = rm.Checkpoint(a.teacher)
    cfg = json.loads((a.teacher / "config.json").read_text())
    n_experts = int(cfg.get("text_config", cfg)["num_experts"])
    keep = {int(k): sorted(v) for k, v in json.loads(a.mask.read_text())["keep"].items()}
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"teacher": str(a.teacher), "mask": str(a.mask), "capture": str(a.capture),
              "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "layers": []}
    out: dict[str, torch.Tensor] = {}
    t_all = time.time()
    for layer in rm.parse_layers(a.layers):
        t0 = time.time()
        row = {"layer": layer, "kept": len(keep[layer])}
        x_tr, _ = rm.load_capture(a.capture / "train", layer)
        x_va, y_cap = rm.load_capture(a.capture / "heldout", layer, want_y=True)
        if x_tr is None or x_va is None:
            row["skipped"] = "no capture"
            report["layers"].append(row)
            continue
        if a.max_val and x_va.shape[0] > a.max_val:
            x_va, y_cap = x_va[:a.max_val], None if y_cap is None else y_cap[:a.max_val]
        if a.max_train and x_tr.shape[0] > a.max_train:
            x_tr = x_tr[:a.max_train]
        x_tr, x_va = x_tr.to(dev), x_va.to(dev)
        ex = rm.load_experts(ck, layer, n_experts, dev)
        p = rm.PRE.format(layer)
        router = ck.get(p + "gate.weight").to(dev)
        shared = [ck.get(p + f"shared_expert.{n}_proj.weight").to(dev) for n in ("gate", "up", "down")]
        shared.append(ck.get(p + "shared_expert_gate.weight").to(dev))
        all_ids = torch.arange(n_experts, device=dev)
        kept = torch.tensor(keep[layer], device=dev)

        def teacher(b):
            return rm.block_bf16(b, router, all_ids, ex, shared)

        def student(b):
            return rm.block_bf16(b, router[kept], kept, ex, shared)

        yt_tr = rm.batched(teacher, x_tr, a.batch)
        d_tr = yt_tr - rm.batched(student, x_tr, a.batch)
        n_tr = (yt_tr ** 2).sum(-1)
        del yt_tr
        yt_va, ys_va = rm.batched(teacher, x_va, a.batch), rm.batched(student, x_va, a.batch)
        if y_cap is not None:
            row["student_vs_server_val"] = round(rm.rel_err(ys_va, y_cap.to(dev)), 6)
        d_va = yt_va - ys_va
        w, stats = fit_layer(x_tr, d_tr, n_tr, x_va, d_va, yt_va, ys_va, a.width, a, dev)
        row.update(stats, n_train=int(x_tr.shape[0]), n_val=int(x_va.shape[0]), seconds=round(time.time() - t0, 1),
                   corrected=w is not None)
        if w is not None:
            for n, t in zip(("gate", "up", "down"), w):
                out[NAME.format(layer, n)] = t.cpu().contiguous()
        report["layers"].append(row)
        report["seconds"] = round(time.time() - t_all, 1)
        (a.out / "corrector_report.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("curve_val", "curve_train")}), flush=True)
        del ex, x_tr, x_va, d_tr, n_tr, yt_va, ys_va, d_va
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    rows = [r for r in report["layers"] if "plain_val" in r]
    if rows:
        report["mean_plain_val"] = round(sum(r["plain_val"] for r in rows) / len(rows), 6)
        report["mean_corrected_val"] = round(sum(r["corrected_val"] for r in rows) / len(rows), 6)
        report["corrected_layers"] = sum(1 for r in rows if r.get("corrected"))
    save_file(out, str(a.out / "corrector.safetensors"), metadata={"mask": a.mask.name, "width": str(a.width)})
    (a.out / "corrector_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report.get(k) for k in ("mean_plain_val", "mean_corrected_val", "corrected_layers", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
