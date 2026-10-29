#!/usr/bin/env python3
"""Router + shared-expert repair of a pruned Flash-Next checkpoint, one MoE layer at a time (layer-local distillation).

Son's plan (22-Oct): prune, retrain so the pruned model re-predicts the unpruned one, prune again (512 -> 408 -> 328
-> 256). This is the retrain step. For each MoE layer:
  teacher  the unpruned layer: all 512 INT4 experts of the W4A16 hybrid, its BF16 router and shared expert;
  student  the mask's experts, frozen (the same INT4 values, so serving needs no new format), with trainable BF16
           parts: the kept router rows, the shared expert (gate / up / down) and the shared-expert gate. The shared
           expert runs on every token, so it can stand in for the average contribution of the dropped experts.
Inputs are MoE block inputs captured from the model being repaired (fnx plugin ARC2_FNX_MOE_CAPTURE): round 1 the
unpruned model, later rounds the previous round's repaired model, so later layers learn on what the pruned model
really feeds them. The target is always the teacher layer on that same input. The block is vLLM's Qwen3Next one:
    y = sum_k w_k E_k(x) + sigmoid(x . g) S(x),   w = top-10 of softmax(x R^T), renormalized,
    E(x) = (silu(x Wg) * (x Wu)) Wd,  INT4 sym g128: W = (q - 8) * scale.
Two steps per layer, each scored on held-out rows with the BF16 weights the server will load:
  1. refit_down: the shared expert's down projection re-solved in closed form (ridge toward its old value) onto the
     teacher output minus the kept experts' output; the ridge weight is picked on held-out rows.
  2. Adam on the router rows and the whole shared expert from there (loss ||y_s - y_t||^2 / ||y_t||^2 per batch, fp32
     copies, cosine decay, two learning-rate scales at 1e-5 / 2e-6: round 1's 2e-4 / 5e-5 overshot on every layer);
     the (scale, epoch) with the lowest held-out error is kept.
A layer where neither beats its starting weights on held-out rows keeps them ("patched": false in the report). Every
trained layer is written, so the patch alone turns a checkpoint pruned from the unpruned one with this mask into the
repaired model.
Report checks: the teacher forward against the server's captured outputs (held-out split, where the capture keeps
them), the routing mass the mask drops, plain pruned vs repaired held-out error.
Output: OUT/repair_patch.safetensors (BF16, the pruned checkpoint's names: mlp.gate.weight [K, H] with rows in
ascending expert id, as prune_experts.py writes them; mlp.shared_expert.{gate,up,down}_proj.weight;
mlp.shared_expert_gate.weight) and OUT/repair_report.json (one row per layer, rewritten after every layer).

Usage: repair_moe.py TEACHER_DIR MASK.json CAPTURE_DIR OUT_DIR [--layers 0-47] [--epochs 12] [--batch 8192]
       [--init-patch PATCH --init-mask MASK]   (a later round starts from the previous round's repair)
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

PRE = "model.language_model.layers.{}.mlp."
TOPK, GROUP = 10, 128


def parse_layers(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class Checkpoint:
    """Tensor reads by name through the index, with one open handle per shard."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self.path = Path(path)
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._open, self._handles = safe_open, {}

    def get(self, name: str) -> torch.Tensor:
        f = self.map[name]
        if f not in self._handles:
            self._handles[f] = self._open(str(self.path / f), framework="pt", device="cpu")
        return self._handles[f].get_tensor(name)


def unpack_int4(qweight: torch.Tensor) -> torch.Tensor:
    """auto_gptq int4: int32 [..., K/8, N] -> int32 [..., K, N] in 0..15 (8 nibbles per word, low first)."""
    *lead, rows, cols = qweight.shape
    parts = [(qweight >> (4 * i)) & 0xF for i in range(8)]
    return torch.stack(parts, dim=-2).reshape(*lead, rows * 8, cols)


def dequant(qweight: torch.Tensor, scales: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """[E, K/8, N] int32 + [E, K/G, N] fp16 -> bf16 [E, K, N]: (q - 8) * scale (sym, zero 8)."""
    q = unpack_int4(qweight).float() - 8.0
    return (q * scales.float().repeat_interleave(group, dim=-2)).to(torch.bfloat16)


def load_experts(ck: Checkpoint, layer: int, n_experts: int, device, chunk: int = 64) -> dict[str, torch.Tensor]:
    """gate / up [E, H, I] and down [E, I, H] in bf16 on `device` (x @ W orientation)."""
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        parts = []
        for lo in range(0, n_experts, chunk):
            ids = range(lo, min(n_experts, lo + chunk))
            qw = torch.stack([ck.get(f"{PRE.format(layer)}experts.{e}.{proj}.qweight") for e in ids]).to(device)
            sc = torch.stack([ck.get(f"{PRE.format(layer)}experts.{e}.{proj}.scales") for e in ids]).to(device)
            parts.append(dequant(qw, sc))
        out[proj] = torch.cat(parts)
    return out


@torch.no_grad()
def expert_outputs(x: torch.Tensor, gids: torch.Tensor, ex: dict[str, torch.Tensor]) -> torch.Tensor:
    """x bf16 [T, H], gids [T, k] (ids into ex) -> bf16 [T, k, H]: each slot's expert applied to its token."""
    t, k = gids.shape
    flat = gids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=ex["gate_proj"].shape[0]).tolist()
    xs = x.index_select(0, order // k)
    out = torch.empty_like(xs)
    start = 0
    for e, c in enumerate(counts):
        if c:
            seg = xs[start:start + c]
            out[start:start + c] = (F.silu(seg @ ex["gate_proj"][e]) * (seg @ ex["up_proj"][e])) @ ex["down_proj"][e]
            start += c
    res = torch.empty_like(out)
    res[order] = out
    return res.view(t, k, -1)


def route(logits: torch.Tensor):
    """vLLM's Qwen3Next routing: fp32 softmax, top-10, renormalized."""
    w, j = torch.softmax(logits.float(), dim=-1).topk(TOPK, dim=-1)
    return w / w.sum(-1, keepdim=True), j


def shared_out(x, gate, up, down, sgate):
    """Shared expert times its sigmoid gate; weights in nn.Linear orientation [out, in]."""
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T * torch.sigmoid(x @ sgate.T)


@torch.no_grad()
def block_bf16(x, router, kept, ex, sh) -> torch.Tensor:
    """The block as the server runs it (bf16 weights): router rows for `kept` (global ids) + shared expert."""
    w, j = route(x @ router.to(torch.bfloat16).T)
    routed = torch.einsum("tk,tkh->th", w, expert_outputs(x, kept[j], ex).float())
    s = shared_out(x, *(p.to(torch.bfloat16) for p in sh)).float()
    return routed + s


def rel_err(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(((pred.float() - target.float()) ** 2).sum() / (target.float() ** 2).sum())


def batched(fn, x: torch.Tensor, batch: int) -> torch.Tensor:
    return torch.cat([fn(x[i:i + batch]) for i in range(0, x.shape[0], batch)])


def load_capture(d: Path, layer: int, want_y: bool = False):
    files = sorted(d.glob(f"L{layer:02d}_*.pt"))
    if not files:
        return None, None
    parts = [torch.load(f, map_location="cpu") for f in files]
    x = torch.cat([p["x"] for p in parts])
    y = torch.cat([p["y"] for p in parts]) if want_y and all("y" in p for p in parts) else None
    return x, y


def shared_hidden(x, gate, up, sgate) -> torch.Tensor:
    """The shared expert's hidden activations times its sigmoid gate, as the server computes them (bf16): fp32 [T, I].
    The block's shared output is shared_hidden(x) @ down^T."""
    h = (F.silu(x @ gate.to(torch.bfloat16).T) * (x @ up.to(torch.bfloat16).T)).float()
    return h * torch.sigmoid((x @ sgate.to(torch.bfloat16).T).float())


@torch.no_grad()
def refit_down(x_tr, yt_tr, x_va, yt_va, kept, ex, init, a) -> tuple[dict | None, dict]:
    """Closed-form ridge refit of the shared expert's down projection onto what the kept experts miss:
        min ||A Wd^T - T||^2 + lam ||Wd - Wd0||^2,  A = shared_hidden(x) [N, I],  T = y_teacher - routed_student(x)
    (router fixed), lam = rel * trace(A^T A) / I for rel in --ls-lambdas, picked on held-out rows with the BF16 weights
    the server loads. Linear in Wd, so the training-set optimum is exact: no learning rate to tune (round 1's Adam at
    2e-4 / 5e-5 overshot on every layer, arc2fnx-repair-r1l4-1022). Returns (tensors or None if nothing beat the
    start, stats)."""
    gate, up, down, sgate = init["shared"]
    router = init["router"].to(torch.bfloat16)
    n_hidden, dev = down.shape[1], x_tr.device
    ata = torch.zeros(n_hidden, n_hidden, dtype=torch.float64, device=dev)
    att = torch.zeros(n_hidden, down.shape[0], dtype=torch.float64, device=dev)
    for i in range(0, x_tr.shape[0], a.batch):
        xb = x_tr[i:i + a.batch]
        w, j = route(xb @ router.T)
        routed = torch.einsum("tk,tkh->th", w, expert_outputs(xb, kept[j], ex).float())
        A = shared_hidden(xb, gate, up, sgate)
        ata += (A.T @ A).double()
        att += (A.T @ (yt_tr[i:i + a.batch].float() - routed)).double()
    start = rel_err(batched(lambda b: block_bf16(b, init["router"], kept, ex, init["shared"]), x_va, a.batch), yt_va)
    base = float(torch.trace(ata)) / n_hidden
    best, curve = {"err": start, "rel": None, "tensors": None}, {}
    for rel in a.ls_lambdas:
        lam = rel * base
        wd = torch.linalg.solve(ata + lam * torch.eye(n_hidden, dtype=torch.float64, device=dev),
                                att + lam * down.double().T).T.to(torch.bfloat16)
        cand = {"router": init["router"], "shared": [gate, up, wd, sgate]}
        err = rel_err(batched(lambda b: block_bf16(b, cand["router"], kept, ex, cand["shared"]), x_va, a.batch), yt_va)
        curve[str(rel)] = round(err, 6)
        if err < best["err"]:
            best = {"err": err, "rel": rel, "tensors": cand}
    return best["tensors"], {"start_val": round(start, 6), "ls_val": round(best["err"], 6), "ls_lambda": best["rel"],
                             "ls_curve_val": curve}


def train_layer(x_tr, yt_tr, x_va, yt_va, kept, ex, init, a) -> tuple[dict, dict]:
    """Adam on the router rows and the shared expert from `init`. Returns (best bf16 tensors or None if the start wins,
    stats)."""
    plain = batched(lambda b: block_bf16(b, init["router"], kept, ex, init["shared"]), x_va, a.batch)
    plain_err = rel_err(plain, yt_va)
    best = {"err": plain_err, "scale": None, "epoch": 0, "tensors": None}
    steps_per_epoch = max(1, math.ceil(x_tr.shape[0] / a.batch))
    curve = {}
    for scale in a.lr_scales:
        router = init["router"].float().clone().requires_grad_(True)
        shared = [p.float().clone().requires_grad_(True) for p in init["shared"]]
        opt = torch.optim.AdamW([{"params": [router], "lr": a.lr_router * scale},
                                 {"params": shared, "lr": a.lr_shared * scale}], weight_decay=0.0)
        total = a.epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        gen = torch.Generator(device="cpu").manual_seed(a.seed)
        curve[str(scale)] = []
        for ep in range(1, a.epochs + 1):
            perm = torch.randperm(x_tr.shape[0], generator=gen).to(x_tr.device)
            for i in range(0, x_tr.shape[0], a.batch):
                idx = perm[i:i + a.batch]
                xb, yb = x_tr[idx], yt_tr[idx].float()
                w, j = route(xb.float() @ router.T)
                eo = expert_outputs(xb, kept[j], ex).float()
                pred = torch.einsum("tk,tkh->th", w, eo) + shared_out(xb.float(), *shared)
                loss = ((pred - yb) ** 2).sum() / (yb ** 2).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            cand = {"router": router.detach().to(torch.bfloat16), "shared": [p.detach().to(torch.bfloat16) for p in shared]}
            err = rel_err(batched(lambda b: block_bf16(b, cand["router"], kept, ex, cand["shared"]), x_va, a.batch), yt_va)
            curve[str(scale)].append(round(err, 6))
            if err < best["err"]:
                best = {"err": err, "scale": scale, "epoch": ep, "tensors": cand}
    stats = {"adam_start_val": round(plain_err, 6), "adam_val": round(best["err"], 6), "lr_scale": best["scale"],
             "epoch": best["epoch"], "curve_val": curve}
    return best["tensors"], stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher", type=Path, help="unpruned W4A16 hybrid")
    ap.add_argument("mask", type=Path, help="arc2-keep-v1 mask (ids into the 512 teacher experts)")
    ap.add_argument("capture", type=Path, help="ARC2_FNX_MOE_CAPTURE dir with train/ and heldout/")
    ap.add_argument("out", type=Path)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="heldout")
    ap.add_argument("--layers", default="0-47")
    ap.add_argument("--epochs", type=int, default=6, help="Adam epochs after the least-squares refit (0: none)")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr-router", type=float, default=1e-5)
    ap.add_argument("--lr-shared", type=float, default=2e-6)
    ap.add_argument("--lr-scales", default="1,0.3")
    ap.add_argument("--ls-lambdas", default="1e-4,1e-3,1e-2,1e-1,1", help="ridge weights for the down refit (empty: off)")
    ap.add_argument("--max-val", type=int, default=32768, help="cap held-out rows per layer (0: all)")
    ap.add_argument("--max-train", type=int, default=0, help="cap train rows per layer (0: all)")
    ap.add_argument("--init-patch", type=Path, help="previous round's repair_patch.safetensors")
    ap.add_argument("--init-mask", type=Path, help="previous round's mask (the row order of --init-patch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    a.lr_scales = [float(s) for s in a.lr_scales.split(",")]
    a.ls_lambdas = [float(s) for s in a.ls_lambdas.split(",") if s]
    from safetensors.torch import load_file, save_file

    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = Checkpoint(a.teacher)
    cfg = json.loads((a.teacher / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_experts, hidden = int(tc["num_experts"]), int(tc["hidden_size"])
    mask = json.loads(a.mask.read_text())
    keep = {int(k): sorted(v) for k, v in mask["keep"].items()}
    prev = load_file(str(a.init_patch)) if a.init_patch else {}
    prev_keep = ({int(k): sorted(v) for k, v in json.loads(a.init_mask.read_text())["keep"].items()}
                 if a.init_mask else {})
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"teacher": str(a.teacher), "mask": str(a.mask), "capture": str(a.capture), "args": {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "layers": []}
    patch: dict[str, torch.Tensor] = {}
    t_all = time.time()
    for layer in parse_layers(a.layers):
        t0 = time.time()
        row = {"layer": layer, "kept": len(keep[layer])}
        x_tr, _ = load_capture(a.capture / a.train_split, layer)
        x_va, y_cap = load_capture(a.capture / a.val_split, layer, want_y=True)
        if x_tr is None or x_va is None:
            row["skipped"] = "no capture"
            report["layers"].append(row)
            continue
        if a.max_val and x_va.shape[0] > a.max_val:
            x_va, y_cap = x_va[:a.max_val], None if y_cap is None else y_cap[:a.max_val]
        if a.max_train and x_tr.shape[0] > a.max_train:
            x_tr = x_tr[:a.max_train]
        x_tr, x_va = x_tr.to(dev), x_va.to(dev)
        ex = load_experts(ck, layer, n_experts, dev)
        p = PRE.format(layer)
        t_router = ck.get(p + "gate.weight").to(dev)
        t_shared = [ck.get(p + f"shared_expert.{n}_proj.weight").to(dev) for n in ("gate", "up", "down")]
        t_shared.append(ck.get(p + "shared_expert_gate.weight").to(dev))
        all_ids = torch.arange(n_experts, device=dev)
        yt_tr = batched(lambda b: block_bf16(b, t_router, all_ids, ex, t_shared), x_tr, a.batch).to(torch.bfloat16)
        yt_va = batched(lambda b: block_bf16(b, t_router, all_ids, ex, t_shared), x_va, a.batch)
        if y_cap is not None:
            row["teacher_vs_server_val"] = round(rel_err(yt_va, y_cap.to(dev)), 6)
        kept = torch.tensor(keep[layer], device=dev)
        with torch.no_grad():
            probs = torch.softmax((x_va @ t_router.T).float(), dim=-1)
            w, j = probs.topk(TOPK, dim=-1)
            dropped = ~torch.isin(j, kept)
            row["dropped_top10_mass_val"] = round(float((w * dropped).sum() / w.sum()), 6)
        if layer in prev_keep:  # start from the previous round's repair, sliced to this round's kept experts
            pos = {e: i for i, e in enumerate(prev_keep[layer])}
            init_router = prev[p + "gate.weight"].to(dev)[[pos[e] for e in keep[layer]]] if p + "gate.weight" in prev \
                else t_router[kept]
            init_shared = [prev.get(p + f"shared_expert.{n}_proj.weight", t.cpu()).to(dev)
                           for n, t in zip(("gate", "up", "down"), t_shared[:3])]
            init_shared.append(prev.get(p + "shared_expert_gate.weight", t_shared[3].cpu()).to(dev))
        else:
            init_router, init_shared = t_router[kept], t_shared
        start = {"router": init_router, "shared": init_shared}
        ls, ls_stats = refit_down(x_tr, yt_tr, x_va, yt_va, kept, ex, start, a) if a.ls_lambdas else (None, {})
        row.update(ls_stats, plain_val=ls_stats.get("start_val"))
        tensors = ls
        if a.epochs:
            adam, adam_stats = train_layer(x_tr, yt_tr, x_va, yt_va, kept, ex, ls or start, a)
            row.update(adam_stats)
            row.setdefault("plain_val", adam_stats["adam_start_val"])
            tensors = adam or ls
        row["repaired_val"] = min(v for v in (row.get("plain_val"), row.get("ls_val"), row.get("adam_val")) if v is not None)
        row.update(n_train=int(x_tr.shape[0]), n_val=int(x_va.shape[0]), seconds=round(time.time() - t0, 1))
        row["patched"] = tensors is not None
        if tensors is None:  # the starting weights won: write them, so the patch stays complete
            tensors = {"router": init_router.to(torch.bfloat16), "shared": [t.to(torch.bfloat16) for t in init_shared]}
        patch[p + "gate.weight"] = tensors["router"].cpu().contiguous()
        for n, tns in zip(("gate", "up", "down"), tensors["shared"][:3]):
            patch[p + f"shared_expert.{n}_proj.weight"] = tns.cpu().contiguous()
        patch[p + "shared_expert_gate.weight"] = tensors["shared"][3].cpu().contiguous()
        report["layers"].append(row)
        report["seconds"] = round(time.time() - t_all, 1)
        (a.out / "repair_report.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "curve_val"}), flush=True)
        del ex, x_tr, x_va, yt_tr, yt_va
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    rows = [r for r in report["layers"] if "plain_val" in r]
    if rows:
        report["mean_plain_val"] = round(sum(r["plain_val"] for r in rows) / len(rows), 6)
        report["mean_repaired_val"] = round(sum(r["repaired_val"] for r in rows) / len(rows), 6)
        report["patched_layers"] = sum(1 for r in rows if r.get("patched"))
    save_file(patch, str(a.out / "repair_patch.safetensors"), metadata={"mask": a.mask.name})
    (a.out / "repair_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report.get(k) for k in ("mean_plain_val", "mean_repaired_val", "patched_layers", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
