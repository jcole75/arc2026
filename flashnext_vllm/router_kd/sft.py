#!/usr/bin/env python3
"""LoRA SFT of the served Flash-Next on its own replies (ARC-2 FN SFT step, 2026-10-25; plan docs/experiments/fnx_sft_rl_20261025.md).

Model: router_kd's loader (Albucino W4A16 + FP8 PLE, ``--experts dense``, optionally pruned with ``--mask``, e.g. the served
keep256_reapsum_tau), all base weights frozen, LoRA (``lora.py``, fp32 masters, r 32 / alpha 64 by default) on the QSA q/k/v/o and
GatedDeltaNet in_proj_qkv / in_proj_z / out_proj projections.  Data: arc2_examples.py examples (served-template tokens, targets = the
model's reply).  Loop: train.py's windowed scheme -- reply targets covered by windows of at most ``--max-window`` tokens starting ``--margin``
before them, the prefix advanced by no-grad chunked prefill, each window with grad against a FrozenCache; loss = mean CE of the reply
tokens (lm_head at the target rows only, chunked over the 248k vocabulary), an AdamW step every ``--targets-per-step`` targets (betas 0.9 /
0.95, no weight decay, clip 1, warmup + cosine).  Held: mean CE / top-1 on the selection's held split before training and every
``--eval-every`` steps.  Exports ``<out>/adapter-best`` and ``<out>/adapter-last`` (adapter.safetensors + adapter.json), and, at the end,
``<out>/merged-dense.safetensors``: W + scale B A under the checkpoint names for apply_dense_overlay.py.
``--merge-check``: held CE of base / adapter / merged-BF16 / merged-INT8-emulated (requant_dense's sym int8 g128) after training.
``--probe 8192,16384``: peak memory and seconds of one forward + backward window at each length on the first train sequence, then exit.

    python -m scripts.router_kd.sft --config M --dense M --experts dense --kernels torch_segmented --examples EX --out OUT \\
        [--mask keep256_reapsum_tau.json] [--lr 1e-5] [--epochs 1] [--budget-min 120] [--merge-check]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import data
from scripts.router_kd import long_context as lc
from scripts.router_kd import lora
from scripts.router_kd import model as rm
from scripts.router_kd import runner

CE_CHUNK = 2048  # target rows per lm_head chunk (248k-vocab fp32 logits: ~2 GB per 2048 rows)


def target_ids(seq: dict[str, Any], positions: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(seq["input_ids"]).long()[positions + 1]


def ce_backward_through(h: torch.Tensor, rows: torch.Tensor, head, tgt: torch.Tensor, *, scale: float) -> tuple[float, int]:
    """CE of rows ``rows`` of the window's hidden states ``h`` [S, H] against ``tgt``: accumulate the rows' gradient chunk by chunk on a
    detached leaf, then push it through the stack once.  Returns (sum CE, top-1 hits)."""
    sel = h.index_select(0, rows.to(h.device))
    leaf = sel.detach().requires_grad_(True)
    tgt = tgt.to(h.device)
    total, hits = 0.0, 0
    for a in range(0, len(rows), CE_CHUNK):
        logits = head(leaf[a:a + CE_CHUNK]).float()
        loss = F.cross_entropy(logits, tgt[a:a + CE_CHUNK], reduction="sum")
        (loss * scale).backward()
        total += float(loss.detach())
        hits += int((logits.argmax(-1) == tgt[a:a + CE_CHUNK]).sum())
        del logits, loss
    sel.backward(leaf.grad)
    return total, hits


@torch.no_grad()
def held_ce(model, held: list[dict], *, chunk: int) -> dict[str, Any]:
    head = lc.lm_head(model)
    tot, hits, n, per = 0.0, 0, 0, []
    lc.text_model(model).eval()
    for seq in held:
        pos = runner.positions_of(seq)
        h = runner.hidden_at(model, runner.model_inputs(model, seq), pos, chunk=chunk)
        tgt = target_ids(seq, pos).to(h.device)
        s = 0.0
        for a in range(0, len(pos), CE_CHUNK):
            logits = head(h[a:a + CE_CHUNK]).float()
            s += float(F.cross_entropy(logits, tgt[a:a + CE_CHUNK], reduction="sum"))
            hits += int((logits.argmax(-1) == tgt[a:a + CE_CHUNK]).sum())
        tot += s
        n += len(pos)
        per.append(s / max(1, len(pos)))
    return {"held_ce": tot / max(1, n), "held_top1": hits / max(1, n), "targets": n, "sequences": len(held),
            "seq_ce": [round(x, 5) for x in per]}


class SFTTrainer:
    def __init__(self, model, adapters, *, lr, warmup, total_steps, targets_per_step, max_window, margin, chunk, log, clip=1.0):
        self.model, self.adapters, self.log = model, adapters, log
        self.params = lora.parameters(adapters)
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        self.total = max(1, total_steps)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + math.cos(math.pi * min(s, self.total) / self.total)))
        self.targets_per_step, self.max_window, self.margin, self.chunk, self.clip = targets_per_step, max_window, margin, chunk, clip
        self.step = 0
        self.acc_targets, self.acc_ce, self.acc_hits, self.acc_windows = 0, 0.0, 0, 0
        self.t0 = time.time()
        self.tokens_grad = self.tokens_nograd = 0
        self.opt.zero_grad(set_to_none=True)

    def sequence(self, seq: dict[str, Any], on_step) -> bool:
        positions = runner.positions_of(seq)
        tgt_all = target_ids(seq, positions)
        inputs = runner.model_inputs(self.model, seq)
        head = lc.lm_head(self.model)
        cache = lc.new_cache(self.model)
        filled = 0
        windows = runner.plan_windows(positions, max_window=self.max_window, margin=self.margin)
        for wi, (w0, w1, idx) in enumerate(windows):
            if w0 > filled:
                lc.prefill(self.model, inputs, cache, filled, w0, chunk=self.chunk)
                self.tokens_nograd += w0 - filled
                filled = w0
            ctx = lc.FrozenCache(cache, self.model) if w0 > 0 else contextlib.nullcontext()
            with ctx:
                h = lc.window_hidden(self.model, inputs, cache, w0, w1)
                ce, hits = ce_backward_through(h, positions[idx] - w0, head, tgt_all[idx], scale=1.0 / self.targets_per_step)
                del h
            if not math.isfinite(ce):
                self.log(json.dumps({"stop": "non-finite loss", "seq": seq["id"], "window": [w0, w1]}))
                return False
            self.tokens_grad += w1 - w0
            self.acc_targets += len(idx)
            self.acc_ce += ce
            self.acc_hits += hits
            self.acc_windows += 1
            if wi + 1 < len(windows):
                lc.prefill(self.model, inputs, cache, w0, w1, chunk=self.chunk)
                self.tokens_nograd += w1 - w0
                filled = w1
            if self.acc_targets >= self.targets_per_step:
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, self.clip))
                self.opt.step()
                self.sched.step()
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                dt = time.time() - self.t0
                self.log(json.dumps({"step": self.step, "ce": self.acc_ce / max(1, self.acc_targets), "top1": self.acc_hits / max(1, self.acc_targets),
                                     "targets": self.acc_targets, "windows": self.acc_windows, "grad_norm": gnorm,
                                     "lr": self.sched.get_last_lr()[0], "grad_tok_s": round(self.tokens_grad / dt),
                                     "nograd_tok_s": round(self.tokens_nograd / dt), "s": round(dt),
                                     "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}))
                self.acc_targets, self.acc_ce, self.acc_hits, self.acc_windows = 0, 0.0, 0, 0
                if not math.isfinite(gnorm) or on_step() is False:
                    return False
        return True


def probe(model, adapters, seq: dict, lengths: list[int], log) -> list[dict]:
    """One forward + backward of a window of each length (prefix-free, targets = every position) on ``seq`` (tiled if shorter)."""
    head = lc.lm_head(model)
    out = []
    ids_full = torch.as_tensor(seq["input_ids"]).long()
    for n in lengths:
        ids = ids_full.repeat(math.ceil((n + 1) / len(ids_full)))[: n + 1]
        s = {"id": f"probe{n}", "input_ids": ids[:n], "targets": torch.arange(1, n)}
        inputs = runner.model_inputs(model, s)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            h = lc.window_hidden(model, inputs, lc.new_cache(model), 0, n)
            ce_backward_through(h, torch.arange(0, n - 1), head, ids[1:n], scale=1.0 / n)
            del h
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            r = {"length": n, "seconds": round(time.time() - t, 2), "tok_s": round(n / (time.time() - t)),
                 "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
        except torch.OutOfMemoryError as e:
            r = {"length": n, "oom": str(e)[:200]}
        for m in adapters.values():
            m.lora_A.grad = m.lora_B.grad = None
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        log(json.dumps({"probe": r}))
        out.append(r)
    return out


def merge_check(model, adapters, held, *, chunk) -> dict[str, Any]:
    """Held CE of base / adapter / merged-BF16 / merged-INT8 (emulated) / base-INT8 (emulated): the INT8 requant must not wash out the delta."""
    res = {"adapter": held_ce(model, held, chunk=chunk)["held_ce"]}
    with lora.Swap(adapters, merged=False):
        res["base"] = held_ce(model, held, chunk=chunk)["held_ce"]
    with lora.Swap(adapters, merged=False, fn=lora.int8_roundtrip):
        res["base_int8"] = held_ce(model, held, chunk=chunk)["held_ce"]
    with lora.Swap(adapters, merged=True):
        res["merged_bf16"] = held_ce(model, held, chunk=chunk)["held_ce"]
    with lora.Swap(adapters, merged=True, fn=lora.int8_roundtrip):
        res["merged_int8"] = held_ce(model, held, chunk=chunk)["held_ce"]
    gain_bf16, gain_int8 = res["base"] - res["merged_bf16"], res["base_int8"] - res["merged_int8"]
    res["delta_kept_after_int8"] = gain_int8 / gain_bf16 if gain_bf16 else None
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--mask", type=Path, default=None, help="arc2-keep-v1 mask to train the pruned model as served (default unpruned)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=float, default=64.0)
    p.add_argument("--targets", default=",".join(lora.DEFAULT_TARGETS))
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--targets-per-step", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-window", type=int, default=8192)
    p.add_argument("--margin", type=int, default=1024)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--max-held-tokens", type=int, default=400_000)
    p.add_argument("--budget-min", type=float, default=None)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--merge-check", action="store_true")
    p.add_argument("--probe", default="", help="comma list of window lengths: measure one fwd+bwd each and exit")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    log = runner.jsonl_log(a.out / "sft.jsonl")

    def say(msg):
        print(msg, flush=True)
        try:
            log(json.loads(msg))
        except (json.JSONDecodeError, TypeError):
            log({"msg": str(msg)})

    t_start = time.time()
    kept, plan = rm.kept_from_mask(a.mask) if a.mask else (None, {"sha256": None})
    model = rm.load_from_args(a, kept=kept, log=say)
    adapters = lora.apply(model, r=a.r, alpha=a.alpha, targets=[t for t in a.targets.split(",") if t])
    say(json.dumps({"lora_modules": len(adapters), "lora_params": sum(p.numel() for p in lora.parameters(adapters)),
                    "census_gib": rm.memory_census(model), "load_s": round(time.time() - t_start)}))
    ids = runner.seeded_shuffle(data.selection_ids(a.examples, "train"), a.seed)
    if a.probe:
        seq = next(runner.iter_sequences(a.examples, ids[:1], meta=a.config))
        say(json.dumps({"PROBE": probe(model, adapters, seq, [int(x) for x in a.probe.split(",")], say)}))
        return 0
    from scripts.router_kd import mask_ladder as ml  # noqa: PLC0415

    held = ml.held_sequences(a.examples, a.config, max_tokens=a.max_held_tokens, max_sequences=None)
    sel = json.loads((a.examples / "selection.json").read_text())
    total_steps = max(1, int(sel["train"]["targets"] * a.epochs // a.targets_per_step))
    meta = {"mask_sha256": plan.get("sha256"), "mask": str(a.mask) if a.mask else None, "examples": str(a.examples), "lr": a.lr,
            "epochs": a.epochs, "targets_per_step": a.targets_per_step, "max_window": a.max_window}
    tr = SFTTrainer(model, adapters, lr=a.lr, warmup=a.warmup, total_steps=total_steps, targets_per_step=a.targets_per_step,
                    max_window=a.max_window, margin=a.margin, chunk=a.chunk, log=say)
    h0 = held_ce(model, held, chunk=a.chunk)
    say(json.dumps({"step": 0, **{k: v for k, v in h0.items() if k != "seq_ce"}}))
    best = {"ce": h0["held_ce"], "step": 0}
    lora.save_adapter(adapters, a.out / "adapter-best", dict(meta, step=0, held_ce=h0["held_ce"]))
    budget_s = a.budget_min * 60 if a.budget_min else None
    stop = {"why": None}

    def on_step():
        if a.eval_every and tr.step % a.eval_every == 0:
            r = held_ce(model, held, chunk=a.chunk)
            say(json.dumps({"step": tr.step, **{k: v for k, v in r.items() if k != "seq_ce"}, "best": best["ce"]}))
            if r["held_ce"] < best["ce"]:
                best.update(ce=r["held_ce"], step=tr.step)
                lora.save_adapter(adapters, a.out / "adapter-best", dict(meta, step=tr.step, held_ce=r["held_ce"]))
        if a.save_every and tr.step % a.save_every == 0:
            lora.save_adapter(adapters, a.out / "adapter-last", dict(meta, step=tr.step))
        if budget_s and time.time() - t_start > budget_s:
            stop["why"] = "budget"
            return False
        return True

    for ep in range(a.epochs):
        for seq in runner.iter_sequences(a.examples, ids, meta=a.config):
            if "error" in seq:
                say(json.dumps({"skip": seq["id"], "error": seq["error"]}))
                continue
            if not tr.sequence(seq, on_step):
                stop["why"] = stop["why"] or "stopped"
                break
        if stop["why"]:
            break
    else:
        stop["why"] = "data exhausted"
    final = held_ce(model, held, chunk=a.chunk)
    say(json.dumps({"step": tr.step, **{k: v for k, v in final.items() if k != "seq_ce"}, "final": True, "stop": stop["why"]}))
    lora.save_adapter(adapters, a.out / "adapter-last", dict(meta, step=tr.step, held_ce=final["held_ce"]))
    if final["held_ce"] < best["ce"]:
        best.update(ce=final["held_ce"], step=tr.step)
        lora.save_adapter(adapters, a.out / "adapter-best", dict(meta, step=tr.step, held_ce=final["held_ce"]))
    lora.load_adapter(adapters, a.out / "adapter-best" / "adapter.safetensors")
    ck.write_safetensors(a.out / "merged-dense.safetensors", lora.merged_tensors(adapters),
                         {"format": "arc2-dense-overlay-v1", "adapter_step": str(best["step"]), "mask_sha256": str(plan.get("sha256"))})
    res = {"held_ce_before": h0["held_ce"], "held_ce_best": best["ce"], "best_step": best["step"], "steps": tr.step, "stop": stop["why"],
           "grad_tokens": tr.tokens_grad, "nograd_tokens": tr.tokens_nograd, "seconds": round(time.time() - t_start)}
    if a.merge_check:
        res["merge_check"] = merge_check(model, adapters, held, chunk=a.chunk)
    (a.out / "sft_result.json").write_text(json.dumps(res, indent=1) + "\n")
    say(json.dumps({"SFT_DONE": res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
