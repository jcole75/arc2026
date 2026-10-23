#!/usr/bin/env python3
"""End-to-end router KD for the pruned Flash-Next (research/router_kd_pilot_runbook.md; design: ARC-2 scripts/moeprune/train_router.py
with ``--window``, commit 753ed79f).

Student: the physically pruned W4 model (mask, routers sliced to the kept rows); only the kept router rows train (fp32 masters, served as
bf16).  Per sequence (train split of the selection, in a seeded order): the reply spans are covered by windows of at most ``--max-window``
tokens that start ``--margin`` tokens before a reply; for each window, the cache of everything before it is advanced with a no-grad chunked
prefill, the window runs with grad against the frozen cache (``long_context.FrozenCache``: forward and backward inside it, per-layer gradient
checkpointing), and the KD loss (CE to the teacher's top-64 + tail, ``kd.kd_ce``) on the window's target positions is backpropagated
(scaled by 1/``--targets-per-step``).  An optimizer step (AdamW, betas 0.9/0.95, no weight decay, clip 1.0, linear warmup + cosine) follows
every ``--targets-per-step`` target tokens.  The routers change mid-sequence, so later windows read a cache built with slightly older routers
(truncated-backprop staleness, as in any windowed scheme).

Held-out KL (coarse top-64 + tail vs the teacher cache) before training and every ``--eval-every`` steps; the best routers by held-out KL
are exported as an ``arc-router-override-v1`` directory (``scripts/expert_prune.py`` ``load_router_override`` / ``ARC3_ROUTER_OVERRIDE``),
round-trip checked.  ``--save-every N`` also exports, every N optimizer steps, the current routers to ``router-override-last/`` and the
best so far to ``router-override/`` (each written to a temporary directory, then swapped in), so a run killed at a hard deadline still
leaves a usable override; the end-of-run export overwrites both.

``--mse-weight W`` (default 0: logit KD only, the training is unchanged) adds ARC-2's per-layer MSE term (``w4_experts.LayerMSE``): the
student is then the teacher-sized model in masked mode (all experts resident, +21.8 GiB for the base mask), every MoE block of the window
also computes the unpruned block on its own input (original router, all experts, no grad; again in the checkpoint recompute), and each
window adds ``W * mean over layers of mse_l * targets / --targets-per-step`` to its loss, so a step's objective is the mean KD CE per target
plus ``W`` x the target-weighted mean of the layer-mean relative MSE (ARC-2's ``KD + --local-weight * local``, layers averaged as there).
The prefix (no grad) has no MSE term.  ``train_log.jsonl`` gets ``mse`` (and per layer, ``mse_layers``).

Stops: ``--budget-min`` reached (saves first), a non-finite loss, or held-out KL above ``--stop-ratio`` x the best for two evals in a row.

    python -m scripts.router_kd.train --config META --dense DIR --experts CACHE --examples EXDIR --teacher TDIR \\
        --mask configs/flashnext/prune375nu_arc3_capture_20261018.json --out RUN_DIR [--budget-min 150] [--mse-weight 1] [--save-every 5]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import data
from scripts.router_kd import kd
from scripts.router_kd import long_context as lc
from scripts.router_kd import model as rm
from scripts.router_kd import runner
from scripts.router_kd import w4_experts as w4

DEFAULT_MASK = Path(__file__).resolve().parents[2] / "configs/flashnext/prune375nu_arc3_capture_20261018.json"


# ------------------------------------------------------------------------------------------------------------------------- export
def router_rows(model) -> dict[int, torch.Tensor]:
    """Router rows per layer in the kept order (ascending original id); in masked mode the kept rows of the full router."""
    out = {}
    for li, block in enumerate(rm.moe_blocks(model)):
        w = block.gate.weight.detach()
        out[li] = (w if block.gate.keep is None else w[block.gate.keep]).float().cpu().clone()
    return out


def replace_dir(final: Path, write) -> dict[str, Any]:
    """``write(tmp_dir)`` into ``final.tmp``, then swap it in for ``final`` (the old one is removed only after the swap)."""
    tmp, old = final.with_name(final.name + ".tmp"), final.with_name(final.name + ".old")
    for d in (tmp, old):
        if d.exists():
            shutil.rmtree(d)
    res = write(tmp)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)
    return dict(res, dir=str(final))


def export_override(rows: dict[int, torch.Tensor], plan: dict[str, Any], out_dir: Path, *, source: dict[str, Any],
                    validate_plan: bool = True) -> dict[str, Any]:
    """Router rows (fp32, kept order = ascending original id) -> ``out_dir`` in the ``arc-router-override-v1`` format, then the round trip
    through ``expert_prune.load_router_override`` + ``router_override_tensors`` must return the same BF16 bits.
    Without ARC-3's expert_prune (ARC-2 staging): :func:`export_arc2_routers` instead."""
    try:
        from scripts import expert_prune as ep  # noqa: PLC0415
    except ImportError:
        return export_arc2_routers(rows, plan, out_dir, source=source)

    out_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(rows)
    tensors = {}
    for li in layers:
        t = rows[li]
        if t.shape[0] != len(plan["kept"][li]):
            raise ValueError(f"layer {li}: {t.shape[0]} rows, mask keeps {len(plan['kept'][li])}")
        bits = t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        tensors[ep.router_override_tensor_names(li)[0]] = ("BF16", bits)
    fname = "router-override.safetensors"
    digests = ep.write_safetensors_np(out_dir / fname, tensors, {"mask_sha256": plan["sha256"]})
    manifest = {"format": ep.ROUTER_OVERRIDE_FORMAT, "mask_sha256": plan["sha256"], "experts": plan["experts"], "layers": layers,
                "kept_counts": {str(li): len(plan["kept"][li]) for li in layers}, "kept_ids": {str(li): list(plan["kept"][li]) for li in layers},
                "norm": "renorm", "file": {"name": fname, "bytes": (out_dir / fname).stat().st_size, "sha256": ep.sha256_file(out_dir / fname)},
                "tensor_sha256": digests, "source": source}
    ep.write_json_atomic(out_dir / ep.ROUTER_OVERRIDE_MANIFEST, manifest)
    sha = ep.sha256_file(out_dir / ep.ROUTER_OVERRIDE_MANIFEST)
    man = ep.load_router_override(out_dir, sha, plan=plan if validate_plan else None, mask_sha256=plan["sha256"])
    back = ep.router_override_tensors(man)
    for li in layers:
        if not np.array_equal(back[li], tensors[ep.router_override_tensor_names(li)[0]][1]):
            raise ValueError(f"round trip: layer {li} differs")
    return {"dir": str(out_dir), "manifest_sha256": sha, "layers": len(layers)}


ARC2_ROUTERS = "pruned-routers.safetensors"


def export_arc2_routers(rows: dict[int, torch.Tensor], plan: dict[str, Any], out_dir: Path, *, source: dict[str, Any]) -> dict[str, Any]:
    """ARC-2 serving format (2026-10-23): the kept router rows in BF16 under the served names, i.e. a drop-in replacement for the
    ``pruned-routers.safetensors`` that ``arc2vllm/prune_experts.py`` writes for the same mask (rows in ascending original-id order, which
    is prune_experts' remap order), plus ``routers.json`` (mask sha256, per-layer counts, source).  Read back and checked bit for bit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for li in sorted(rows):
        if rows[li].shape[0] != len(plan["kept"][li]):
            raise ValueError(f"layer {li}: {rows[li].shape[0]} rows, mask keeps {len(plan['kept'][li])}")
        tensors[w4.ROUTER_NAME.format(layer=li)] = rows[li].detach().to(torch.bfloat16).cpu().contiguous()
    ck.write_safetensors(out_dir / ARC2_ROUTERS, tensors, {"mask_sha256": plan["sha256"]})
    back = ck.SafetensorsFile(out_dir / ARC2_ROUTERS)
    for name, t in tensors.items():
        if not torch.equal(back.get(name), t):
            raise ValueError(f"round trip: {name} differs")
    sha = hashlib.sha256((out_dir / ARC2_ROUTERS).read_bytes()).hexdigest()
    (out_dir / "routers.json").write_text(json.dumps({"format": "arc2-routers-v1", "mask_sha256": plan["sha256"], "file": ARC2_ROUTERS,
                                                      "sha256": sha, "kept_counts": {str(li): int(rows[li].shape[0]) for li in sorted(rows)},
                                                      "source": source}, indent=1) + "\n")
    manifest_sha = hashlib.sha256((out_dir / "routers.json").read_bytes()).hexdigest()
    return {"dir": str(out_dir), "manifest_sha256": manifest_sha, "routers_sha256": sha, "layers": len(rows)}


# --------------------------------------------------------------------------------------------------------------------------- loop
class Trainer:
    def __init__(self, model, teacher_dir: Path, *, lr: float, warmup: int, total_steps: int, targets_per_step: int, max_window: int,
                 margin: int, chunk: int, log, clip: float = 1.0, mse: w4.LayerMSE | None = None, mse_weight: float = 0.0):
        self.model, self.teacher_dir, self.log = model, teacher_dir, log
        self.mse, self.mse_weight = mse, mse_weight
        self.acc_mse = 0.0
        self.acc_mse_layers: list[float] = []
        self.params = w4.trainable_parameters(model)
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        self.total = max(1, total_steps)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + math.cos(math.pi * min(s, self.total) / self.total)))
        self.targets_per_step, self.max_window, self.margin, self.chunk, self.clip = targets_per_step, max_window, margin, chunk, clip
        self.step = 0
        self.acc_targets = 0
        self.acc_ce = 0.0
        self.acc_windows = 0
        self.t0 = time.time()
        self.tokens_grad = 0
        self.tokens_nograd = 0
        self.opt.zero_grad(set_to_none=True)

    def sequence(self, seq: dict[str, Any], on_step) -> bool:
        """Train on one sequence; ``on_step()`` after each optimizer step returns False to stop.  Returns False when stopped."""
        rec = runner.load_record(self.teacher_dir, seq)
        positions = rec["positions"].long()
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
                extra = layer_mse = None
                if self.mse is not None:
                    self.mse.start()
                h = lc.window_hidden(self.model, inputs, cache, w0, w1)
                if self.mse is not None:
                    layer_mse = self._window_mse(w1 - w0)
                    extra = layer_mse.mean() * (self.mse_weight * len(idx) / self.targets_per_step)
                rows = positions[idx] - w0
                ce = kd.backward_through(h, rows, head, rec["ids"][idx], rec["lp"][idx], scale=1.0 / self.targets_per_step, extra=extra)
                del h, extra
            if layer_mse is not None:
                vals = layer_mse.detach().float().cpu().tolist()
                if not all(math.isfinite(v) for v in vals):
                    ce = float("nan")
                self.acc_mse += sum(vals) / len(vals) * len(idx)
                self.acc_mse_layers = [a + v * len(idx) for a, v in zip(self.acc_mse_layers or [0.0] * len(vals), vals)]
            if not math.isfinite(ce):
                self.log(json.dumps({"stop": "non-finite loss", "seq": seq["id"], "window": [w0, w1]}))
                return False
            self.tokens_grad += w1 - w0
            self.acc_targets += len(idx)
            self.acc_ce += ce
            self.acc_windows += 1
            if wi + 1 < len(windows):            # advance the cache through the window (no grad) for the next one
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
                rec_log = {"step": self.step, "ce": self.acc_ce / max(1, self.acc_targets), "targets": self.acc_targets,
                           "windows": self.acc_windows, "grad_norm": gnorm, "lr": self.sched.get_last_lr()[0],
                           "grad_tok_s": round(self.tokens_grad / dt), "nograd_tok_s": round(self.tokens_nograd / dt), "s": round(dt),
                           "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
                if self.mse is not None:   # the layer-mean relative MSE (target-weighted over the step's windows) and the objective
                    n = max(1, self.acc_targets)
                    rec_log.update(mse=self.acc_mse / n, loss=(self.acc_ce + self.mse_weight * self.acc_mse) / n,
                                   mse_layers=[round(v / n, 6) for v in self.acc_mse_layers])
                    self.acc_mse, self.acc_mse_layers = 0.0, []
                self.log(json.dumps(rec_log))
                self.acc_targets, self.acc_ce, self.acc_windows = 0, 0.0, 0
                if not math.isfinite(gnorm) or on_step() is False:
                    return False
        return True

    def _window_mse(self, tokens: int) -> torch.Tensor:
        """The window's per-layer MSE terms [layers] (graph to the routers), checked: every MoE block once, on the window's tokens only."""
        losses = self.mse.stop()
        blocks = len(rm.moe_blocks(self.model))
        if sorted(losses) != list(range(blocks)) or any(n != tokens for n in self.mse.tokens.values()):
            raise RuntimeError(f"per-layer MSE recorded layers {sorted(losses)} with tokens {sorted(set(self.mse.tokens.values()))}, "
                               f"expected {blocks} layers x {tokens} window tokens")
        return torch.stack([losses[li] for li in range(blocks)])


def train(model, train_seqs, held_seqs: list[dict], teacher_dir: Path, out_dir: Path, *, plan: dict[str, Any], lr: float = 2e-5,
          warmup: int = 5, total_steps: int, targets_per_step: int = 16384, max_window: int = 8192, margin: int = 1024,
          eval_every: int = 10, budget_s: float | None = None, stop_ratio: float = 1.10, chunk: int = 8192, epochs: int = 1,
          source: dict[str, Any] | None = None, validate_plan: bool = True, mse_weight: float = 0.0, save_every: int | None = None,
          log=print) -> dict[str, Any]:
    """``mse_weight`` > 0 needs ``model`` teacher-sized in masked mode (see the module docstring); ``save_every``: mid-run exports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write = runner.jsonl_log(out_dir / "train_log.jsonl")

    def both(msg: str):
        log(msg)
        try:
            write(json.loads(msg))
        except json.JSONDecodeError:
            write({"msg": msg})

    mse = rm.enable_layer_mse(model) if mse_weight > 0 else None
    tr = Trainer(model, teacher_dir, lr=lr, warmup=warmup, total_steps=total_steps, targets_per_step=targets_per_step, max_window=max_window,
                 margin=margin, chunk=chunk, log=both, mse=mse, mse_weight=mse_weight)
    k0 = runner.heldout_kl(model, held_seqs, teacher_dir, chunk=chunk)
    best = {"kl": k0["kl_token_mean"], "step": 0, "rows": router_rows(model)}
    initial_rows = best["rows"]
    both(json.dumps({"step": 0, "held_kl": k0["kl_token_mean"], "held_ci95": k0.get("kl_token_mean_ci95"), "held_sequences": k0["sequences"]}))
    state = {"worse": 0, "stop": None, "saved_best": 0}
    t_start = time.time()

    def source_record(**extra) -> dict[str, Any]:
        return dict(source or {}, method="end-to-end router KD (scripts/router_kd/train.py)", best_step=best["step"],
                    held_kl_before=k0["kl_token_mean"], held_kl_best=best["kl"], **extra)

    def save_checkpoint():
        """Mid-run export (``save_every``): best so far (when it changed) and the current routers, each swapped in whole."""
        saved = {}
        if best["step"] > 0 and best["step"] != state["saved_best"]:
            src = source_record(checkpoint_step=tr.step)
            saved["override"] = replace_dir(out_dir / "router-override", lambda d: export_override(
                best["rows"], plan, d, source=src, validate_plan=validate_plan))
            state["saved_best"] = best["step"]
        src = source_record(checkpoint_step=tr.step, rows="last")
        saved["override_last"] = replace_dir(out_dir / "router-override-last", lambda d: export_override(
            router_rows(model), plan, d, source=src, validate_plan=validate_plan))
        both(json.dumps({"step": tr.step, "saved": {k: v["manifest_sha256"] for k, v in saved.items()}, "best_step": best["step"]}))

    def on_step():
        if budget_s is not None and time.time() - t_start > budget_s:
            state["stop"] = "budget"
            return False
        if tr.step % eval_every == 0 or tr.step >= total_steps:
            res = runner.heldout_kl(model, held_seqs, teacher_dir, chunk=chunk)
            kl = res["kl_token_mean"]
            both(json.dumps({"step": tr.step, "held_kl": kl, "held_ci95": res.get("kl_token_mean_ci95"), "best": best["kl"]}))
            if kl < best["kl"]:
                best.update(kl=kl, step=tr.step, rows=router_rows(model))
                state["worse"] = 0
            elif kl > stop_ratio * best["kl"]:
                state["worse"] += 1
                if state["worse"] >= 2:
                    state["stop"] = "held-out KL rising"
                    return False
        if tr.step >= total_steps:
            state["stop"] = "steps"
            return False
        if save_every and tr.step % save_every == 0:
            save_checkpoint()
        return True

    for _ in range(epochs):
        for seq in (train_seqs() if callable(train_seqs) else train_seqs):
            if "error" in seq:
                both(json.dumps({"skip": seq["id"], "error": seq["error"]}))
                continue
            if not tr.sequence(seq, on_step):
                break
        if state["stop"]:
            break
    if state["stop"] is None:
        state["stop"] = "data exhausted"
    if tr.acc_targets and state["stop"] == "data exhausted":   # a last partial step only when the data ran out
        torch.nn.utils.clip_grad_norm_(tr.params, tr.clip)
        tr.opt.step()
        tr.opt.zero_grad(set_to_none=True)
        tr.step += 1
    final = runner.heldout_kl(model, held_seqs, teacher_dir, chunk=chunk)
    both(json.dumps({"step": tr.step, "held_kl": final["kl_token_mean"], "final": True, "stop": state["stop"]}))
    if final["kl_token_mean"] < best["kl"]:
        best.update(kl=final["kl_token_mean"], step=tr.step, rows=router_rows(model))
    if mse is not None:
        rm.disable_layer_mse(model)
    src = source_record()
    exported = None
    if best["step"] > 0:
        exported = export_override(best["rows"], plan, out_dir / "router-override", source=src, validate_plan=validate_plan)
    last = export_override(router_rows(model), plan, out_dir / "router-override-last", source=dict(src, rows="last"), validate_plan=validate_plan)
    changed = sum(float((best["rows"][li] - initial_rows[li]).abs().max()) > 0 for li in best["rows"])
    summary = {"held_kl_before": k0["kl_token_mean"], "held_kl_best": best["kl"], "best_step": best["step"], "steps": tr.step, "stop": state["stop"],
               "held_kl_final": final["kl_token_mean"], "layers_changed": changed, "override": exported, "override_last": last,
               "grad_tokens": tr.tokens_grad, "nograd_tokens": tr.tokens_nograd, "seconds": round(time.time() - t_start)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--mask", type=Path, default=DEFAULT_MASK)
    p.add_argument("--mask-sha256", default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--targets-per-step", type=int, default=16384)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-window", type=int, default=8192)
    p.add_argument("--margin", type=int, default=1024)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--max-held-tokens", type=int, default=400_000)
    p.add_argument("--budget-min", type=float, default=None)
    p.add_argument("--int3-layers", default="", help="train with the served int3 layers emulated (e.g. 6-23,40-43); default plain W4")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mse-weight", type=float, default=0.0, help="weight of ARC-2's per-layer MSE vs the unpruned blocks (0: logit KD only); "
                   "> 0 loads the teacher-sized model in masked mode (all experts resident)")
    p.add_argument("--save-every", type=int, default=None, help="also export best-so-far and current routers every N optimizer steps")
    a = p.parse_args(argv)
    kept, plan = rm.kept_from_mask(a.mask, a.mask_sha256)
    int3 = rm.parse_layers(a.int3_layers)
    if a.mse_weight > 0:   # the unpruned target needs every expert resident: teacher-sized model, the mask as keep masks
        model = rm.load_from_args(a, kept=None, requant_layers=int3, requant="int3_humming" if int3 else None)
        rm.set_keep_masks(model, kept)
    else:
        model = rm.load_from_args(a, kept=kept, requant_layers=int3, requant="int3_humming" if int3 else None)
    from scripts.router_kd import mask_ladder as ml  # noqa: PLC0415

    held = ml.held_sequences(a.examples, a.config, max_tokens=a.max_held_tokens, max_sequences=None)
    ids = runner.seeded_shuffle(data.selection_ids(a.examples, "train"), a.seed)
    sel = json.loads((a.examples / "selection.json").read_text())
    total_steps = max(1, int(sel["train"]["targets"] * a.epochs // a.targets_per_step))
    source = {"mask": str(a.mask), "examples": str(a.examples), "teacher": str(a.teacher), "lr": a.lr, "int3_layers": a.int3_layers}
    if a.mse_weight > 0:
        source["mse_weight"] = a.mse_weight
    res = train(model, lambda: runner.iter_sequences(a.examples, ids, meta=a.config), held, a.teacher, a.out, plan=plan, lr=a.lr, warmup=a.warmup,
                total_steps=total_steps, targets_per_step=a.targets_per_step, max_window=a.max_window, margin=a.margin,
                eval_every=a.eval_every, budget_s=a.budget_min * 60 if a.budget_min else None, chunk=a.chunk, epochs=a.epochs,
                source=source, mse_weight=a.mse_weight, save_every=a.save_every)
    print(json.dumps({"TRAIN_DONE": res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
