#!/usr/bin/env python3
"""On-policy RL for the served Flash-Next (ARC-2, 2026-10-25; port of scripts/moeprune/rl_memhole.py; plan docs/experiments/fnx_sft_rl_20261025.md).

Two processes on one GPU: a vLLM 0.30 server (the pruned model with BF16 dense, --enable-sleep-mode, VLLM_SERVER_DEV_MODE=1,
--worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync) does the rollouts; this process trains LoRA (lora.py: fp32 masters,
r 32 / alpha 64 on QSA q/k/v/o + GDN in_proj_qkv / in_proj_z / out_proj) on router_kd's loader (Albucino W4 + FP8 PLE, the same mask,
torch_segmented GDN).
Per step: wake -> arc_load the merged LoRA dense (skipped while the adapter is still zero) -> sample --n attempts for each of
--tasks-per-step outputs (direct_arm's prompt and template, xhigh, temperature 1, top_p 0.95, top_k 20; token ids returned) -> sleep
-> onload the trainer's frozen weights -> reward 1 if the parsed answer grid equals the solution (a length cap scores 0) ->
shaped reward r = correctness + DAPO soft length penalty (linear from --len-soft-start to --max-tokens, -len_penalty for a truncated
sample; truncated samples are kept, not masked) -> advantage = r - group mean (groups with no variance skipped) -> policy gradient: for
every kept sample, CE of its sampled tokens (--pg-tokens: all by default) times advantage / batch tokens, through sft.py's windowed
FrozenCache backward -> AdamW step -> offload.  Early stop (from --early-stop-step): mean length not >= 10 % below step 1, or flat
accuracy.  Sampling is on-policy (one update per batch), so no ratio or clipping.
--rollouts FILE: use pre-sampled groups for the first step instead of sampling (jsonl, one sample per line: output, prompt_ids, ids,
reward), e.g. the 4-seed screen of the base model (its server served INT8 dense; check the logprob gap first, rl_check.py).
Holdout guard: refuses any output whose task is in --holdout (default data/arc2_holdout30_task_ids.json shipped as holdout.json).
Outputs in --out: rl_log.jsonl, adapter_step{k}/ (adapter + optimizer) every step, merged_step{k}.safetensors every --save-every steps.

    python -m scripts.router_kd.fn_rl --config M --dense M --experts dense --mask keep256.json --kernels torch_segmented \\
        --server http://127.0.0.1:18100 --challenges eval.json --solutions eval_sol.json --outputs pool.json --template prompt.txt \\
        --out OUT [--steps 4] [--tasks-per-step 16] [--n 4] [--max-tokens 65536] [--pg-max-tokens 32768] [--lr 1e-5]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import hashlib
import math
import os
import random
import shutil
import subprocess
import threading
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from scripts.router_kd import kernels
from scripts.router_kd import long_context as lc
from scripts.router_kd import lora
from scripts.router_kd import model as rm
from scripts.router_kd import runner
from scripts.router_kd import w4_experts as w4
from scripts.router_kd.sft import ce_backward_through


# ------------------------------------------------------------------------------------------------------------- frozen-weight moves
class Offloader:
    """Move every non-LoRA parameter and buffer of the model between the GPU and pinned host memory (the vLLM server needs the GPU
    while it samples).  LoRA masters and the optimizer state stay on the GPU."""

    def __init__(self, model, adapters, device):
        keep = {id(p) for p in lora.parameters(adapters)}
        self.slots = []
        for mod in model.modules():
            for coll in (mod._parameters, mod._buffers):
                for k, t in coll.items():
                    if t is not None and id(t) not in keep and t.device.type == "cuda":
                        self.slots.append((coll, k))
        self.device = device
        self.host = {}
        self.arena = None

    def _arena_views(self):
        """One page-locked host arena at the exact total size, carved into a view per slot.  torch's pinned allocator rounds every
        block up to a power of two (Son 10-26: a 25.6 GB PLE table took 32 GiB), which on the 176 GB RTX box's container cap
        is the difference between fitting and an OOM kill (fnxrl192-002).  None if registering fails (stock pinned tensors then)."""
        import mmap

        import numpy as np

        sizes = [coll[k].numel() * coll[k].element_size() for coll, k in self.slots]
        offs, total = [], 0
        for n in sizes:
            offs.append(total)
            total += -(-n // 512) * 512
        if not total or not torch.cuda.is_available():
            return None
        owner = np.frombuffer(mmap.mmap(-1, total), dtype=np.uint8)
        buf = torch.from_numpy(owner)
        if torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), total, 0).value != 0:
            return None
        self.arena = (owner, buf, total)
        return {(id(coll), k): buf[o:o + n].view(coll[k].dtype).view(coll[k].shape)
                for (coll, k), o, n in zip(self.slots, offs, sizes)}

    def offload(self):
        if not self.host and os.environ.get("FN_RL_EXACT_PIN", "1") == "1":
            self.host = self._arena_views() or {}
        for coll, k in self.slots:
            t = coll[k]
            if t.device.type == "cuda":
                h = self.host.get((id(coll), k))
                if h is None or h.shape != t.shape or h.dtype != t.dtype:
                    h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                    self.host[(id(coll), k)] = h
                h.copy_(t.detach(), non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for coll, k in self.slots:
            h = self.host[(id(coll), k)]
            t = coll[k]
            if isinstance(t, torch.nn.Parameter):
                t.data = h
            else:
                coll[k] = h
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def onload(self):
        for coll, k in self.slots:
            t = coll[k]
            if t.device.type != "cuda":
                g = t.to(self.device, non_blocking=True)
                if isinstance(t, torch.nn.Parameter):
                    t.data = g
                else:
                    coll[k] = g
        if torch.cuda.is_available():
            torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------------------- policy gradient
def dp_allreduce(params, a, step: int, weight: float) -> float:
    """Data-parallel gradient average over --dp-world trainers (Lattice 31-Oct, Jack: one model on all 8 GPUs, not 8 copies).

    Each rank writes its LoRA grads (fp32, scaled by `weight`) to <dp-dir>/step<N>/rank<r>.pt. Rank 0 waits for every rank (or
    --dp-timeout) and writes members.json, the set that went in. Every rank then sums exactly those files in rank order, so all
    ranks set bitwise-identical grads and take the same optimizer step from the same state. Returns the total weight (0: no rank
    trained, skip the step)."""
    d = a.dp_dir / f"step{step}"
    d.mkdir(parents=True, exist_ok=True)
    g = {i: (p.grad.float() * weight if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)).cpu()
         for i, p in enumerate(params)}
    tmp = d / f".rank{a.dp_rank}.pt"
    torch.save({"weight": weight, "grads": g}, tmp)
    os.replace(tmp, d / f"rank{a.dp_rank}.pt")
    mf = d / "members.json"
    if a.dp_rank == 0:
        t0 = time.time()
        while time.time() - t0 < a.dp_timeout and not all((d / f"rank{r}.pt").exists() for r in range(a.dp_world)):
            time.sleep(2)
        members = [r for r in range(a.dp_world) if (d / f"rank{r}.pt").exists()]
        mt = d / ".members.json"
        mt.write_text(json.dumps({"members": members, "waited_s": round(time.time() - t0)}))
        os.replace(mt, mf)
    else:   # fail closed: a dead rank 0 must not hang the others forever (Codex review 10-31)
        t0 = time.time()
        while not mf.exists():
            if time.time() - t0 > 2 * a.dp_timeout:
                raise SystemExit(f"dp: rank 0 wrote no members.json for step {step} in {2 * a.dp_timeout} s; exiting")
            time.sleep(2)
    info = json.loads(mf.read_text())
    if a.dp_rank not in info["members"]:   # this rank's grads arrived after rank 0 closed the step: its state would diverge
        raise SystemExit(f"dp: rank {a.dp_rank} missed step {step} (members {info['members']}); relaunch rejoins from rank 0")
    tot, acc = 0.0, None
    for r in info["members"]:
        x = torch.load(d / f"rank{r}.pt")
        tot += x["weight"]
        acc = x["grads"] if acc is None else {i: acc[i] + v for i, v in x["grads"].items()}
    for i, p in enumerate(params):
        p.grad = (acc[i] / max(tot, 1e-12)).to(device=p.device, dtype=p.dtype) if tot > 0 else None
    old = a.dp_dir / f"step{step - 3}"   # every rank has read step N-3 long ago
    if a.dp_rank == 0 and old.exists():
        shutil.rmtree(old, ignore_errors=True)
    return tot if info["members"] else 0.0


def mean_se(v: list[float]) -> dict:
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float("nan")
    return {"mean": m, "se": se, "n": len(v)}


class PhaseMonitor:
    """Per-phase utilisation for rl_log (10-30, Jack: where each step waits): the GPU-busy fraction from nvidia-smi every `every` s (the
    first visible GPU; it covers vLLM's process too) and this process's CPU cores (process CPU time / wall) over the phase."""

    def __init__(self, every: float = 5.0):
        self.every, self.phase, self.util = every, None, []
        self.ok = shutil.which("nvidia-smi") is not None
        if self.ok:
            threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while True:
            if self.phase:
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True,
                                         text=True, timeout=10).stdout.split()
                    if out and self.phase:
                        self.util.append(float(out[0]))
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(self.every)

    def start(self, phase: str):
        self.phase, self.util, self.w0, self.c0 = phase, [], time.time(), time.process_time()

    def stop(self) -> dict:
        w, c, u = time.time() - self.w0, time.process_time() - self.c0, self.util
        self.phase = None
        return {"gpu_busy": round(sum(u) / len(u) / 100, 3) if u else None, "gpu_samples": len(u), "cpu_cores": round(c / max(1e-9, w), 2)}


def select_tokens(n: int, mode: str, k: int, rng: random.Random, head: int | None = None) -> list[int]:
    """Indices of the sampled tokens the PG loss covers: all; first k; head+tail (first ``head``, default k/2, + the last k - head); or
    one random window of k."""
    if mode == "all" or n <= k:
        return list(range(n))
    if mode == "first":
        return list(range(k))
    if mode == "headtail":
        h = k // 2 if head is None else max(0, min(int(head), k))
        return list(range(h)) + list(range(n - (k - h), n))
    if mode == "random":
        a = rng.randrange(0, n - k + 1)
        return list(range(a, a + k))
    raise ValueError(mode)


def pg_backward(model, prompt_ids, ids, *, scale, max_window, margin, chunk, token_idx=None, max_tokens=None) -> dict:
    """Backward of scale * sum CE over the selected sampled tokens of one sample (``token_idx``, default all, or the first
    ``max_tokens``), windowed as sft.py.  scale = advantage / batch tokens (negative for below-mean samples).
    Returns {ce, tokens, grad_tokens, nograd_tokens}."""
    seq_ids = torch.tensor(list(prompt_ids) + list(ids)).long()
    P = len(prompt_ids)
    if token_idx is None:
        token_idx = list(range(min(len(ids), max_tokens or len(ids))))
    tok = torch.tensor(token_idx).long()
    n = len(token_idx)
    end = P + int(tok.max()) + 1
    positions = P - 1 + tok
    tgt_all = seq_ids[P + tok]
    inputs = runner.model_inputs(model, {"input_ids": seq_ids[:end]})
    head = lc.lm_head(model)
    cache = lc.new_cache(model)
    filled, ce_sum, gt, ngt = 0, 0.0, 0, 0
    windows = runner.plan_windows(positions, max_window=max_window, margin=margin)
    for wi, (w0, w1, idx) in enumerate(windows):
        if w0 > filled:
            lc.prefill(model, inputs, cache, filled, w0, chunk=chunk)
            ngt += w0 - filled
            filled = w0
        ctx = lc.FrozenCache(cache, model) if w0 > 0 else contextlib.nullcontext()
        with ctx:
            h = lc.window_hidden(model, inputs, cache, w0, w1)
            ce, _ = ce_backward_through(h, positions[idx] - w0, head, tgt_all[idx], scale=scale)
            del h
        ce_sum += ce
        gt += w1 - w0
        if wi + 1 < len(windows):
            lc.prefill(model, inputs, cache, w0, w1, chunk=chunk)
            ngt += w1 - w0
            filled = w1
    return {"ce": ce_sum / max(1, n), "tokens": n, "grad_tokens": gt, "nograd_tokens": ngt}


def train_cfg(a, over: dict | None = None) -> dict:
    """The training-pass settings parity compares: GDN kernel profile, torch_segmented segment, prefill chunk, experts per dequant block,
    decoder-layer gradient checkpointing.  ``over`` (e.g. --parity-candidate) replaces some of them."""
    c = {"kernels": a.kernels, "segment": a.segment_tokens, "chunk": a.chunk, "block": w4.default_expert_path()["block"], "ckpt": not getattr(a, "no_ckpt", False),
         "gdn_chunk": 64}
    c.update(over or {})
    return c


def apply_cfg(model, c: dict) -> dict:
    """Switch an already-loaded model to the settings ``c`` (all runtime attributes; weights untouched); returns the bound kernels."""
    bound = kernels.set_profile(c["kernels"], segment_tokens=int(c["segment"]), gdn_chunk=int(c["gdn_chunk"]))["bound"]
    for m in model.modules():
        if hasattr(m, "gu_qweight") and hasattr(m, "block"):
            m.block = int(c["block"])
    lm = model.model.language_model
    if c["ckpt"]:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        lm.gradient_checkpointing_disable()
    return bound


def kernel_parity(model, params, train, a, base: dict | None = None, cand: dict | None = None, n: int | None = None) -> dict:
    """LoRA gradients and CE of the current settings (base) vs the candidate (--parity-candidate JSON, or --kernel-candidate) on the
    ``n`` (--kernel-parity) longest samples of this step (their selected tokens, unit scale), timed per config; the base settings are
    restored and the gradients zeroed afterwards."""
    picks = sorted(train, key=lambda x: -len(x[0]["tok_idx"]))[: n or a.kernel_parity]
    base = base or train_cfg(a)
    if cand is None:
        cand = train_cfg(a, json.loads(Path(a.parity_candidate[1:]).read_text() if a.parity_candidate.startswith("@") else a.parity_candidate)
                         if a.parity_candidate else {"kernels": a.kernel_candidate})
    res: dict = {"samples": [{"len": len(s["ids"]), "tokens": len(s["tok_idx"])} for s, _ in picks], "base_cfg": base, "candidate_cfg": cand}
    grads, ces = {}, {}
    for tag, c in (("base", base), ("candidate", cand)):
        res.setdefault("bound", {})[tag] = apply_cfg(model, c)
        for p in params:
            p.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t, gt, ces[tag] = time.time(), 0, []
        try:
            for s, _ in picks:
                r = pg_backward(model, s["prompt_ids"], s["ids"], scale=1.0 / len(s["tok_idx"]), token_idx=s["tok_idx"],
                                max_window=a.max_window, margin=a.margin, chunk=int(c["chunk"]))
                gt += r["grad_tokens"]
                ces[tag].append(r["ce"])
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 - a candidate that fails (OOM, Triton) is a failed parity, not a failed run
            res[tag] = {"error": f"{type(e).__name__}: {e}"[:400]}
            for p in params:
                p.grad = None
            torch.cuda.empty_cache()
            break
        res[tag] = {"seconds": round(time.time() - t, 1), "grad_tokens": gt, "grad_tok_s": round(gt / max(1e-9, time.time() - t)),
                    "ce": ces[tag], "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        grads[tag] = [(p.grad.detach().float().flatten().cpu() if p.grad is not None else torch.zeros(p.numel())) for p in params]
    apply_cfg(model, base)
    for p in params:
        p.grad = None
    if len(grads) < 2:
        res["pass"] = False
        return res
    g0, g1 = grads["base"], grads["candidate"]
    cos = [float(torch.nn.functional.cosine_similarity(x, y, dim=0)) for x, y in zip(g0, g1) if x.norm() > 0 and y.norm() > 0]
    x, y = torch.cat(g0), torch.cat(g1)
    res["global_cos"] = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
    res["norm_ratio"] = float(y.norm() / x.norm().clamp_min(1e-30))
    res["tensor_cos"] = {"median": sorted(cos)[len(cos) // 2] if cos else None, "min": min(cos) if cos else None, "n": len(cos)}
    res["ce_rel_diff_max"] = max(abs(u - v) / max(1e-9, abs(u)) for u, v in zip(ces["base"], ces["candidate"]))
    res["speedup"] = round(res["base"]["seconds"] / max(1e-9, res["candidate"]["seconds"]), 3)
    res["pass"] = bool(cos and res["global_cos"] >= 0.99 and res["tensor_cos"]["median"] >= 0.99 and res["tensor_cos"]["min"] >= 0.95
                       and abs(res["norm_ratio"] - 1) <= 0.02 and res["ce_rel_diff_max"] <= 1e-2)
    return res


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--mask", type=Path, default=None)
    p.add_argument("--server", default="http://127.0.0.1:18100")
    p.add_argument("--served-name", default="fnx")
    p.add_argument("--challenges", type=Path, required=True)
    p.add_argument("--solutions", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True, help='JSON list of "task:test_index" (or task ids: every test output)')
    p.add_argument("--extra-challenges", type=Path, default=None,
                   help="more tasks (e.g. synthetic families); reread with the pool each step, ignored until the file exists")
    p.add_argument("--extra-solutions", type=Path, default=None)
    p.add_argument("--holdout", type=Path, required=True, help="arc2_holdout30_task_ids.json: refuse any of these tasks")
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--direct-arm", type=Path, required=True, help="direct_arm.py (prompt builder and answer parser)")
    p.add_argument("--effort", default="xhigh")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--tasks-per-step", type=int, default=8)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--pg-tokens", default="all", choices=("all", "first", "headtail", "random"),
                   help="which sampled tokens the PG loss covers (coordinator 10-25: the whole trace; capped traces carry the negative "
                        "advantage in their looping second half)")
    p.add_argument("--pg-max-tokens", type=int, default=32768, help="k for --pg-tokens first / headtail / random")
    p.add_argument("--kernel-parity", type=int, default=0,
                   help="first trained step of this process: LoRA-gradient parity of --kernel-candidate vs --kernels on this many of the "
                        "step's samples (same selected tokens), timed; logged as kernel_parity (10-28: fla for the trainer's GDN)")
    p.add_argument("--kernel-candidate", default="native", choices=("native", "torch", "torch_segmented"))
    p.add_argument("--parity-candidate", default="",
                   help='JSON of training settings to test instead of --kernel-candidate: any of {"kernels", "segment" (torch_segmented '
                        'tokens), "chunk" (prefill chunk), "block" (experts per dequant block), "ckpt" (decoder-layer checkpointing)}, or @file')
    p.add_argument("--segment-tokens", type=int, default=2048, help="torch_segmented GDN segment length")
    p.add_argument("--autotune", type=Path, default=None,
                   help="outer efficiency loop (Jack 10-28): JSON list of setting overrides (as --parity-candidate), tried one per step "
                        "against the incumbent with the parity gate on --autotune-samples samples; adopted on a pass with speedup >= "
                        "--autotune-min-speedup.  State (incumbent, tried) persists in <out>/autotune_state.json across restarts")
    p.add_argument("--autotune-samples", type=int, default=2)
    p.add_argument("--autotune-min-speedup", type=float, default=1.05)
    p.add_argument("--kernel-adopt", action="store_true",
                   help="train with --kernel-candidate when the parity passes (global and median per-tensor cosine >= 0.99, worst >= 0.95, "
                        "norm ratio within 2 percent, CE within 1e-2 relative)")
    p.add_argument("--pg-head-tokens", type=int, default=None,
                   help="headtail: tokens from the start (default k/2); the tail gets k minus this (10-28: head 4k + tail 8k = k 12288)")
    p.add_argument("--len-soft-start", type=int, default=49152,
                   help="DAPO soft overlong punishment: penalty grows linearly from this length to --max-tokens (0 disables)")
    p.add_argument("--reward-mode", default="legacy", choices=("legacy", "correct_len"),
                   help="legacy: correctness + soft length penalty on every sample, truncated = -len_penalty; correct_len (10-26 04:50 dive): "
                        "soft length penalty on correct samples only, wrong-committed and capped 0, a stop with no parsable grid -len_penalty")
    p.add_argument("--len-penalty", type=float, default=0.5, help="penalty at --max-tokens (truncated samples: reward 0 - this)")
    p.add_argument("--cap-penalty", type=float, default=0.0,
                   help="correct_len only: reward of a capped sample is -this (10-30 Jack: stop the length drift; 0 = capped scores like wrong)")
    p.add_argument("--train-groups", default="any", choices=("any", "mixed"),
                   help="any: every group whose shaped rewards vary; mixed: only groups with both correct and wrong samples")
    p.add_argument("--allwrong-weight", type=float, default=1.0,
                   help="advantage multiplier for trained groups with no correct sample (they vary only in length: 'stop sooner' without a "
                        "correctness signal; first fix if holdout solves drop while length falls: 0.5)")
    p.add_argument("--base-rates", type=Path, default=None,
                   help='per-output base screen: {"task:test": {"n", "p", "cap", "mean_len"}} (4-seed screen of the base model on the served '
                        "stack); enables the weighted sampler and the paired readout")
    p.add_argument("--sampler", default="uniform", choices=("uniform", "weighted"),
                   help="weighted: draw outputs in proportion to base p(1-p) x max(cap, --cap-floor), without replacement")
    p.add_argument("--cap-floor", type=float, default=0.05)
    p.add_argument("--zero-var-cooldown", type=int, default=0, help="skip an output for N steps after it gave a zero-variance group")
    p.add_argument("--cooldown-on", default="shaped", choices=("shaped", "correct"),
                   help="what 'zero variance' means for the cooldown: shaped = identical shaped rewards (with correct_len, all-correct "
                        "groups of different lengths still vary, so they keep coming back); correct = all right or all wrong (10-31)")
    p.add_argument("--paired-stop-step", type=int, default=0,
                   help="at this step, pool the paired per-output deltas of steps (N-3)..N: stop if mean d_cap >= 0 and mean - 1 SE > -0.05 "
                        "(coordinator 10-26: replaces the unpaired --early-stop-step rule)")
    p.add_argument("--early-stop-step", type=int, default=8,
                   help="from this step on, stop if the mean length has not fallen >= 10 %% vs step 1 or accuracy is flat")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=float, default=64.0)
    p.add_argument("--max-window", type=int, default=16384)
    p.add_argument("--margin", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--no-ckpt", action="store_true", help="no decoder-layer gradient checkpointing (more memory, less recompute; 10-31 sizing)")
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--keep-adapters", type=int, default=0,
                   help="keep adapter + optimizer files of only the last N steps (groups.jsonl kept for all); 0 keeps everything")
    p.add_argument("--seed", type=int, default=20261026)
    p.add_argument("--rollouts", type=Path, default=None, help="pre-sampled groups for the first step (jsonl)")
    p.add_argument("--sync-path", type=Path, default=Path("/tmp/arc2_fnrl/merged.safetensors"))
    p.add_argument("--rollout-timeout", type=int, default=14400)
    p.add_argument("--rollout-temperature", type=float, default=1.0,
                   help="rollout sampling temperature (10-30 diversity lines): != 1.0 samples off-policy w.r.t. the T=1 log-probs trained on")
    p.add_argument("--passk-reward", type=int, default=0,
                   help="pass@k reward transform (PKPO-style, binary correctness; 0 = off): an incorrect sample in a group of n with c correct "
                        "gets + 1 - C(n-1-c, k-1) / C(n-1, k-1) (the share of k-subsets containing it that are solved), so groups the "
                        "model already solves often get a small correct-vs-wrong gap and stop being sharpened (k=2 = ARC's two attempts)")
    p.add_argument("--rollout-seed", action="store_true",
                   help="per-request vLLM seed = f(--seed, step, batch slot): rollouts are a function of (seed, step) on the same server "
                        "stack and batch (10-30, resume audit); off by default (seeded sampling is slower in vLLM, and tokens still differ "
                        "across GPUs / kernels / batch composition)")
    p.add_argument("--dp-world", type=int, default=1,
                   help="data-parallel trainers sharing one adapter (one per GPU, each with its own rollout server and task draws)")
    p.add_argument("--dp-rank", type=int, default=0)
    p.add_argument("--dp-init-seed", type=int, default=20261026, help="fresh-adapter init seed shared by all DP ranks (--seed only picks task draws)")
    p.add_argument("--dp-dir", type=Path, default=None, help="shared dir for the per-step gradient files (all ranks)")
    p.add_argument("--dp-timeout", type=int, default=1800, help="rank 0 waits this long for the other ranks' grads, then goes on without them")
    p.add_argument("--async-queue", type=Path, default=None,
                   help="asynchronous RL (Lattice 31-Oct): rollouts come from fn_rl_gen.py generators via <queue>/ready/ (claimed by atomic "
                        "rename, so DP ranks never share a group) instead of this trainer's own server; after each update rank 0 publishes "
                        "the merged weights to <queue>/weights/ (generators arc_load them in flight) and the cooldown list. The server is "
                        "never slept or woken.")
    p.add_argument("--async-groups", type=int, default=8,
                   help="groups per update in TOTAL across DP ranks (each rank claims ceil(groups / dp_world)); 8 = 64 answers at n 8")
    p.add_argument("--async-max-stale", type=int, default=4,
                   help="drop a group whose generation started more than this many adapter versions ago")
    p.add_argument("--async-keep-weights", type=int, default=3, help="published weight files kept (older ones deleted)")
    p.add_argument("--dp-sync-from", type=Path, default=None,
                   help="rank 0's --out: on start, ranks > 0 take its newest complete step if it is ahead of their own (crash relaunch)")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dp_world > 1 and a.dp_dir is None:
        p.error("--dp-world > 1 needs --dp-dir")
    a.sync_path.parent.mkdir(parents=True, exist_ok=True)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)  # noqa: E731
    sys.path.insert(0, str(a.direct_arm.parent))
    import direct_arm as da  # noqa: E402

    CH, SOL = json.loads(a.challenges.read_text()), json.loads(a.solutions.read_text())
    hold = json.loads(a.holdout.read_text())
    hold = set(hold["task_ids"] if isinstance(hold, dict) else hold)

    def read_pool():
        """The pool file is reread every step (the coordinator updates it as screens land); a holdout task anywhere refuses."""
        if a.extra_challenges and a.extra_challenges.exists() and a.extra_solutions and a.extra_solutions.exists():
            xc, xs = json.loads(a.extra_challenges.read_text()), json.loads(a.extra_solutions.read_text())
            clash = sorted(set(xc) & set(json.loads(a.challenges.read_text())))
            if clash:
                raise SystemExit(f"extra challenges reuse eval task ids, e.g. {clash[:3]}")
            CH.update(xc)
            SOL.update(xs)
        pool = json.loads(a.outputs.read_text())
        if isinstance(pool, dict):   # data/rl/arc2_rl_fn_pool_*.json: {"outputs": [...], "all_candidate_outputs": [...], "heldout_tasks": [...]}
            hold.update(pool.get("heldout_tasks") or [])
            pool = pool["outputs"]
        o_, unknown = [], []
        for o in pool:
            t, _, i = str(o).partition(":")
            if t not in CH or t not in SOL:   # e.g. synthetic families before their challenge files are shipped
                unknown.append(t)
                continue
            o_ += [(t, int(i))] if i else [(t, j) for j in range(len(CH[t]["test"]))]
        if unknown:
            log(json.dumps({"pool_unknown_tasks_skipped": len(unknown), "e.g.": unknown[:3]}))
        bad = sorted({t for t, _ in o_ if t in hold})
        if bad:
            raise SystemExit(f"refusing: {len(bad)} pool tasks are in the holdout, e.g. {bad[:3]}")
        return o_

    outs = read_pool()
    base = json.loads(a.base_rates.read_text()) if a.base_rates and a.base_rates.exists() else {}
    if (a.sampler == "weighted" or a.paired_stop_step) and not base:
        raise SystemExit("--sampler weighted / --paired-stop-step need --base-rates")
    cooldown: dict = {}   # "task:test" -> first step it may be drawn again

    def zero_var(g):
        if a.cooldown_on == "correct":
            return len({bool(x["reward"]) for x in g}) == 1
        return len({round(x["r"], 9) for x in g}) == 1

    def weight(o):
        b = base.get(f"{o[0]}:{o[1]}")
        if not b:
            return 0.0
        return b["p"] * (1 - b["p"]) * max(b["cap"], a.cap_floor)

    def draw(step, k):
        """--sampler weighted: k outputs without replacement, prob. proportional to weight, outputs in cooldown skipped."""
        avail = [o for o in outs if cooldown.get(f"{o[0]}:{o[1]}", 0) <= step and weight(o) > 0]
        picked = []
        r = random.Random(a.seed * 7919 + step)
        while avail and len(picked) < k:
            tot = sum(weight(o) for o in avail)
            x, acc = r.random() * tot, 0.0
            for j, o in enumerate(avail):
                acc += weight(o)
                if acc >= x:
                    picked.append(avail.pop(j))
                    break
        return picked
    template = a.template.read_text()

    def post(path, body=None, timeout=3600):
        req = urllib.request.Request(a.server + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} {path}: {e.read().decode()[:500]}") from None
        return json.loads(txt) if txt.strip().startswith(("{", "[")) else txt

    rollout_stats: dict = {}

    def rollout(batch, step):
        t_start = time.time()

        def one(j_o):
            j, (t, i) = j_o
            o = (t, i)
            body = {"model": a.served_name, "messages": [{"role": "user", "content": da.build_prompt(template, CH[t], i)}],
                    "max_tokens": a.max_tokens, "temperature": a.rollout_temperature, "top_p": 0.95, "top_k": 20, "n": a.n, "return_token_ids": True,
                    "chat_template_kwargs": {"reasoning_effort": a.effort}}
            if a.rollout_seed:
                body["seed"] = (a.seed * 1_000_003 + step * 1009 + j) % 2**31
            for k in range(3):
                try:
                    return o, post("/v1/chat/completions", body, timeout=a.rollout_timeout), time.time()
                except Exception as e:  # noqa: BLE001
                    log("rollout retry", o, e)
                    if "HTTP 4" in str(e):
                        break
                    time.sleep(15)
            return o, None, time.time()
        with ThreadPoolExecutor(len(batch)) as ex:
            res = list(ex.map(one, enumerate(batch)))
        groups = []
        ends = sorted(e - t_start for _, _, e in res)   # per-request (task) finish times from the rollout start
        if ends:   # tail: from the request at the 90th percentile to the last one (what the stragglers cost the step)
            q90 = ends[min(len(ends) - 1, int(0.9 * (len(ends) - 1) + 0.5))]
            rollout_stats.update(req_end_s=[round(e) for e in ends], tail_s=round(ends[-1] - q90))
        for (t, i), r, _ in res:
            if r is None:
                continue
            g = []
            for c in r["choices"]:
                content = c["message"].get("content") or ""
                grid = da.parse_grid(content) if c.get("finish_reason") == "stop" else None
                g.append({"output": f"{t}:{i}", "prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "finish": c.get("finish_reason"),
                          "reward": float(grid is not None and grid == SOL[t][i]), "has_grid": grid is not None,
                          "grid_h": hashlib.sha1(json.dumps(grid).encode()).hexdigest()[:10] if grid is not None else None})
            groups.append(g)
        return groups

    def pre_sampled():
        by = {}
        for line in a.rollouts.read_text().splitlines():
            s = json.loads(line)
            if s["output"].split(":")[0] in hold:
                raise SystemExit(f"refusing rollouts: {s['output']} is a holdout task")
            by.setdefault(s["output"], []).append(s)
        return list(by.values())

    def take_async(step):
        """Claim --async-groups finished groups from <queue>/ready (oldest first, atomic rename into claimed/rank<r>/step<N>/);
        groups started more than --async-max-stale versions before this update's base (= step) go to stale/."""
        rd, mine = a.async_queue / "ready", a.async_queue / "claimed" / f"rank{a.dp_rank}" / f"step{step + 1}"
        mine.mkdir(parents=True, exist_ok=True)
        (a.async_queue / "stale").mkdir(parents=True, exist_ok=True)
        want = -(-a.async_groups // a.dp_world)   # this rank's share of the global batch
        got, stale, t0 = [], 0, time.time()
        (a.async_queue / "rejected").mkdir(parents=True, exist_ok=True)
        # B300 10-31: count only groups with both right and wrong answers toward the batch (all-right / all-wrong groups are
        # still claimed so they cool down, but they train nothing; 5 of 6 early groups were all-right); at most 8x the share
        informative = lambda: sum(len({bool(x["reward"]) for x in g}) == 2 for g in got)  # noqa: E731
        enough = lambda: informative() >= want or len(got) >= 8 * want  # noqa: E731
        while not enough():
            for f in sorted(rd.glob("*.json")):
                if enough():
                    break
                dst = mine / f.name
                try:
                    os.rename(f, dst)
                except OSError:   # another rank claimed it first
                    continue
                try:
                    g = json.loads(dst.read_text())
                    outs_ = {x["output"] for x in g}
                    vers = {int(x["version"]) for x in g}
                    ok = len(g) > 1 and len(outs_) == 1 and len(vers) == 1 and all("ids" in x and "prompt_ids" in x for x in g)
                except (ValueError, KeyError, TypeError):
                    ok = False
                if not ok or next(iter(vers)) > step:   # malformed, mixed, or from a version this trainer has not made
                    os.replace(dst, a.async_queue / "rejected" / f.name)
                    log("async: rejected group", f.name, "version", sorted(vers) if ok else "?", "at step", step)
                    continue
                if any(o.split(":")[0] in hold for o in outs_):
                    raise SystemExit(f"refusing async group: {sorted(outs_)} is a holdout task")
                if step - next(iter(vers)) > a.async_max_stale:
                    os.replace(dst, a.async_queue / "stale" / f.name)
                    stale += 1
                    continue
                got.append(g)
            if not enough():
                time.sleep(3)
        lag = [step - int(g[0].get("version", 0)) for g in got]
        return got, {"groups": len(got), "informative": informative(), "dropped_stale": stale, "wait_s": round(time.time() - t0),
                     "staleness_mean": round(sum(lag) / max(1, len(lag)), 2), "staleness_max": max(lag) if lag else 0}

    def publish_async(step_done):
        """Rank 0: the merged weights of adapter version step_done -> <queue>/weights/v<k>.safetensors + latest.json (atomic),
        and the cooldown list the generators skip."""
        from scripts.router_kd import checkpoint as ck  # noqa: PLC0415

        wd = a.async_queue / "weights"
        wd.mkdir(parents=True, exist_ok=True)
        f, tmp = wd / f"v{step_done}.safetensors", wd / f".v{step_done}.safetensors"
        ck.write_safetensors(tmp, lora.merged_tensors(adapters, lazy=True))
        os.replace(tmp, f)
        lt = wd / ".latest.json"
        lt.write_text(json.dumps({"version": step_done, "path": str(f), "unix": time.time()}))
        os.replace(lt, wd / "latest.json")
        for old in sorted(wd.glob("v*.safetensors"), key=lambda x: int(x.stem[1:]))[:-a.async_keep_weights]:
            old.unlink(missing_ok=True)
        cd = a.async_queue / ".cooldown.json"
        cd.write_text(json.dumps(sorted(o for o, until in cooldown.items() if until > step_done)))
        os.replace(cd, a.async_queue / "cooldown.json")

    # ---- model (the server sleeps while the trainer holds the GPU: load first, then offload; each step wakes it to sample)
    if not a.async_queue:   # async: the generators own the servers; this process only trains
        post("/sleep?level=1")
    kept = rm.kept_from_mask(a.mask)[0] if a.mask else None
    t0 = time.time()
    model = rm.load_from_args(a, kept=kept, log=log)
    if a.segment_tokens != 2048 or a.no_ckpt:
        log(json.dumps({"train_cfg": train_cfg(a), "bound": apply_cfg(model, train_cfg(a))}))
    torch.manual_seed(a.seed if a.dp_world == 1 else a.dp_init_seed)   # the fresh LoRA A init is a function of the seed, not of process
    # RNG state (10-30 resume audit); in DP mode every rank uses --dp-init-seed so the ranks start from one adapter
    adapters = lora.apply(model, r=a.r, alpha=a.alpha)
    params = lora.parameters(adapters)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    off = Offloader(model, adapters, a.device)
    log(json.dumps({"loaded_s": round(time.time() - t0), "lora_modules": len(adapters), "census_gib": rm.memory_census(model)}))
    # resume (10-30 audit): a step is saved as .tmp_adapter_stepN (adapter, optimizer, groups, rec.json) renamed to adapter_stepN, so
    # a kill mid-save leaves only a .tmp dir (removed here); the newest dir with adapter + optimizer + adapter.json is the start.
    for t_ in a.out.glob(".tmp_*"):
        shutil.rmtree(t_) if t_.is_dir() else t_.unlink()
        log("removed partial save", t_.name)
    def newest(root: Path) -> int:
        k = 0
        for d in root.glob("adapter_step*"):
            if all((d / f).exists() for f in ("adapter.safetensors", "optimizer.pt", "adapter.json")):
                k = max(k, int(d.name[len("adapter_step"):]))
        return k

    start = newest(a.out)
    if a.dp_world > 1 and a.dp_rank > 0 and a.dp_sync_from and newest(a.dp_sync_from) > start:
        k = newest(a.dp_sync_from)   # a relaunched rank rejoins at rank 0's adapter + optimizer (they are identical across ranks)
        src, dst = a.dp_sync_from / f"adapter_step{k}", a.out / f".tmp_adapter_step{k}"
        shutil.copytree(src, dst, dirs_exist_ok=True)
        os.replace(dst, a.out / f"adapter_step{k}")
        log("dp: took rank 0's step", k, "over own step", start)
        start = k
    if start:
        lora.load_adapter(adapters, a.out / f"adapter_step{start}" / "adapter.safetensors")
        opt.load_state_dict(torch.load(a.out / f"adapter_step{start}" / "optimizer.pt"))   # exp_avg, exp_avg_sq, step: bitwise
        for g in opt.param_groups:   # load_state_dict restores the saved lr; --lr wins on a resume (10-29 halved LR); no schedule
            g["lr"] = a.lr
        log("resumed from step", start, "lr", a.lr)
    if a.async_queue and a.dp_rank == 0:   # generators start on this run's starting weights (version = start)
        publish_async(start)
        log("async: published starting weights, version", start)
    rng = random.Random(a.seed)
    order: list = []
    for _ in range(start):  # fast-forward the sampler so a resume continues the sequence
        if len(order) < a.tasks_per_step:
            order = outs[:]
            rng.shuffle(order)
        del order[: a.tasks_per_step]
    done_once: set = set()
    tune = None
    if a.autotune:
        sp = a.out / "autotune_state.json"
        tune = json.loads(sp.read_text()) if sp.exists() else {"incumbent": {}, "tried": [], "trials": []}
        tune["queue"] = [c for c in json.loads(a.autotune.read_text()) if c not in tune["tried"]]
        if tune["incumbent"]:
            cfg = train_cfg(a, tune["incumbent"])
            log(json.dumps({"autotune_incumbent": cfg, "bound": apply_cfg(model, cfg)}))
            a.kernels, a.segment_tokens, a.chunk = cfg["kernels"], cfg["segment"], cfg["chunk"]
    off.offload()
    # rl_log continuity: exactly one line per step 1..start (a line past start, from a step whose save did not complete, is dropped; a
    # completed step whose line was lost to a kill between the rename and the append is restored from its rec.json)
    lp = a.out / "rl_log.jsonl"
    lines = [json.loads(x) for x in lp.read_text().splitlines() if x.strip()] if lp.exists() else []
    by_step = {r["step"]: r for r in lines}   # a duplicated step keeps its last line
    rj = a.out / f"adapter_step{start}" / "rec.json"
    if start and start not in by_step and rj.exists():
        by_step[start] = json.loads(rj.read_text())
        log("rl_log: restored step", start, "from rec.json")
    fixed = [by_step[k] for k in sorted(by_step) if k <= start]
    if [r["step"] for r in fixed] != [r["step"] for r in lines]:
        log(json.dumps({"rl_log_repaired": {"before": [r["step"] for r in lines][-5:], "after": [r["step"] for r in fixed][-5:]}}))
        tmp_ = a.out / ".tmp_rl_log.jsonl"
        tmp_.write_text("".join(json.dumps(r) + "\n" for r in fixed))
        os.replace(tmp_, lp)
    flog = open(lp, "a")
    hist = fixed
    # sampler state: the zero-variance cooldown map, rebuilt from the saved groups exactly as the loop sets it (the weighted draw is a pure
    # function of (seed, step, pool, base rates, cooldown); the uniform order is fast-forwarded and assumes the pool did not change)
    if a.zero_var_cooldown:
        for k in range(1, start + 1):
            gf = a.out / f"adapter_step{k}" / "groups.jsonl"
            if not gf.exists():
                continue
            for line in gf.read_text().splitlines():
                g = json.loads(line)
                if zero_var(g):
                    cooldown[g[0]["output"].split("~")[0]] = k + a.zero_var_cooldown
        if start:
            log(json.dumps({"cooldown_restored": sorted(o for o, u in cooldown.items() if u > start)}))
    for h in hist:   # steps logged before the paired readout existed: rebuild it from adapter_step{k}/groups.jsonl
        gf = a.out / f"adapter_step{h['step']}" / "groups.jsonl"
        if base and "paired" not in h and gf.exists():
            per = []
            for line in gf.read_text().splitlines():
                g = json.loads(line)
                b = base.get(g[0]["output"].split("~")[0])
                if b:
                    per.append({"output": g[0]["output"].split("~")[0], "level": b.get("level", "output"),
                                "d_cap": sum(x["finish"] == "length" for x in g) / len(g) - b["cap"],
                                "d_loglen": math.log(max(1.0, sum(x["len"] for x in g) / len(g)) / max(1.0, b["mean_len"])),
                                "d_acc": sum(x["reward"] for x in g) / len(g) - b["p"]})
            h["paired"] = per
            h["paired_rebuilt"] = True
    mon = PhaseMonitor()
    for step in range(start, a.steps):
        t_step = time.time()
        new = read_pool()
        if sorted(new) != sorted(outs):   # pool changed: draw from the new pool from now on
            log(json.dumps({"pool_changed": {"before": len(outs), "after": len(new)}}))
            outs, order = new, []
        if a.sampler == "weighted":
            batch = draw(step, a.tasks_per_step)
        else:
            if len(order) < a.tasks_per_step:
                order = outs[:]
                rng.shuffle(order)
            batch, order = order[: a.tasks_per_step], order[a.tasks_per_step:]
        rec = {"step": step + 1, "pool": len(outs)}
        if step == start == 0 and a.rollouts:
            groups = pre_sampled()
            rec["rollouts"] = str(a.rollouts)
        elif a.async_queue:
            t = time.time()
            groups, rec["async"] = take_async(step)
            rec["t_rollout"] = round(time.time() - t)   # the wait for finished groups
        else:
            post("/wake_up")
            if step > 0 or start > 0:   # the adapter is zero before the first update: the server already serves the base
                ck_t = time.time()
                from scripts.router_kd import checkpoint as ck  # noqa: PLC0415

                ck.write_safetensors(a.sync_path, lora.merged_tensors(adapters, lazy=True))
                rec["sync"] = post("/collective_rpc", {"method": "arc_load", "args": [str(a.sync_path)]})
                rec["t_sync"] = round(time.time() - ck_t)
            t = time.time()
            rollout_stats.clear()
            mon.start("rollout")
            groups = rollout(batch, step)
            rec["t_rollout"] = round(time.time() - t)
            rec["util_rollout"] = mon.stop() | {"tail_s": rollout_stats.get("tail_s"), "req_end_s": rollout_stats.get("req_end_s")}
            post("/sleep?level=1")
        samples = [s for g in groups for s in g]
        for s in samples:   # s["reward"] = exact-grid correctness; s["r"] = what the advantage uses
            L = len(s["ids"])
            capped = s["finish"] == "length"
            s["outcome"] = ("solved" if s["reward"] else "capped" if capped else
                            "wrong_committed" if s.get("has_grid", True) else "no_grid_stop")
            soft = 0.0
            if a.len_soft_start and L > a.len_soft_start:
                soft = -a.len_penalty * min(1.0, (L - a.len_soft_start) / max(1, a.max_tokens - a.len_soft_start))
            if a.reward_mode == "correct_len":
                pen = (soft if s["outcome"] == "solved" else -a.len_penalty if s["outcome"] == "no_grid_stop" else
                       -a.cap_penalty if capped else 0.0)
            else:
                pen = -a.len_penalty if capped else soft
            s["len_pen"], s["r"] = pen, s["reward"] + pen
        if a.passk_reward:
            k_ = a.passk_reward
            for g in groups:
                n_, c_ = len(g), int(sum(x["reward"] for x in g))
                for x in g:
                    if not x["reward"] and n_ > 1:
                        x["r"] += 1 - math.comb(n_ - 1 - c_, k_ - 1) / math.comb(n_ - 1, k_ - 1)
        # diversity readout (10-30: RL raised pass@1 but not pass@k): unbiased pass@1/@2 per group, distinct committed grids
        st = []
        for g in groups:
            n_, c_ = len(g), int(sum(x["reward"] for x in g))
            gh = [x.get("grid_h") for x in g if x.get("grid_h")]
            wh = [x.get("grid_h") for x in g if x.get("grid_h") and not x["reward"]]
            st.append((c_ / n_, 1 - math.comb(n_ - c_, 2) / math.comb(n_, 2) if n_ > 1 else c_, len(set(gh)), len(set(wh))))
        if st:
            rec["diversity"] = {"pass1": round(sum(x[0] for x in st) / len(st), 3), "pass2": round(sum(x[1] for x in st) / len(st), 3),
                                "distinct_grids": round(sum(x[2] for x in st) / len(st), 2), "distinct_wrong_grids": round(sum(x[3] for x in st) / len(st), 2)}
        rec["samples"] = len(samples)
        rec["reward"] = sum(s["reward"] for s in samples) / max(1, len(samples))
        rec["shaped_reward"] = sum(s["r"] for s in samples) / max(1, len(samples))
        rec["cap_rate"] = sum(s["finish"] == "length" for s in samples) / max(1, len(samples))
        rec["mean_len"] = sum(len(s["ids"]) for s in samples) / max(1, len(samples))
        rec["solved_any"] = sum(any(s["reward"] for s in g) for g in groups)
        rec["outcomes"] = {k: sum(s["outcome"] == k for s in samples) / max(1, len(samples))
                           for k in ("solved", "wrong_committed", "no_grid_stop", "capped")}
        train = []
        tg = []
        kinds = {"mixed": 0, "all_wrong": 0, "all_right": 0}
        for g in groups:   # every group whose shaped rewards vary (DAPO dynamic sampling drops only zero-variance groups)
            ncor = sum(s["reward"] for s in g)
            kind = "mixed" if 0 < ncor < len(g) else "all_wrong" if ncor == 0 else "all_right"
            if a.train_groups == "mixed" and kind != "mixed":
                continue
            m = sum(s["r"] for s in g) / len(g)
            w = a.allwrong_weight if kind == "all_wrong" else 1.0
            kept = [(s, w * (s["r"] - m)) for s in g if abs(s["r"] - m) > 1e-9]
            for s, _ in kept:
                s["group_kind"] = kind
            if kept and w:
                tg.append(g)
                kinds[kind] += 1
                train += kept
        rec["trained_samples"] = len(train)
        rec["trained_groups"] = len(tg)
        rec["mixed_groups"] = sum(1 for g in groups if 0 < sum(s["reward"] for s in g) < len(g))
        tr_s = [s for g in tg for s in g]   # diagnostics on the training groups (coordinator 10-25)
        rec["train_groups_acc"] = sum(s["reward"] for s in tr_s) / max(1, len(tr_s))
        rec["train_groups_mean_len"] = sum(len(s["ids"]) for s in tr_s) / max(1, len(tr_s))
        rec["train_groups_cap_rate"] = sum(s["finish"] == "length" for s in tr_s) / max(1, len(tr_s))
        if a.zero_var_cooldown:
            for g in groups:
                if zero_var(g):
                    cooldown[g[0]["output"].split("~")[0]] = step + 1 + a.zero_var_cooldown
            rec["cooldown"] = sorted(o for o, until in cooldown.items() if until > step + 1)
            if a.async_queue:   # every rank publishes its own cooldown; generators read the union (Codex 10-31)
                cf = a.async_queue / f".cooldown_rank{a.dp_rank}.json"
                cf.write_text(json.dumps(rec["cooldown"]))
                os.replace(cf, a.async_queue / f"cooldown_rank{a.dp_rank}.json")
        if base:   # paired readout: each sampled output against its own base screen (coordinator 10-26)
            per = []
            for g in groups:
                b = base.get(g[0]["output"].split("~")[0])
                if not b:
                    continue
                cap = sum(s["finish"] == "length" for s in g) / len(g)
                ln = sum(len(s["ids"]) for s in g) / len(g)
                acc = sum(s["reward"] for s in g) / len(g)
                row = {"output": g[0]["output"].split("~")[0], "level": b.get("level", "output"), "d_cap": cap - b["cap"],
                       "d_loglen": math.log(max(1.0, ln) / max(1.0, b["mean_len"])), "d_acc": acc - b["p"],
                       "nogrid": sum(s["outcome"] == "no_grid_stop" for s in g) / len(g)}
                if "nogrid" in b:
                    row["d_nogrid"] = row["nogrid"] - b["nogrid"]
                per.append(row)
            rec["paired"] = per
            win = [x for h in hist[-2:] for x in h.get("paired", [])] + per   # 3-step window (this + 2 previous)
            # eval rows are paired against the same output's screen; synthetic rows against their family's mean (noisier): separate stats
            for lvl, tag in (("output", "eval"), ("family", "synth")):
                rows = [x for x in per if x.get("level", "output") == lvl]
                if rows:
                    ks = ("d_cap", "d_loglen", "d_acc", "nogrid") + (("d_nogrid",) if all("d_nogrid" in x for x in rows) else ())
                    rec[f"paired_mean_{tag}"] = {k: sum(x[k] for x in rows) / len(rows) for k in ks} | {"n": len(rows)}
                w = [x for x in win if x.get("level", "output") == lvl]
                if len(w) >= 2:
                    rec[f"paired_3step_{tag}"] = {k: mean_se([x[k] for x in w]) for k in ("d_cap", "d_loglen", "d_acc")}
        sel_rng = random.Random(a.seed * 1000 + step)
        for s, _ in train:
            s["tok_idx"] = select_tokens(len(s["ids"]), a.pg_tokens, a.pg_max_tokens, sel_rng, a.pg_head_tokens)
        norm = max(1, sum(len(s["tok_idx"]) for s, _ in train))
        # share of trained groups and of the update (sum |adv| x tokens) by group kind (coordinator 10-25: watch all-wrong groups)
        mass = {k: sum(abs(adv) * len(s["tok_idx"]) for s, adv in train if s["group_kind"] == k) for k in kinds}
        tot = sum(mass.values()) or 1.0
        rec["trained_group_kinds"] = kinds
        rec["update_share"] = {k: round(v / tot, 4) for k, v in mass.items()}
        off.onload()
        if a.kernel_parity and train and "kernel_parity" not in done_once:
            done_once.add("kernel_parity")
            rec["kernel_parity"] = kp = kernel_parity(model, params, train, a)
            log(json.dumps({"kernel_parity": kp}))
            if a.kernel_adopt and kp["pass"]:
                cand = kp["candidate_cfg"]
                rec["adopted_cfg"] = cand
                rec["kernels"] = apply_cfg(model, cand)
                a.kernels, a.segment_tokens, a.chunk = cand["kernels"], cand["segment"], cand["chunk"]
        if tune is not None and tune["queue"] and train and "null" not in tune:
            # noise floor (10-28): the incumbent against itself; a candidate passes if it deviates no more than a rerun does
            nb = train_cfg(a, tune["incumbent"])
            kn = kernel_parity(model, params, train, a, base=nb, cand=nb, n=a.autotune_samples)
            tune["null"] = {k: kn.get(k) for k in ("global_cos", "tensor_cos", "norm_ratio", "ce_rel_diff_max", "speedup")} | {"step": step + 1}
            rec["autotune_null"] = tune["null"]
            log(json.dumps({"autotune_null": tune["null"]}))
        if tune is not None and tune["queue"] and train:
            over = {k: v for k, v in tune["queue"].pop(0).items()}
            tune["tried"].append(over)
            tb = train_cfg(a, tune["incumbent"])
            tc = train_cfg(a, {**tune["incumbent"], **over})
            kp = kernel_parity(model, params, train, a, base=tb, cand=tc, n=a.autotune_samples)
            nl = tune.get("null") or {}
            if nl.get("global_cos") is not None and kp.get("global_cos") is not None and "error" not in kp.get("candidate", {}):
                # null-relative gate: within the rerun noise (small margins), or the fixed thresholds, whichever is looser
                kp["pass_null"] = bool(kp["global_cos"] >= min(0.99, nl["global_cos"] - 0.002)
                                       and kp["tensor_cos"]["median"] >= min(0.99, nl["tensor_cos"]["median"] - 0.005)
                                       and kp["tensor_cos"]["min"] >= min(0.95, nl["tensor_cos"]["min"] - 0.05)
                                       and abs(kp["norm_ratio"] - 1) <= max(0.02, abs(nl["norm_ratio"] - 1) + 0.005)
                                       and kp["ce_rel_diff_max"] <= max(1e-2, nl["ce_rel_diff_max"] * 2))
            ok = kp["pass"] or kp.get("pass_null", False)
            adopt = bool(ok and kp.get("speedup", 0) >= a.autotune_min_speedup)
            trial = {"step": step + 1, "override": over, "pass": kp["pass"], "pass_null": kp.get("pass_null"), "speedup": kp.get("speedup"), "adopted": adopt,
                     "global_cos": kp.get("global_cos"), "tensor_cos": kp.get("tensor_cos"), "ce_rel_diff_max": kp.get("ce_rel_diff_max"),
                     "base": kp.get("base"), "candidate": kp.get("candidate")}
            if adopt:
                tune["incumbent"] = {**tune["incumbent"], **{k: v for k, v in over.items() if not k.startswith("_")}}
                rec["kernels"] = apply_cfg(model, tc)
                a.kernels, a.segment_tokens, a.chunk = tc["kernels"], tc["segment"], tc["chunk"]
            tune["trials"].append(trial)
            rec["autotune"] = trial | {"incumbent": tune["incumbent"]}
            log(json.dumps({"autotune": rec["autotune"]}))
            (a.out / "autotune_state.json").write_text(json.dumps({k: tune[k] for k in ("incumbent", "tried", "trials", "null") if k in tune},
                                                                  indent=1) + "\n")
        t = time.time()
        mon.start("train")
        opt.zero_grad(set_to_none=True)
        gt = ngt = 0
        ce_w = 0.0
        for s, adv in train:
            r = pg_backward(model, s["prompt_ids"], s["ids"], scale=adv / norm, token_idx=s["tok_idx"], max_window=a.max_window,
                            margin=a.margin, chunk=a.chunk)
            gt += r["grad_tokens"]
            ngt += r["nograd_tokens"]
            ce_w += adv * r["ce"] * r["tokens"] / norm
        if a.dp_world > 1:   # average over ranks; every rank steps (or skips) together
            t_dp = time.time()
            dp_w = dp_allreduce(params, a, step + 1, float(norm) if train else 0.0)   # token-weighted = one big batch's mean
            rec["dp"] = {"weight_total": dp_w, "local": float(norm) if train else 0.0, "s": round(time.time() - t_dp, 1)}
            train = train or ([None] if dp_w > 0 else [])
        if train:
            rec["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(rec["grad_norm"]):
                opt.step()
            else:
                rec["skipped"] = "non-finite grad"
        rec["util_train"] = mon.stop()
        rec.update(pg_objective=ce_w, t_train=round(time.time() - t), grad_tokens=gt, nograd_tokens=ngt,
                   grad_tok_s=round(gt / max(1e-9, time.time() - t)),
                   cuda_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None)
        off.offload()
        d = a.out / f"adapter_step{step + 1}"
        dt = a.out / f".tmp_adapter_step{step + 1}"   # renamed to d once complete (see the resume block)
        if dt.exists():
            shutil.rmtree(dt)
        lora.save_adapter(adapters, dt, {"step": step + 1, "lr": a.lr, "mask": str(a.mask)})
        torch.save(opt.state_dict(), dt / "optimizer.pt")
        with (dt / "groups.jsonl").open("w") as fh:  # what this step trained on (rewards, lengths), for analysis
            for g in groups:
                fh.write(json.dumps([{k: s[k] for k in ("output", "reward", "r", "finish", "outcome")} | {"len": len(s["ids"]), "grid_h": s.get("grid_h")} for s in g]) + "\n")
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            from scripts.router_kd import checkpoint as ck  # noqa: PLC0415

            mt = a.out / f".tmp_merged_step{step + 1}.safetensors"
            ck.write_safetensors(mt, lora.merged_tensors(adapters, lazy=True), {"format": "arc2-dense-overlay-v1", "rl_step": str(step + 1)})
            os.replace(mt, a.out / f"merged_step{step + 1}.safetensors")
        rec["t_step"] = round(time.time() - t_step)
        hist.append(rec)
        if a.paired_stop_step and step + 1 == a.paired_stop_step:
            rows = [x for h in hist[-4:] for x in h.get("paired", []) if x.get("level", "output") == "output"]   # steps (N-3)..N, eval only
            if len(rows) >= 2:
                r_ = mean_se([x["d_cap"] for x in rows])
                m, se = r_["mean"], r_["se"]
                rec["paired_stop_check"] = {"d_cap_mean": m, "se": se, "n": len(rows), "rows": "eval (output-level base) only"}
                if m >= 0 and m - se > -0.05:
                    rec["early_stop"] = f"paired d_cap over steps {step - 2}-{step + 1}: {m:+.3f} (SE {se:.3f}) >= 0, band excludes -0.05"
        if not rec.get("early_stop") and a.early_stop_step and step + 1 >= a.early_stop_step and len(hist) >= 3:
            len0, len_now = hist[0]["mean_len"], sum(h["mean_len"] for h in hist[-3:]) / 3
            acc0 = sum(h["reward"] for h in hist[:3]) / 3
            acc_now = sum(h["reward"] for h in hist[-3:]) / 3
            if len_now > 0.9 * len0:
                rec["early_stop"] = f"mean length {len_now:.0f} (last 3) not >= 10 % below step 1's {len0:.0f}"
            elif acc_now <= acc0:
                rec["early_stop"] = f"accuracy flat: {acc_now:.3f} (last 3) vs {acc0:.3f} (first 3)"
        (dt / "rec.json").write_text(json.dumps(rec) + "\n")
        if d.exists():   # a complete-looking dir of a step that is being redone (its optimizer was missing): replace it
            shutil.rmtree(d)
        os.replace(dt, d)
        if a.keep_adapters:
            for old in sorted(a.out.glob("adapter_step*"), key=lambda x: int(x.name[len("adapter_step"):]))[:-a.keep_adapters]:
                for f in ("adapter.safetensors", "optimizer.pt"):
                    (old / f).unlink(missing_ok=True)
        if a.async_queue and a.dp_rank == 0:
            t_pub = time.time()
            publish_async(step + 1)
            rec["t_publish"] = round(time.time() - t_pub, 1)
        flog.write(json.dumps(rec) + "\n")
        flog.flush()
        log(json.dumps(rec))
        if rec.get("early_stop"):
            log("EARLY STOP", rec["early_stop"])
            break
    if not a.async_queue:
        try:
            post("/wake_up")
        except Exception:  # noqa: BLE001
            pass
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
