#!/usr/bin/env python3
"""Gate 0 of the router-KD pilot: router-gradient parity of the fast GatedDeltaNet kernels (fla 0.5.2, ``native``) against the exact PyTorch
recurrence (``torch_segmented``) on real windows of the pruned student (research/router_kd_feasibility_20261022.md section 1).

The ARC-2 parity failures (LoRA gradient cosine 0.973 / 0.926 / 0.461) were measured on Qwen3.5 models; nothing was ever measured for
Flash-Next or for router gradients.  Here, for each of ``--windows`` windows (the last reply of a training sequence plus ``--margin`` tokens,
with its whole prefix in a frozen cache, i.e. exactly a training window): the window loss is the NLL of the recorded reply tokens (no teacher
needed, so the gate runs first), and the router gradients of all 48 layers are computed once per kernel profile in the same process (the
kernels are switched by module attribute, ``scripts/router_kd/kernels.py``; the weights are identical).

Decision (written to the JSON): ``use_native`` when the global cosine is >= ``--min-cos`` (0.99), the median per-layer cosine >= 0.99, the
worst layer >= ``--min-layer-cos`` (0.95) and the window hidden states agree to a relative 1e-2; otherwise train with ``torch_segmented``.
Also records the time and peak memory per profile (the speed input of the runbook) and ``kernels.describe()`` (what is bound: fla / FlashQLA /
causal_conv1d / torch).

    python -m scripts.router_kd.gate0 --config META --dense DIR --experts CACHE --examples EXDIR --out gate0.json [--windows 3]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from scripts.router_kd import data
from scripts.router_kd import kernels
from scripts.router_kd import long_context as lc
from scripts.router_kd import model as rm
from scripts.router_kd import runner
from scripts.router_kd import w4_experts as w4


def window_grads(model, seq: dict[str, Any], *, max_window: int, margin: int, chunk: int) -> dict[str, Any]:
    params = w4.trainable_parameters(model)
    for p in params:
        p.grad = None
    positions = runner.positions_of(seq)
    windows = runner.plan_windows(positions, max_window=max_window, margin=margin)
    w0, w1, idx = windows[-1]
    inputs = runner.model_inputs(model, seq)
    cache = lc.new_cache(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    lc.prefill(model, inputs, cache, 0, w0, chunk=chunk)
    t1 = time.time()
    head = lc.lm_head(model)
    tokens = torch.as_tensor(seq["input_ids"]).long()[positions[idx] + 1]
    with (lc.FrozenCache(cache, model) if w0 > 0 else contextlib.nullcontext()):
        h = lc.window_hidden(model, inputs, cache, w0, w1)
        rows = h.index_select(0, (positions[idx] - w0).to(h.device))
        lp = torch.log_softmax(head(rows).float(), -1)
        loss = -lp.gather(-1, tokens.to(lp.device)[:, None]).mean()
        loss.backward()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t2 = time.time()
    return {"grads": [p.grad.detach().float().cpu().clone() for p in params], "hidden": rows.detach().float().cpu(), "loss": float(loss.detach()),
            "window": [w0, w1], "targets": int(len(idx)), "prefill_s": round(t1 - t0, 2), "window_s": round(t2 - t1, 2),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    cos_layers, rel_layers = [], []
    for ga, gb in zip(a["grads"], b["grads"]):
        cos_layers.append(float(torch.nn.functional.cosine_similarity(ga.flatten(), gb.flatten(), dim=0)))
        rel_layers.append(float((ga - gb).norm() / gb.norm().clamp_min(1e-30)))
    fa, fb = torch.cat([g.flatten() for g in a["grads"]]), torch.cat([g.flatten() for g in b["grads"]])
    srt = sorted(cos_layers)
    return {"global_cos": float(torch.nn.functional.cosine_similarity(fa, fb, dim=0)), "global_rel": float((fa - fb).norm() / fb.norm()),
            "layer_cos_min": srt[0], "layer_cos_median": srt[len(srt) // 2], "layer_cos": cos_layers, "layer_rel": rel_layers,
            "hidden_rel": float((a["hidden"] - b["hidden"]).norm() / b["hidden"].norm()), "loss": [a["loss"], b["loss"]],
            "norm_ratio": float(fa.norm() / fb.norm())}


def gate(model, sequences, *, profiles=("native", "torch_segmented"), max_window: int = 8192, margin: int = 1024, chunk: int = 8192,
         min_cos: float = 0.99, min_layer_cos: float = 0.95, log=print) -> dict[str, Any]:
    out: dict[str, Any] = {"profiles": {}, "windows": []}
    for prof in profiles:
        out["profiles"][prof] = kernels.set_profile(prof)
    for seq in sequences:
        per = {}
        for prof in profiles:
            kernels.set_profile(prof)
            per[prof] = window_grads(model, seq, max_window=max_window, margin=margin, chunk=chunk)
        cmp = compare(per[profiles[0]], per[profiles[1]])
        rec = {"id": seq["id"], "window": per[profiles[0]]["window"], "targets": per[profiles[0]]["targets"],
               "timing": {p: {k: per[p][k] for k in ("prefill_s", "window_s", "peak_gib")} for p in profiles},
               **{k: v for k, v in cmp.items() if k not in ("layer_cos", "layer_rel")}, "layer_cos": [round(x, 5) for x in cmp["layer_cos"]]}
        out["windows"].append(rec)
        log(json.dumps({k: v for k, v in rec.items() if k != "layer_cos"}))
    kernels.set_profile(profiles[1])
    ws = out["windows"]
    ok = bool(ws) and all(w["global_cos"] >= min_cos and w["layer_cos_median"] >= 0.99 and w["layer_cos_min"] >= min_layer_cos
                          and w["hidden_rel"] <= 1e-2 for w in ws)
    out["decision"] = {"use": profiles[0] if ok else profiles[1], "pass": ok, "min_cos": min_cos, "min_layer_cos": min_layer_cos,
                       "worst_global_cos": min((w["global_cos"] for w in ws), default=None),
                       "worst_layer_cos": min((w["layer_cos_min"] for w in ws), default=None)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--mask", type=Path, default=Path(__file__).resolve().parents[2] / "configs/flashnext/prune375nu_arc3_capture_20261018.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--max-window", type=int, default=8192)
    p.add_argument("--margin", type=int, default=1024)
    p.add_argument("--max-prefix-tokens", type=int, default=60000, help="pick sequences up to this length (memory, time)")
    p.add_argument("--split", default="held", help="selection split to take the windows from (held: the 8-60k cut contexts; only gradients "
                   "are measured, nothing is trained)")
    p.add_argument("--min-cos", type=float, default=0.99)
    p.add_argument("--min-layer-cos", type=float, default=0.95)
    p.add_argument("--probe-lengths", default="", help="also probe peak memory / time of a training window at these context lengths with "
                   "random tokens (e.g. 32768,65536,131072), for both profiles")
    p.add_argument("--probe-reply", type=int, default=2048)
    a = p.parse_args(argv)
    kept, _ = rm.kept_from_mask(a.mask)
    model = rm.load_from_args(a, kept=kept)
    probes = []
    for length in [int(x) for x in a.probe_lengths.split(",") if x]:
        vocab = model.config.text_config.vocab_size
        seq = {"id": f"probe-{length}", "input_ids": torch.randint(1000, min(vocab, 150000), (length,)),
               "targets": torch.arange(length - a.probe_reply, length)}
        for prof in ("native", "torch_segmented"):
            kernels.set_profile(prof)
            try:
                r = window_grads(model, seq, max_window=a.max_window, margin=a.margin, chunk=8192)
                probes.append({"length": length, "profile": prof, **{k: r[k] for k in ("window", "prefill_s", "window_s", "peak_gib")}})
            except torch.cuda.OutOfMemoryError as exc:   # recorded, the runbook lowers --max-window
                probes.append({"length": length, "profile": prof, "oom": str(exc)[:200]})
                torch.cuda.empty_cache()
            print(json.dumps(probes[-1]), flush=True)
    seqs = []
    for seq in runner.iter_sequences(a.examples, data.selection_ids(a.examples, a.split), meta=a.config):
        if "error" not in seq and int(seq["input_ids"].numel()) <= a.max_prefix_tokens:
            seqs.append(seq)
        if len(seqs) >= a.windows:
            break
    res = gate(model, seqs, max_window=a.max_window, margin=a.margin, min_cos=a.min_cos, min_layer_cos=a.min_layer_cos)
    res["probes"] = probes
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"GATE0": res["decision"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
