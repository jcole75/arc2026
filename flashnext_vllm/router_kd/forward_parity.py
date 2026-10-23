#!/usr/bin/env python3
"""Forward parity of the HF teacher (our loader: unpruned Intel W4A16 experts + BF16 dense parts) against the served model
(research/router_kd_pilot_runbook.md, step "parity"; D1).

Reference: the served-loss sets the SFT audits already measured on the served W4A16 base (Pennyroyal, speculative decoding off, prompt
logprobs, images stripped): ``servedloss_items.json`` = [{id, game, input_ids, start, target_positions}] and the results file with the
per-item target NLL of two server launches (``lora_servedloss.json`` ``per_item.launcher`` / ``per_item.base_relaunch``; launch-to-launch
noise 0.4 % on the 10-12 self-play set, 1.0 % on the 10-08 D' set).  ``target_positions`` index the scored tokens (logprob of
``input_ids[i]`` given ``input_ids[:i]``), so the hidden state at ``i - 1`` predicts each.

Gate: mean target NLL within ``--tol`` (2 %) of the two launches' mean, and the median per-item |relative difference| within 3 %.
With ``--mask`` also the masked student's NLL and its KL to the teacher on the same positions (information only).

    python -m scripts.router_kd.forward_parity --config META --dense DIR --experts CACHE --items servedloss_items.json \\
        --ref lora_servedloss.json --out parity.json [--mask configs/flashnext/prune375nu_arc3_capture_20261018.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from scripts.router_kd import kd
from scripts.router_kd import long_context as lc
from scripts.router_kd import model as rm
from scripts.router_kd import runner


def reference_nll(ref: dict[str, Any], launches=("launcher", "base_relaunch")) -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for launch in launches:
        for row in ref["per_item"].get(launch, []):
            out.setdefault(row["id"], []).append(float(row["nll"]))
    return {k: sum(v) / len(v) for k, v in out.items()}


@torch.no_grad()
def item_nll(model, item: dict[str, Any], *, chunk: int, teacher_top=None) -> dict[str, Any]:
    ids = torch.tensor(item["input_ids"], dtype=torch.long)
    targets = torch.tensor(sorted(int(t) for t in item["target_positions"]), dtype=torch.long)
    pos = targets - 1
    inputs = lc.prepare_inputs(model, ids)
    h = runner.hidden_at(model, inputs, pos, chunk=chunk)
    top = kd.teacher_topk(h, lc.lm_head(model), tokens=ids[targets])
    out = {"id": item["id"], "game": item.get("game"), "targets": int(len(targets)), "nll": float(top["nll"].mean()),
           "top1": float(top["top1"].float().mean()), "_top": top, "_h": h}
    if teacher_top is not None:
        out["kl_to_teacher"] = float(kd.coarse_kl(h, lc.lm_head(model), teacher_top["ids"], teacher_top["lp"]).mean())
    return out


def parity(model, items: list[dict[str, Any]], ref: dict[str, float], *, chunk: int = 8192, tol: float = 0.02, item_tol: float = 0.03,
           student_kept: dict[int, list[int]] | None = None, log=print) -> dict[str, Any]:
    rows = []
    for item in items:
        rm.set_keep_masks(model, None)
        t = item_nll(model, item, chunk=chunk)
        row = {k: v for k, v in t.items() if not k.startswith("_")}
        if item["id"] in ref:
            row["served_nll"] = ref[item["id"]]
            row["rel"] = (row["nll"] - ref[item["id"]]) / ref[item["id"]]
        if student_kept is not None:
            rm.set_keep_masks(model, student_kept)
            s = item_nll(model, item, chunk=chunk, teacher_top=t["_top"])
            row["student_nll"], row["student_kl"] = s["nll"], s["kl_to_teacher"]
            rm.set_keep_masks(model, None)
        rows.append(row)
        log(json.dumps(row))
    scored = [r for r in rows if "served_nll" in r]
    n = sum(r["targets"] for r in scored)
    ours = sum(r["nll"] * r["targets"] for r in scored) / max(1, n)
    served = sum(r["served_nll"] * r["targets"] for r in scored) / max(1, n)
    med = statistics.median(abs(r["rel"]) for r in scored) if scored else None
    rel = (ours - served) / served if scored else None
    ok = bool(scored) and abs(rel) <= tol and med <= item_tol
    out = {"items": rows, "mean_nll": ours, "served_mean_nll": served, "rel": rel, "median_abs_item_rel": med, "pass": ok,
           "tol": tol, "item_tol": item_tol}
    if student_kept is not None:
        out["student_mean_nll"] = sum(r["student_nll"] * r["targets"] for r in rows) / max(1, sum(r["targets"] for r in rows))
        out["student_kl"] = sum(r["student_kl"] * r["targets"] for r in rows) / max(1, sum(r["targets"] for r in rows))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mask", type=Path, default=None)
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--chunk", type=int, default=8192)
    a = p.parse_args(argv)
    model = rm.load_from_args(a)        # teacher-sized: all experts (the student is the masked view)
    items = json.loads(a.items.read_text())
    ref = reference_nll(json.loads(a.ref.read_text()))
    kept = rm.kept_from_mask(a.mask)[0] if a.mask else None
    res = parity(model, items, ref, chunk=a.chunk, tol=a.tol, student_kept=kept)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"PARITY": {k: res[k] for k in ("mean_nll", "served_mean_nll", "rel", "median_abs_item_rel", "pass")}}))
    return 0 if res["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
