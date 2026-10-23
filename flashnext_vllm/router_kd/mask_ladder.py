#!/usr/bin/env python3
"""Mask KL ladder: forward-only held-out KL of each prune mask vs the unpruned W4 teacher, before any training
(research/router_kd_pilot_runbook.md; owner question 10-22 "we don't know how good REAP 50, 43.75 or 37.5 are yet").

One load of the teacher-sized model (all 512 experts resident); each mask runs in masked mode (dropped experts' router logits -inf, the same
function as the physical prune), with plain W4 experts and with the served int3 layers emulated (humming's load-time int3 g128 requant of
the W4 experts on L6-23 + L40-43, ``w4_experts.humming_requant_int3``).  The KL is the coarse (top-64 + tail) KL against the teacher cache of
``teacher_cache.py`` on the held-out sequences; per arm: token-weighted mean with a sequence-bootstrap 95 % CI, the per-sequence mean/SD/
p10/p50/p90, top-1 agreement, and the paired difference to the base mask (sequence bootstrap).  Two sanity arms: the unpruned W4 model must
give KL 0 (the cache is reproducible), and unpruned + int3 isolates the int3 cost.

Default masks (``--masks tag=path``):
  base375   gate-mass 37.5 % non-uniform  configs/flashnext/prune375nu_arc3_capture_20261018.json  (0691a65a66ae, the served base)
  reap375   REAP 37.5 % uniform           configs/flashnext/prune375reap_arc3_capture_20261022.json (``build-reap375`` below)
  reap4375  REAP 43.75 % uniform          configs/flashnext/prune4375reap_arc3_capture_20261021.json
  reap50    REAP 50 % uniform             configs/flashnext/prune50reap_arc3_capture_20261021.json

    python -m scripts.router_kd.mask_ladder run --config META --dense DIR --experts CACHE --examples EXDIR --teacher TDIR --out ladder.json
    python -m scripts.router_kd.mask_ladder build-reap375 [--scores .../reap_scores.json] [--out configs/flashnext/prune375reap_...json]
    python -m scripts.router_kd.mask_ladder build-reapnu375   (REAP ranking with base375's per-layer counts; add it with --masks)

The pilot trains ``base375`` unless ``--pick lowest375`` and REAP 37.5 % beats it with a paired CI that excludes 0.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from scripts.router_kd import data
from scripts.router_kd import model as rm
from scripts.router_kd import runner

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MASKS = {
    "base375": REPO / "configs/flashnext/prune375nu_arc3_capture_20261018.json",
    "reap375": REPO / "configs/flashnext/prune375reap_arc3_capture_20261022.json",
    "reap4375": REPO / "configs/flashnext/prune4375reap_arc3_capture_20261021.json",
    "reap50": REPO / "configs/flashnext/prune50reap_arc3_capture_20261021.json",
}
REAPNU375 = REPO / "configs/flashnext/prune375reapnu_arc3_capture_20261022.json"  # not a default arm until it is scored
REAP_SCORES = Path("/media/jcole75/8T/arc2026-runs/gh200-router-recovery/reap-scores-20261021/reap_scores.json")


def paired(per_a: list[dict], per_b: list[dict], *, boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Token-weighted KL(a) - KL(b) over the same sequences, with a sequence-bootstrap 95 % CI."""
    by_b = {r["id"]: r for r in per_b}
    pairs = [(r, by_b[r["id"]]) for r in per_a if r["id"] in by_b]
    if not pairs:
        return {}

    def diff(sample):
        n = sum(a["n"] for a, _ in sample)
        return (sum(a["kl_sum"] for a, _ in sample) - sum(b["kl_sum"] for _, b in sample)) / max(1, n)

    rng = random.Random(seed)
    bs = sorted(diff([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(boot))
    return {"diff": diff(pairs), "ci95": [bs[int(0.025 * (boot - 1))], bs[int(0.975 * (boot - 1))]], "sequences": len(pairs)}


def ladder(model, held: list[dict], teacher_dir: Path, masks: dict[str, dict[int, list[int]] | None], *, int3_layers: list[int],
           modes=("w4", "int3"), base: str = "base375", chunk: int = 8192, log=print) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    plan = [("unpruned", None)] + [(t, k) for t, k in masks.items()]
    for tag, kept in plan:
        for mode in modes:
            t0 = time.time()
            rm.set_keep_masks(model, kept)
            rm.set_requant(model, int3_layers if mode == "int3" else [], "int3_humming" if mode == "int3" else None)
            res = runner.heldout_kl(model, held, teacher_dir, chunk=chunk)
            res["seconds"] = round(time.time() - t0, 1)
            arms[f"{tag}/{mode}"] = res
            log(json.dumps({"arm": f"{tag}/{mode}", **{k: v for k, v in res.items() if k != "per_seq"}}))
    rm.set_keep_masks(model, None)
    rm.set_requant(model, [], None)
    out: dict[str, Any] = {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_seq"} for k, v in arms.items()},
                           "per_seq": {k: v["per_seq"] for k, v in arms.items()}, "paired_vs_base": {}}
    for mode in modes:
        b = arms.get(f"{base}/{mode}")
        if b is None:
            continue
        for tag in masks:
            if tag != base:
                out["paired_vs_base"][f"{tag}/{mode}"] = paired(arms[f"{tag}/{mode}"]["per_seq"], b["per_seq"])
    sanity = arms.get("unpruned/w4")
    out["sanity_unpruned_kl"] = sanity["kl_token_mean"] if sanity else None
    return out


def pick(result: dict[str, Any], *, rule: str = "base", base: str = "base375", mode: str = "int3") -> dict[str, Any]:
    choice, why = base, "default: the served base mask"
    if rule == "lowest375":
        pv = result["paired_vs_base"].get(f"reap375/{mode}")
        if pv and pv["ci95"][1] < 0:
            choice, why = "reap375", f"REAP 37.5 % KL lower than the base by {-pv['diff']:.5f} (paired CI {pv['ci95']}, {mode})"
    return {"pilot_mask": choice, "why": why}


def held_sequences(examples: Path, meta: Path, *, max_tokens: int | None, max_sequences: int | None) -> list[dict]:
    ids = data.selection_ids(examples, "held")
    seqs, total = [], 0
    for seq in runner.iter_sequences(examples, ids, meta=meta):
        if "error" in seq:
            continue
        n = int(seq["input_ids"].numel())
        if max_tokens is not None and total + n > max_tokens and seqs:
            break
        seqs.append(seq)
        total += n
        if max_sequences is not None and len(seqs) >= max_sequences:
            break
    return seqs


def build_reap375(scores_path: Path, out: Path, *, reference: Path = DEFAULT_MASKS["base375"], reference_counts: bool = False) -> dict[str, Any]:
    """REAP 37.5 % uniform (192 dropped per layer) with the super-expert protection of the 10-21 REAP masks (factor 10, at most 8 per layer),
    without rewriting the scores directory's ``reap_masks_report.json`` (``router_recovery.reap_masks`` would).  ``reference_counts``: drop
    the reference's own per-layer counts instead (REAP ranking with the base mask's non-uniform allocation, ARC-2's untested cell 10-22)."""
    from scripts import expert_prune as ep  # noqa: PLC0415
    from scripts import router_recovery as rr  # noqa: PLC0415

    raw = scores_path.read_bytes()
    scores = json.loads(raw)
    supers = rr.super_experts(scores, factor=10.0, max_per_layer=8)
    plan = ep.load_mask(reference)
    layers = int(scores["layers"])
    n = [plan["dropped_counts"][layer] for layer in range(layers)] if reference_counts else plan["dropped_total"] // layers
    cmd = "build-reapnu375" if reference_counts else "build-reap375"
    provenance = {"scores": str(scores_path), "scores_sha256": ep.sha256_bytes(raw), **scores["source"], "routing": scores["routing"],
                  "router_agreement_min": scores["router_agreement_min"],
                  "derived_by": f"scripts/router_kd/mask_ladder.py {cmd} (router_recovery.reap_mask, factor 10, max 8 per layer)",
                  "reference_mask": {"file": reference.name, "sha256": plan["sha256"]}}
    mask = rr.reap_mask(scores, n, supers=supers, provenance=provenance, references={reference.stem: plan})
    body = json.dumps(mask, sort_keys=True, allow_nan=False) + "\n"
    if out.exists() and out.read_text() != body:
        raise SystemExit(f"{out} exists with different content")
    if not out.exists():
        ep.write_json_atomic(out, mask)
    check = ep.load_mask(out)
    return {"path": str(out), "sha256": check["sha256"], "dropped_per_layer": n, "protected": len(supers["flagged"]),
            "heldout_weight_on_pruned": mask["heldout_routing_on_pruned"]["weight_mean"],
            "jaccard_vs_base": mask["references_same_tokens"][reference.stem]["jaccard_mean"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    rm.add_model_args(r)
    r.add_argument("--examples", type=Path, required=True)
    r.add_argument("--teacher", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--masks", nargs="*", default=[f"{k}={v}" for k, v in DEFAULT_MASKS.items()])
    r.add_argument("--int3-layers", default=rm.W3_LAYERS_SERVED)
    r.add_argument("--modes", default="w4,int3")
    r.add_argument("--max-held-tokens", type=int, default=400_000)
    r.add_argument("--max-held-sequences", type=int, default=None)
    r.add_argument("--pick", default="base", choices=("base", "lowest375"))
    r.add_argument("--chunk", type=int, default=8192)
    b = sub.add_parser("build-reap375")
    b.add_argument("--scores", type=Path, default=REAP_SCORES)
    b.add_argument("--out", type=Path, default=DEFAULT_MASKS["reap375"])
    bn = sub.add_parser("build-reapnu375")
    bn.add_argument("--scores", type=Path, default=REAP_SCORES)
    bn.add_argument("--out", type=Path, default=REAPNU375)
    a = p.parse_args(argv)
    if a.cmd in ("build-reap375", "build-reapnu375"):
        print(json.dumps(build_reap375(a.scores, a.out, reference_counts=a.cmd == "build-reapnu375")))
        return 0
    masks, shas = {}, {}
    for spec in a.masks:
        tag, _, path = spec.partition("=")
        kept, plan = rm.kept_from_mask(path)
        masks[tag], shas[tag] = kept, plan["sha256"]
    model = rm.load_from_args(a)
    held = held_sequences(a.examples, a.config, max_tokens=a.max_held_tokens, max_sequences=a.max_held_sequences)
    res = ladder(model, held, a.teacher, masks, int3_layers=rm.parse_layers(a.int3_layers), modes=tuple(a.modes.split(",")), chunk=a.chunk)
    res["masks"] = {t: {"path": spec.partition("=")[2], "sha256": shas[t]} for t, spec in zip(masks, a.masks)}
    res["held"] = {"sequences": len(held), "tokens": sum(int(s["input_ids"].numel()) for s in held)}
    res["pick"] = pick(res, rule=a.pick)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"LADDER_DONE": {"arms": {k: round(v["kl_token_mean"], 6) for k, v in res["arms"].items()}, "pick": res["pick"],
                                      "sanity_unpruned_kl": res["sanity_unpruned_kl"]}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
