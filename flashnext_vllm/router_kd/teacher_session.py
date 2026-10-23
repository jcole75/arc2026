#!/usr/bin/env python3
"""One teacher load for the three teacher-side steps of the pilot (research/router_kd_pilot_runbook.md): forward parity vs the served model,
the teacher top-64 cache, and the mask KL ladder.  Loading the 74 GB teacher (all 512 W4 experts) takes ~10 min, so the three share it.

Order and stops:
1. ``--parity-items/--parity-ref``: ``forward_parity.parity``; FAIL (|rel| > tol) stops the session with exit 4 (the loader or the dense
   source is wrong; nothing downstream would mean anything), unless ``--continue-on-parity-fail``.
2. Teacher cache for the selection's held split, then its train split (``--teacher-budget-min`` caps the train part; resumable).
3. Mask ladder (``mask_ladder.ladder``) on the held split, every mask with plain W4 and with the int3 layers emulated; sanity: the unpruned
   arm must reproduce the cache (KL < 1e-4) or the session exits 5.

    python -m scripts.router_kd.teacher_session --config META --dense DIR --experts CACHE --examples EXDIR --teacher TDIR --out-dir OUT \\
        --parity-items servedloss_items.json --parity-ref lora_servedloss.json [--skip-ladder] [--skip-teacher]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.router_kd import data
from scripts.router_kd import forward_parity as fp
from scripts.router_kd import mask_ladder as ml
from scripts.router_kd import model as rm
from scripts.router_kd import runner
from scripts.router_kd import teacher_cache as tcache


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--parity-items", type=Path, default=None)
    p.add_argument("--parity-ref", type=Path, default=None)
    p.add_argument("--parity-mask", type=Path, default=ml.DEFAULT_MASKS["base375"])
    p.add_argument("--parity-tol", type=float, default=0.02)
    p.add_argument("--continue-on-parity-fail", action="store_true")
    p.add_argument("--skip-teacher", action="store_true")
    p.add_argument("--teacher-budget-min", type=float, default=None)
    p.add_argument("--skip-ladder", action="store_true")
    p.add_argument("--masks", nargs="*", default=[f"{k}={v}" for k, v in ml.DEFAULT_MASKS.items()])
    p.add_argument("--int3-layers", default=rm.W3_LAYERS_SERVED)
    p.add_argument("--modes", default="w4,int3")
    p.add_argument("--max-held-tokens", type=int, default=400_000)
    p.add_argument("--pick", default="base", choices=("base", "lowest375"))
    p.add_argument("--chunk", type=int, default=8192)
    a = p.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log = runner.jsonl_log(a.out_dir / "teacher_session.jsonl")

    def say(msg):
        print(msg, flush=True)
        try:
            log(json.loads(msg) if isinstance(msg, str) and msg.startswith("{") else {"msg": str(msg)})
        except json.JSONDecodeError:
            log({"msg": str(msg)})

    t0 = time.time()
    model = rm.load_from_args(a, log=say)
    say(json.dumps({"loaded_s": round(time.time() - t0), "census_gib": rm.memory_census(model)}))
    if a.parity_items:
        items = json.loads(a.parity_items.read_text())
        ref = fp.reference_nll(json.loads(a.parity_ref.read_text()))
        kept = rm.kept_from_mask(a.parity_mask)[0] if a.parity_mask else None
        res = fp.parity(model, items, ref, chunk=a.chunk, tol=a.parity_tol, student_kept=kept, log=say)
        (a.out_dir / "parity.json").write_text(json.dumps(res, indent=1) + "\n")
        say(json.dumps({"PARITY": {k: res[k] for k in ("mean_nll", "served_mean_nll", "rel", "median_abs_item_rel", "pass")}}))
        if not res["pass"] and not a.continue_on_parity_fail:
            return 4
    if not a.skip_teacher:
        for split in ("held", "train"):
            ids = data.selection_ids(a.examples, split)
            res = tcache.run(model, runner.iter_sequences(a.examples, ids, meta=a.config), a.teacher, chunk=a.chunk, log=say,
                             budget_s=a.teacher_budget_min * 60 if (a.teacher_budget_min and split == "train") else None)
            say(json.dumps({"TEACHER": split, **{k: v for k, v in res.items() if k != "errors"}, "errors": len(res["errors"])}))
    if not a.skip_ladder:
        masks, shas = {}, {}
        for spec in a.masks:
            tag, _, path = spec.partition("=")
            masks[tag], plan = rm.kept_from_mask(path)
            shas[tag] = plan["sha256"]
        held = ml.held_sequences(a.examples, a.config, max_tokens=a.max_held_tokens, max_sequences=None)
        res = ml.ladder(model, held, a.teacher, masks, int3_layers=rm.parse_layers(a.int3_layers), modes=tuple(a.modes.split(",")),
                        chunk=a.chunk, log=say)
        res["masks"] = {t: {"path": spec.partition("=")[2], "sha256": shas[t]} for t, spec in zip(masks, a.masks)}
        res["held"] = {"sequences": len(held), "tokens": sum(int(s["input_ids"].numel()) for s in held)}
        res["pick"] = ml.pick(res, rule=a.pick)
        (a.out_dir / "ladder.json").write_text(json.dumps(res, indent=1) + "\n")
        say(json.dumps({"LADDER": {k: round(v["kl_token_mean"], 6) for k, v in res["arms"].items()}, "pick": res["pick"]}))
        if res["sanity_unpruned_kl"] is None or abs(res["sanity_unpruned_kl"]) > 1e-4:
            say(json.dumps({"stop": "unpruned arm does not reproduce the teacher cache", "kl": res["sanity_unpruned_kl"]}))
            return 5
    say(json.dumps({"SESSION_DONE_s": round(time.time() - t0)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
