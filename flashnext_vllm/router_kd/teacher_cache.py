#!/usr/bin/env python3
"""Teacher pass for router KD: the unpruned W4A16 Flash-Next scores every target position of the selected sequences and keeps its top-64
log-probabilities (float32) + ids (research/router_kd_pilot_runbook.md, step "teacher").

Per sequence: chunked no-grad prefill up to the last target, hidden states at the target positions, lm_head in 1,024-row chunks, log-softmax,
top-64 -> ``OUT/<sha1(id)>.pt`` (format ``arc3-router-kd-teacher-v1``; also the NLL and top-1 hit of the recorded token) + a line in
``OUT/index.jsonl``.  Resumable: ids already in the index are skipped.  ``--splits train,held`` (default both) chooses the selection lists.

    python -m scripts.router_kd.teacher_cache --config META --dense DIR --experts CACHE --examples EXDIR --out TEACHER_DIR [--splits held]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.router_kd import data
from scripts.router_kd import model as rm
from scripts.router_kd import runner


def run(model, sequences, out_dir: Path, *, chunk: int, log=print, budget_s: float | None = None) -> dict:
    done = runner.done_ids(out_dir)
    t0 = time.time()
    n_seq = n_pos = n_tok = 0
    errors = []
    for seq in sequences:
        if "error" in seq:
            errors.append(seq)
            continue
        if seq["id"] in done:
            continue
        ts = time.time()
        rec = runner.teacher_record(model, seq, chunk=chunk)
        runner.save_record(out_dir, rec)
        n_seq += 1
        n_pos += len(rec["positions"])
        n_tok += int(rec["positions"][-1]) + 1 if len(rec["positions"]) else 0
        dt = time.time() - t0
        log(json.dumps({"seq": seq["id"], "targets": len(rec["positions"]), "tokens": int(seq["input_ids"].numel()),
                        "nll": round(float(rec["nll"].mean()), 4), "top1": round(float(rec["top1"].float().mean()), 4),
                        "s": round(time.time() - ts, 1), "tok_s": round(n_tok / max(dt, 1e-6)),
                        "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}))
        if budget_s is not None and dt > budget_s:
            log(json.dumps({"stopped": "budget", "seconds": round(dt)}))
            break
    return {"sequences": n_seq, "positions": n_pos, "tokens_prefilled": n_tok, "seconds": round(time.time() - t0, 1), "errors": errors}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rm.add_model_args(p)
    p.add_argument("--examples", type=Path, required=True, help="data.py directory (examples.jsonl + selection.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", default="held,train")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--budget-min", type=float, default=None)
    a = p.parse_args(argv)
    model = rm.load_from_args(a)                      # teacher: all 512 experts
    ids = [i for split in a.splits.split(",") for i in data.selection_ids(a.examples, split)]
    res = run(model, runner.iter_sequences(a.examples, ids, meta=a.config), a.out, chunk=a.chunk,
              budget_s=a.budget_min * 60 if a.budget_min else None)
    print(json.dumps({"TEACHER_DONE": res}))
    return 0 if not res["errors"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
