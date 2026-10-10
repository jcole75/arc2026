#!/usr/bin/env python3
"""Paired second-guess comparison: fork each answered output's snapshot from a base run (codex_arm.py records) with a
variant's second-guess prompt. First/chain records are copied unchanged, so score.py compares second-guess prompts on
identical first answers.
usage: sg_replay.py --base RUNS/base --variants V.json --variant NAME --out RUNS/NAME [--tasks ids.json] [--concurrency 8]
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--variants", required=True); ap.add_argument("--variant", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--tasks"); ap.add_argument("--concurrency", type=int, default=8)
ap.add_argument("--split", default="evaluation")
a, rest = ap.parse_known_args()
# reuse codex_arm's codex() runner and flags
sys.argv = [sys.argv[0], "--variants", a.variants, "--variant", a.variant, "--tasks", "/dev/null", "--out", a.out]
src = (Path(__file__).parent / "codex_arm.py").read_text().split("\ntids = json.load(open(args.tasks))")[0]
exec(compile(src, "codex_arm.py", "exec"))  # defines codex(), SECOND, SG_GATE, SOL, log(), DA, REC

keep = set(json.load(open(a.tasks))) if a.tasks else None
base = [r for r in map(json.loads, open(Path(a.base) / "records.jsonl"))
        if r["kind"] in ("first", "chain") and (keep is None or r["task"] in keep)]
done = set()
if REC.exists():
    done = {(r["task"], r["test_index"]) for r in map(json.loads, open(REC)) if r["kind"] == "second"}


def one(r):
    k = (r["task"], r["test_index"])
    if k in done:
        return
    log(dict(r, variant=a.variant, reused_from=str(a.base)))
    if r.get("grid") is None or not r.get("snap"):
        return
    f = codex(["fork", r["snap"]], SECOND)
    g2 = DA.parse_grid(f["text"])
    sol = SOL[r["task"]][r["test_index"]]
    log({"variant": a.variant, "task": r["task"], "test_index": r["test_index"], "kind": "second", "grid": g2,
         "correct": g2 == sol, "first_correct": r["correct"], "same_as_first": g2 == r["grid"], "usage": f["usage"],
         "tools": f["tools"], "error": f["error"], "seconds": f["seconds"], "text_tail": f["text"][-400:]})


with ThreadPoolExecutor(a.concurrency) as ex:
    list(ex.map(one, base))
print("DONE", flush=True)
