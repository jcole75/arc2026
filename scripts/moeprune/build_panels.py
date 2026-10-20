#!/usr/bin/env python3
"""Task panels for the MoE-prune / memory-hole proof of concept (Qwen3.6-35B-A3B), 2026-10-20.

Source: ARC Concept Forge train_safe corpus (synthetic, generic core knowledge; never the quarantine partition).
Small boards only, so a thinking attempt is a few thousand tokens and the model can already solve many of them:
  - every board <= MAX_DIM per side, total cells <= MAX_CELLS, 2..5 train pairs, exactly 1 test pair.
Panels (ARC challenge format + solutions):
  calib   : partition "train", up to PER_FAMILY_CALIB tasks per family  -> routing capture, router KD, RL prompts
  evalcand: partitions "test_unseen_composition" + "validation_parameter_holdout", up to PER_FAMILY_EVAL per family
            -> screened with the base model, then split into eval panels
Within a family, tasks are taken in task_id order (the suffix is a content hash, so this is a deterministic random draw).
usage: build_panels.py [--out DIR]
"""
import argparse, json, os, re, collections

ROOT = "/media/jcole75/8T/arc2026-data/arc-concept-forge"
MAX_DIM, MAX_CELLS = 15, 1800
PER_FAMILY_CALIB, PER_FAMILY_EVAL = 3, 2

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/media/jcole75/8T/arc2026-data/moeprune_panels_20261020")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

assign = json.load(open(f"{ROOT}/splits.json"))["task_assignments"]
fam_re = re.compile(r"^syn_(.*)_[0-9a-f]{12}$")
best = collections.defaultdict(list)  # (partition, family) -> [(task_id, task)]


def ok(t):
    if len(t["test"]) != 1 or not 2 <= len(t["train"]) <= 5:
        return False
    boards = [p["input"] for p in t["train"] + t["test"]] + [p["output"] for p in t["train"] + t["test"]]
    if any(not b or len(b) > MAX_DIM or len(b[0]) > MAX_DIM for b in boards):
        return False
    return sum(len(b) * len(b[0]) for b in boards) <= MAX_CELLS


n = 0
with open(f"{ROOT}/train_safe/tasks.jsonl") as f:
    for line in f:
        n += 1
        r = json.loads(line)
        tid = r["task_id"]; part = assign.get(tid)
        if part not in ("train", "test_unseen_composition", "validation_parameter_holdout"):
            continue
        m = fam_re.match(tid)
        fam = m.group(1) if m else tid
        if not ok(r["task"]):
            continue
        cap = PER_FAMILY_CALIB if part == "train" else PER_FAMILY_EVAL
        part = "train" if part == "train" else "heldout"
        lst = best[(part, fam)]
        lst.append((tid, r["task"])); lst.sort(key=lambda x: x[0]); del lst[cap:]
print("scanned", n)

for part, name in (("train", "calib"), ("heldout", "evalcand")):
    ch, sol, fams = {}, {}, {}
    for (p, fam), lst in sorted(best.items()):
        if p != part:
            continue
        for tid, t in lst:
            ch[tid] = {"train": t["train"], "test": [{"input": x["input"]} for x in t["test"]]}
            sol[tid] = [x["output"] for x in t["test"]]
            fams[tid] = fam
    json.dump(ch, open(f"{a.out}/{name}_challenges.json", "w"))
    json.dump(sol, open(f"{a.out}/{name}_solutions.json", "w"))
    json.dump(fams, open(f"{a.out}/{name}_families.json", "w"))
    print(name, len(ch), "tasks,", len(set(fams.values())), "families")
