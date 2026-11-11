"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Build one generated set from the gated families and write it to the Samsung SSD.
  Order of work: gate every requested family on its real puzzle (refuse on failure) -> generate
  tasks in parallel, one seeded RNG per task -> keep a task only if the generator contract holds
  (common.verify_task), its trap dial is exercised (Family.dial_flip_differs) and the leakage check
  is clean -> drop duplicates -> write.
  Layout under <out>/<set>/ mirrors Jack Cole's rebuilt NVARC corpus so it drops into his pipeline:
    tasks/<family>/<task_id>.json         ARC task JSON {"train": [...], "test": [...]}
    tasks/tasks.jsonl.gz                  one row per task: task_id, family, train, test
    nvarc_chat/rows.jsonl.gz              Jack's chat schema: puzzle_name, messages[{role, content}],
                                          digit-line grids, the target pair last; K safe augmented
                                          variations per test pair named <task>-<NNN>
    metadata/provenance.jsonl.gz          family, seed, params, solver version, real id, augmentation
    sft/train.jsonl, sft/val.jsonl        rows for arc2/training/train_sft.py (one test pair each);
                                          val is a held-out slice of whole tasks (in-family check)
    manifest.json, leakage_report.json
  Augmentation reuses arc2/training/augment.ARCAugmenter (array-indexed colour permutation, D4,
  train reorder) with demo dropping off; every emitted grid is checked to keep its colour count.
  Usage:
      python3 -m arc2.synth_hardset.build --name hs_v1 --per-family 3000 --seed 1
SRP/DRY check: Pass - generation, gating and leakage live in their own modules; prompt text comes
  from arc2/training/augment.format_puzzle_qwen's grid format; augmentation is the shared one.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .common import verify_task
from .families import ENABLED
from .gate import gate_all
from .leakage import EvalIndex, canonical_hash

SSD = Path("/Volumes/Samsung 9100 SSD")
DEFAULT_OUT = SSD / "kaggle" / "arc2-synth"
CREATED_BY = "Claude Opus 5.5 Medium"

_INDEX: EvalIndex | None = None


def _init_worker():
    global _INDEX
    _INDEX = EvalIndex()


def _one(job: tuple[str, int, int, int]) -> dict:
    """Generate and screen one task. Returns {'ok': task record} or {'reject': reason}."""
    fam_name, set_seed, fam_idx, i = job
    fam = ENABLED[fam_name]
    rng = np.random.default_rng(np.random.SeedSequence([set_seed, fam_idx, i]))
    params = fam.sample_params(rng)
    try:
        task = fam.generate(rng, params)
    except RuntimeError:
        return {"reject": "generate_failed"}
    if verify_task(task, fam.solve):
        return {"reject": "contract"}
    if not fam.dial_flip_differs(task, params):
        return {"reject": "dial_not_shown"}
    hits = _INDEX.check(task)
    if hits:
        return {"reject": "leak_" + hits[0][0], "leak": [list(h) for h in hits]}
    task_id = f"{fam_name}-s{set_seed}-{i:06d}"
    return {"ok": {"task_id": task_id, "family": fam_name, "index": i, "params": params,
                   "train": task["train"], "test": task["test"]}}


def _grid_text(g) -> str:
    return "\n".join("".join(str(int(v)) for v in row) for row in g)


def chat_rows(rec: dict, variants: int, seed: int):
    """Jack's row shape. Variation 000 is the task as generated; the rest are safe augmentations."""
    from arc2.training.augment import ARCAugmenter
    aug = ARCAugmenter(seed=seed, p_drop_demo=0.0)
    for t_idx, target in enumerate(rec["test"]):
        base = {"train": rec["train"], "test": [target]}
        for v in range(variants):
            puzzle = base if v == 0 else aug.augment(base)
            if _colour_counts(base) != _colour_counts(puzzle):
                raise AssertionError("augmentation changed a grid's colour count (not a true permutation)")
            msgs = []
            for p in puzzle["train"] + puzzle["test"]:
                msgs.append({"role": "user", "content": _grid_text(p["input"])})
                msgs.append({"role": "assistant", "content": _grid_text(p["output"])})
            yield {"puzzle_name": f"{rec['task_id']}_t{t_idx}-{v:03d}", "messages": msgs}


def _colour_counts(puzzle) -> list[int]:
    """Number of distinct colours in each grid, as a sorted list; a true permutation keeps it."""
    return sorted(len({v for row in p[side] for v in row})
                  for p in puzzle["train"] + puzzle["test"] for side in ("input", "output"))


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage:")[0])
    ap.add_argument("--name", required=True, help="set name, e.g. hs_v1")
    ap.add_argument("--families", default="all", help="comma list or 'all' (enabled families only)")
    ap.add_argument("--per-family", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variants", type=int, default=8, help="chat rows per test pair (1 = no augmentation)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    out_root = Path(args.out)
    if str(out_root).startswith(str(SSD)) and not SSD.is_dir():
        print(f"STOP: the Samsung SSD is not mounted at {SSD}; nothing written.", file=sys.stderr)
        return 2
    if not str(out_root.resolve()).startswith(str(SSD)):
        print(f"STOP: generated sets go on the Samsung SSD ({SSD}), not {out_root}.", file=sys.stderr)
        return 2
    names = list(ENABLED) if args.families == "all" else args.families.split(",")
    unknown = [n for n in names if n not in ENABLED]
    if unknown:
        print(f"STOP: not enabled (no gated solver): {unknown}", file=sys.stderr)
        return 2

    gates = gate_all(names)
    failed = [n for n, g in gates.items() if not g["passed"]]
    if failed:
        print(f"STOP: gate failed for {failed}; see python3 -m arc2.synth_hardset.gate", file=sys.stderr)
        return 3

    set_dir = out_root / args.name
    if set_dir.exists():
        print(f"STOP: {set_dir} exists; pick a new --name", file=sys.stderr)
        return 2
    t0 = time.time()
    jobs = [(n, args.seed, names.index(n), i) for n in names for i in range(args.per_family)]
    kept, rejects, leaks = [], {n: Counter() for n in names}, []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for job, res in zip(jobs, pool.imap(_one, jobs, chunksize=8)):
            if "ok" in res:
                kept.append(res["ok"])
            else:
                rejects[job[0]][res["reject"]] += 1
                if "leak" in res:
                    leaks.append({"family": job[0], "index": job[3], "hits": res["leak"]})

    # duplicates: same canonical test input within the set
    seen, unique = set(), []
    for rec in kept:
        key = tuple(canonical_hash(p["input"]) for p in rec["test"])
        if key in seen:
            rejects[rec["family"]]["duplicate"] += 1
            continue
        seen.add(key)
        unique.append(rec)

    rng = np.random.default_rng(args.seed)
    val_ids = {r["task_id"] for r in unique if rng.random() < args.val_frac}

    (set_dir / "tasks").mkdir(parents=True)
    for d in ("nvarc_chat", "metadata", "sft"):
        (set_dir / d).mkdir()
    counts = Counter()
    with gzip.open(set_dir / "tasks" / "tasks.jsonl.gz", "wt") as ft, \
            gzip.open(set_dir / "nvarc_chat" / "rows.jsonl.gz", "wt") as fc, \
            gzip.open(set_dir / "metadata" / "provenance.jsonl.gz", "wt") as fp, \
            open(set_dir / "sft" / "train.jsonl", "w") as fs_tr, open(set_dir / "sft" / "val.jsonl", "w") as fs_va:
        for rec in unique:
            fam = ENABLED[rec["family"]]
            fdir = set_dir / "tasks" / rec["family"]
            fdir.mkdir(exist_ok=True)
            task = {"train": rec["train"], "test": rec["test"]}
            (fdir / f"{rec['task_id']}.json").write_text(json.dumps(task))
            ft.write(json.dumps({"task_id": rec["task_id"], "family": rec["family"], **task}) + "\n")
            is_val = rec["task_id"] in val_ids
            fp.write(json.dumps({"task_id": rec["task_id"], "family": rec["family"], "seed": [args.seed, names.index(rec["family"]), rec["index"]],
                                 "params": rec["params"], "solver_version": fam.version, "modelled_on": fam.real_id,
                                 "split": "val" if is_val else "train",
                                 "augmentation": {"augmenter": "arc2.training.augment.ARCAugmenter", "p_drop_demo": 0.0,
                                                  "variants": args.variants, "seed": rec["index"]}}) + "\n")
            for t_idx, target in enumerate(rec["test"]):
                (fs_va if is_val else fs_tr).write(json.dumps(
                    {"key": f"{rec['task_id']}_t{t_idx}", "train": rec["train"], "test": [target]}) + "\n")
            if not is_val:
                for row in chat_rows(rec, args.variants, rec["index"]):
                    fc.write(json.dumps(row) + "\n")
                    counts["chat_rows"] += 1
            counts[rec["family"]] += 1
            counts["val" if is_val else "train"] += 1

    manifest = {
        "set": args.name, "created_by": CREATED_BY, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(), "seed": args.seed, "per_family_requested": args.per_family,
        "families": {n: {"modelled_on": ENABLED[n].real_id, "solver_version": ENABLED[n].version,
                         "notes": ENABLED[n].notes, "kept": counts[n], "rejected": dict(rejects[n])} for n in names},
        "gates": gates, "chat_variants_per_test_pair": args.variants, "chat_rows": counts["chat_rows"],
        "tasks_train": counts["train"], "tasks_val": counts["val"],
        "leakage": {"eval_tasks_indexed": 120, "tests": ["exact_grid (D4 + colour relabel)", "near_grid (drawn-cell IoU >= 0.9, >= 8 drawn cells, any D4 view)", "task_shape"],
                    "rejected": sum(1 for _ in leaks)},
        "never_train_on": "all 120 public-eval tasks, including the 18 hard-set puzzles and Jack's 4 atlas extras",
        "seconds": round(time.time() - t0, 1),
    }
    (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (set_dir / "leakage_report.json").write_text(json.dumps({"rejected": leaks}, indent=2))
    print(json.dumps({k: manifest[k] for k in ("set", "tasks_train", "tasks_val", "chat_rows", "seconds")}))
    for n in names:
        print(f"  {n:14s} kept {counts[n]:6d}  rejected {dict(rejects[n])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
