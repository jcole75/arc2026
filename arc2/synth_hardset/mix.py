"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Write the training file for one experiment arm: replay rows from the official ARC-AGI-2
  training set (1000 tasks, one row per test pair) plus N rows per chosen family from a generated
  set's sft/train.jsonl. The control arm is replay only, with the same step count, so a family's
  effect is measured against fine-tuning itself and not against the untouched base model. Replay
  tasks that the leakage index flags against the public eval are dropped (12 of the 1000 on 19-Oct,
  listed in each run's mix.json).
  --set may name several generated sets (comma-separated); their train rows are pooled.
  Usage:
      python3 -m arc2.synth_hardset.mix --set hs_v1 --families marble_maze,onion_rooms \
          --per-family 1500 --seed 1 --label mm_or_s1
  Writes <SSD>/kaggle/arc2-synth/runs/<label>/{train.jsonl, val.jsonl, mix.json}.
SRP/DRY check: Pass - leakage via leakage.EvalIndex; row shape is the one ARCSftDataset reads.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .build import DEFAULT_OUT, SSD
from .common import DEFAULT_EVAL_DIR
from .leakage import EvalIndex

DEFAULT_REPLAY = DEFAULT_EVAL_DIR.parent / "training2"


def replay_rows(src: Path, index: EvalIndex) -> tuple[list[dict], list[str]]:
    rows, dropped = [], []
    for p in sorted(src.glob("*.json")):
        task = json.loads(p.read_text())
        if index.check(task):
            dropped.append(p.stem)
            continue
        for ti, t in enumerate(task["test"]):
            if "output" in t:
                rows.append({"key": f"arc2train_{p.stem}_t{ti}", "train": task["train"], "test": [t]})
    return rows, dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="one generated set, or several comma-separated")
    ap.add_argument("--families", default="", help="comma list; empty = control (replay only)")
    ap.add_argument("--per-family", type=int, default=1500)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--replay", default=str(DEFAULT_REPLAY))
    ap.add_argument("--root", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    if not SSD.is_dir():
        print(f"STOP: the Samsung SSD is not mounted at {SSD}")
        return 2
    root = Path(args.root)
    rng = random.Random(args.seed)
    replay, dropped = replay_rows(Path(args.replay), EvalIndex())
    rng.shuffle(replay)
    val, replay = replay[:60], replay[60:]
    synth = []
    fams = [f for f in args.families.split(",") if f]
    if fams:
        pool = [json.loads(l) for name in args.set.split(",") for l in open(root / name / "sft" / "train.jsonl")]
        for f in fams:
            rows = [r for r in pool if r["key"].startswith(f + "-")]
            if len(rows) < args.per_family:
                print(f"STOP: {f} has {len(rows)} rows in {args.set}, asked for {args.per_family}")
                return 2
            synth += rng.sample(rows, args.per_family)
    rows = replay + synth
    rng.shuffle(rows)
    out = root / "runs" / args.label
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "val.jsonl", "w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")
    (out / "mix.json").write_text(json.dumps({
        "label": args.label, "set": args.set, "families": fams, "per_family": args.per_family,
        "seed": args.seed, "replay_rows": len(replay), "synth_rows": len(synth),
        "replay_dropped_for_leakage": dropped, "val_rows": len(val)}, indent=1))
    print(f"{args.label}: {len(replay)} replay + {len(synth)} synth rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
