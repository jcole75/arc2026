"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Tasks that look like the hidden set but cannot have been memorized: NVIDIA's NVARC synthetic
    puzzles (Kaggle sorokin/nvarc-synthetic-puzzles), which are filed by the ARC-2 practice puzzle each
    was built from and carry about 30 input/output pairs each. `build` turns a few lookalikes of chosen
    practice puzzles into Kaggle-format tasks (as many training pairs as the original puzzle shows, one
    test pair) and keeps up to 20 further pairs as a hidden check. `holdout` then runs every verified
    program of a solver run (runner.py output) on those hidden pairs: how often a program that passes
    every shown example also gets unseen pairs right is the precision that decides whether a verified
    program may displace NVARC's answer.
    Run: python3 -m arc2.synth.lookalikes build --ids-file T --per 3 --out DIR
         python3 -m arc2.synth.lookalikes holdout --run RUN_DIR --set DIR
SRP/DRY check: Pass - data preparation and the holdout check; solving is runner.py.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .runner import atomic_json
from .sandbox import run_transform

NVARC_FULL = Path("/Volumes/Samsung 9100 SSD/kaggle/arc2-refs/nvarc-synthetic-puzzles/extracted/nvarc_full")
PRACTICE = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/data/unpacked")


def _ok(g):
    return (isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) and 1 <= len(r) <= 30 for r in g)
            and len({len(r) for r in g}) == 1)


def build(ids: list, per: int, out: Path, practice: dict, seed: int = 20261012, max_hold: int = 20) -> dict:
    rng = random.Random(seed)
    ch, sol, hold = {}, {}, {}
    for base in ids:
        files = sorted((NVARC_FULL / base).glob("*.json"))
        rng.shuffle(files)
        k = min(5, max(2, len(practice[base]["train"])))
        taken = 0
        for f in files:
            if taken >= per:
                break
            pairs = [p for p in json.loads(f.read_text()) if _ok(p.get("input")) and _ok(p.get("output"))]
            if len(pairs) < k + 1 + 5:
                continue
            tid = f.stem
            ch[tid] = {"train": pairs[:k], "test": [{"input": pairs[k]["input"]}]}
            sol[tid] = [pairs[k]["output"]]
            hold[tid] = pairs[k + 1:k + 1 + max_hold]
            taken += 1
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(ch, out / "challenges.json")
    atomic_json(sol, out / "solutions.json")
    atomic_json(hold, out / "holdout.json")
    (out / "ids.txt").write_text("\n".join(ch) + "\n")
    return {"tasks": len(ch), "bases": len(ids)}


def holdout(run_dir: Path, set_dir: Path, python: str | None = None) -> dict:
    hold = json.loads((set_dir / "holdout.json").read_text())
    sol = json.loads((set_dir / "solutions.json").read_text())
    rows = []
    for f in sorted((run_dir / "tasks").glob("*.json")):
        st = json.loads(f.read_text())
        t = st["task"]
        for a in st.get("attempts", []):
            b = a.get("best")
            if not (a.get("verified") and b and t in hold and hold[t]):
                continue
            res = run_transform(b["code"], [p["input"] for p in hold[t]], python=python)
            outs = res.get("results") or [{} for _ in hold[t]]
            right = sum(1 for p, r in zip(hold[t], outs) if r.get("ok") == p["output"])
            rows.append({"task": t, "attempt": a.get("attempt"), "test_right": b["test_outputs"][0] == sol[t][0],
                         "holdout_right": right, "holdout_n": len(hold[t])})
    n = len(rows)
    summary = {"verified_programs": n,
               "test_right": sum(r["test_right"] for r in rows),
               "all_holdout_right": sum(r["holdout_right"] == r["holdout_n"] for r in rows),
               "mean_holdout_share": round(sum(r["holdout_right"] / r["holdout_n"] for r in rows) / n, 3) if n else None,
               "rows": rows}
    atomic_json(summary, run_dir / "holdout_check.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--ids-file", required=True)
    b.add_argument("--per", type=int, default=3)
    b.add_argument("--out", required=True)
    b.add_argument("--practice", default=str(PRACTICE / "arc-agi_evaluation_challenges.json"))
    h = sp.add_parser("holdout")
    h.add_argument("--run", required=True)
    h.add_argument("--set", required=True)
    h.add_argument("--python")
    a = ap.parse_args()
    if a.cmd == "build":
        ids = Path(a.ids_file).read_text().split()
        print(json.dumps(build(ids, a.per, Path(a.out), json.loads(Path(a.practice).read_text()))))
    else:
        s = holdout(Path(a.run), Path(a.set), a.python)
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}))


if __name__ == "__main__":
    main()
