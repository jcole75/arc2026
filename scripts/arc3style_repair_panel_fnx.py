#!/usr/bin/env python3
"""Build the Flash-Next repair panel (2026-10-25) from a timed FN eval run saved with --save-traces (sph-resume).

Every answered-but-wrong attempt_1 plus a seeded sample of answered-right ones. Each entry gets a first-turn trace in
arc3style_repair's format ({messages, reasoning, content}):
  - first-pass answers: the saved a1 trace as is;
  - answers produced by a continue-capped resume: the saved a1 trace holds the capped first pass only (the resume's
    own text is not saved), so the history is that reasoning plus the final answer grid as the reply.
Panel selection reads the run's attempt_1 correctness (host side, before any repair generation); the repair client
never sees solutions.
Usage: arc3style_repair_panel_fnx.py RUN_DIRECT_DIR OUT_DIR [--right 20] [--seed 20261025]
"""
import argparse
import gzip
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--right", type=int, default=20); ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--solutions", default=str(HERE.parent / "data/arc-agi-2_evaluation_solutions.json"))
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = json.load(open(a.solutions))
    sub = json.load(open(run / "submission.json"))
    recs = [json.loads(l) for l in open(run / "records.jsonl") if l.strip()]
    resumed = {(r["task"], r["test_index"]) for r in recs if r.get("resumed")}
    traces, wrong, right = {}, [], []
    for t, outs in sub.items():
        for j, o in enumerate(outs):
            a1 = o.get("attempt_1")
            if not a1 or a1 == [[0]]:
                continue
            p = run / "traces" / f"{t}_{j}_a1.json.gz"
            if not p.exists():
                continue
            tr = json.load(gzip.open(p, "rt"))
            kind = "resumed" if (t, j) in resumed else "first_pass"
            if kind == "resumed" or not (tr.get("content") or "").strip():
                tr = dict(tr, content=json.dumps(a1), reconstructed="resume: capped first-pass reasoning + final answer grid")
            traces[f"{t}_{j}"] = dict(tr, kind=kind)
            (right if a1 == S[t][j] else wrong).append([t, j])
    rng = random.Random(a.seed)
    right_s = rng.sample(sorted(right), min(a.right, len(right)))
    panel = sorted(wrong) + right_s
    keep = {f"{t}_{j}" for t, j in panel}
    with gzip.open(out / "repair_traces.json.gz", "wt") as fh:
        json.dump({k: v for k, v in traces.items() if k in keep}, fh)
    json.dump(panel, open(out / "repair_panel.json", "w"))
    sel = {"source": str(run), "wrong_first_answer": sorted(wrong), "right_first_answer_sample": right_s,
           "kinds": {k: traces[k]["kind"] for k in sorted(keep)},
           "rule": f"answered attempt_1 with a saved a1 trace; all wrong, {len(right_s)} of {len(right)} right (random.Random({a.seed}))"}
    json.dump(sel, open(out / "panel_selection.json", "w"), indent=1)
    n_res = sum(1 for k in keep if traces[k]["kind"] == "resumed")
    print(f"panel {len(panel)}: wrong {len(wrong)}, right sample {len(right_s)} of {len(right)}; resumed-history entries {n_res}")


if __name__ == "__main__":
    main()
