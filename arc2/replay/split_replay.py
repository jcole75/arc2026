"""
Author: Claude Opus 5.5 Medium
Date: 16-October-2026
PURPOSE: Offline replay (no GPU) of three ways to share Kaggle's four L4 cards between NVARC and Qwen3.8-27B's
  program-writing pass, scored on the ARC-AGI-2 public evaluation set, to decide what the next dress rehearsal on
  Ronen's account should be (16-Oct result in arc2/IMPROVEMENT_LOG.md: NVARC stays first; the program pass beat
  direct thinking per hour, so it is Qwen's tail).
    sequential   NVARC on four cards over every task, then the program pass on four cards, in the hours left, on
                 the tasks NVARC left blank or unsure, in the driver's order (blank first, least sure, smaller) -
                 what build_hybrid.py --plan nvarc_first --tail synth builds - and smallest first;
    split        NVARC on two cards over the smallest tasks for the whole clock while the program pass runs on the
                 other two: "complement" gives the program pass NVARC's leftover (larger) tasks first and then the
                 rest; "all" gives it every task smallest first, as the rehearsal ran.
  Inputs: NVARC's saved candidate pools (the April run's /kaggle/inference_outputs pickles, made on the 2025 version
  of the set: they cover 113 of the 120 public tasks, and 4 of those 113 gained test outputs in the 2026 version, so
  the 7 missing and the 4 changed are dropped from every scenario and all are scored on the same 109), the
  rehearsal's per-task program records (hybrid/output-arc2-qwen-rehearsal-v1/synth/tasks/*.json: answers, labels,
  verified, tokens of its one 30k-capped attempt), the rehearsal's direct-thinking answers (qwen/qwen_answers.json,
  one sample on 37 leftover tasks, labelled natural or forced; tokens from qwen/votes), and the public challenges and
  solutions. Overlap figures say how many of each Qwen phase's right tasks NVARC already gets right.
  How time becomes a budget. Everything is put at "hidden-set parity": the hidden run is 240 tasks in an 11.4 h
  clock, so the 120 public tasks get the per-task share of it (half its card-hours). The program pass's budget is
  tokens: hours x tokens a second / 2, a task counted as reached when the tokens of the tasks before it plus its own
  fit (tasks the rehearsal never tried cost the 30k cap and score nothing). NVARC's two-card share is checked with
  a time model fitted to Kaggle L4 runs: t = a + b x cells card-seconds, a and b solved from the 13-Oct commit run's
  eight smallest tasks (mean 209 s at 770 cells) and v4's longest submit-to-score time (10 h 23 m on four cards for
  240 tasks, an upper bound since it includes queue); a flat time per task is the worst case and is reported too.
  Merge: hybrid_driver.merge(), the notebook's own rule (a verified program takes attempt 1 with NVARC's top kept;
  a partial may take an unsure NVARC's second slot). Scoring: hybrid_driver.kaggle_points().
  Output: a printed table and <out>/split_replay.json.
  Dependencies: numpy; arc2/kaggle_kernel_hybrid2/hybrid_driver.py (imported with its env pointed at the inputs).
SRP/DRY check: Pass - reading the pools, ranking, merging and scoring are hybrid_driver.py's own functions; this file
  only chooses task subsets and budgets. nvarc_guard_replay.py replays NVARC's ranking alone, with no Qwen half.
Usage: python3 split_replay.py [--pool DIR] [--program-out DIR] [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

SSD = Path("/Volumes/Samsung 9100 SSD/kaggle")
COMP = SSD / "arc-prize-2026-arc-agi-2"
HERE = Path(__file__).resolve().parent
DRIVER_DIR = HERE.parent / "kaggle_kernel_hybrid2"

# Measured inputs (16-Oct rehearsal; 13-Oct commit run; 11-Oct status doc). Each is what the replay rests on.
PROG_TOK_S_4 = 3021707 / (3.28 * 3600)   # program pass, four cards, 16 lanes: tokens a second over its whole phase
HIDDEN_CLOCK_H = 11.4                    # the notebook's hard stop
HIDDEN_TASKS, PUBLIC_TASKS = 240, 120
NVARC_V4_H = 10.38                       # v4's longest submit-to-score time, four cards, 240 tasks (upper bound)
NVARC_SMALL = (770.0, 209.0)             # mean cells, mean card-seconds: the eight smallest tasks on L4 (13-Oct)
VLLM_LOAD_H = 0.15                       # weights + graphs once installed (the install runs on the CPU earlier)
MERGE_SLOT_H = 0.1
UNTRIED_COST = 30000                     # a task the rehearsal never reached: the cap, and no answer

# Two-card Qwen (TP2) from the rehearsal's own memory log: per card, 7.23 GiB of FP8 weights, 10.43 GiB of KV pool and
# 2.58 GiB of everything else at 0.90 of a 22.49 GiB L4; a program-pass lane used 0.41 GiB a card at TP4 (median
# of 1,123 log windows), so 0.82 at TP2. Tokens a second scale with lanes; per-lane step speed at TP2 against TP4 is
# not measured (more weight reads a card, less all-reduce), so it is a range.
L4_BUDGET = 22.49 * 0.90
OTHER, LANE_TP2 = 2.58, 0.82
WEIGHTS_TP2 = {"fp8": 2 * 7.23, "w4a16": 19.4 / 1.0737 / 2}   # the GPTQ W4A16 checkpoint is 19.4 GB
STEP_RATIO = (0.8, 1.3)


def tp2_rates():
    out = {}
    for w, gib in WEIGHTS_TP2.items():
        kv = L4_BUDGET - gib - OTHER
        lanes = max(0.0, kv / LANE_TP2)
        base = PROG_TOK_S_4 * min(16.0, lanes) / 16.0
        out[w] = {"weights_gib_card": round(gib, 2), "kv_gib_card": round(kv, 2), "lanes": round(lanes, 1),
                  "tok_s": [round(base * r) for r in STEP_RATIO]}
    return out


def load_driver(data_dir: Path, pool: Path):
    # hybrid_driver reads its inputs from the environment at import: point it at the public set (a placeholder test
    # file of training tasks makes it a commit-run, so CH = the evaluation challenges and SOL = their solutions).
    work = Path(tempfile.mkdtemp(prefix="split-replay-"))
    os.environ.update(ARC_DATA_DIR=str(data_dir), ARC2_WORK=str(work), ARC2_NVARC_OUT=str(pool))
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    sys.path.insert(0, str(DRIVER_DIR))
    sys.path.insert(0, str(HERE.parent))     # the driver imports synth/ (copied beside it on Kaggle; arc2/synth here)
    import hybrid_driver as hd  # noqa: E402
    assert hd.SOL is not None and len(hd.CH) == PUBLIC_TASKS, "expected the 120 public tasks in commit mode"
    return hd


def nvarc_time_model(hd, ids):
    """t = a + b * cells (card-seconds), solved so the eight smallest tasks' mean holds and the whole hidden set takes
    NVARC_V4_H on four cards. The public set stands in for the hidden one's size mix (doubled)."""
    cells = [hd.task_cells(hd.CH[t]) for t in hd.CH]
    total_public_s = NVARC_V4_H * 4 * 3600 / 2
    c0, t0 = NVARC_SMALL
    b = (total_public_s - len(cells) * t0) / (sum(cells) - len(cells) * c0)
    a = t0 - b * c0
    return a, b


def program_reached(order, prog, budget):
    """Tasks of `order` the program pass reaches within `budget` tokens (its per-task cost is the rehearsal's)."""
    used, got = 0, {}
    for t in order:
        cost = prog[t]["tokens"] if t in prog else UNTRIED_COST
        if used + cost > budget:
            break
        used += cost
        if t in prog:
            got[t] = prog[t]
    return got, used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(COMP / "replay/april/_kaggle_inference_outputs"))
    ap.add_argument("--program-out", default=str(COMP / "hybrid/output-arc2-qwen-rehearsal-v1"))
    ap.add_argument("--data", default=str(SSD / "arc2"))
    ap.add_argument("--out", default=str(COMP / "replay"))
    ap.add_argument("--pool-solutions", default=str(COMP / "replay/april/_kaggle_input/arc-prize-2025/"
                                                         "arc-agi_evaluation_solutions.json"),
                    help="the solutions of the set version the pool was made on; tasks that changed are dropped")
    a = ap.parse_args()
    hd = load_driver(Path(a.data), Path(a.pool))
    nv_all = hd.read_nvarc()
    old = json.loads(Path(a.pool_solutions).read_text())
    # The pool covers 113 tasks; drop those whose test outputs changed since the pool was made (NVARC never saw them).
    ids = sorted(t for t in {t for t, _ in nv_all} if old.get(t) == hd.SOL[t])
    nv_all = {k: v for k, v in nv_all.items() if k[0] in ids}
    by_size = sorted(ids, key=lambda k: (hd.task_cells(hd.CH[k]), k))
    prog = {p.stem: json.loads(p.read_text()) for p in (Path(a.program_out) / "synth" / "tasks").glob("*.json")}
    prog = {t: st for t, st in prog.items() if t in ids}
    scale = len(ids) / PUBLIC_TASKS                            # budgets shrink with the dropped tasks
    pts = lambda nv, q: round(hd.kaggle_points(hd.merge(nv, q)[0], hd.SOL, ids), 2)  # noqa: E731
    nv_of = lambda keep: {k: v for k, v in nv_all.items() if k[0] in keep}  # noqa: E731

    # Direct thinking's answers from the same rehearsal, shaped as merge() wants them, with their tokens.
    qd = Path(a.program_out) / "qwen"
    direct = {t: st for t, st in json.loads((qd / "qwen_answers.json").read_text()).items() if t in ids}
    for t, st in direct.items():
        f = qd / "votes" / f"{t}.jsonl"
        st["tokens"] = sum(int(json.loads(l).get("tokens") or 0) for l in f.read_text().splitlines() if l.strip()) \
            if f.exists() else 0

    res = {"tasks": len(ids), "program_tok_s_4cards": round(PROG_TOK_S_4), "rows": []}
    nv_only = pts(nv_all, {})
    res["nvarc_only"] = nv_only
    task_pts = lambda sub_, t: sum(1 for i, tr in enumerate(hd.SOL[t])  # noqa: E731
                                   if tr in (sub_[t][i]["attempt_1"], sub_[t][i]["attempt_2"])) / len(hd.SOL[t])
    s_nv = hd.merge(nv_all, {})[0]
    for name, q in (("program", prog), ("direct", direct)):
        s_q = hd.merge({}, q)[0]
        right = [t for t in q if task_pts(s_q, t) > 0]
        res[name] = {"tasks": len(q), "tokens": sum(s.get("tokens", 0) for s in q.values()),
                     "alone_points": pts({}, q), "right_tasks": len(right),
                     "right_tasks_nvarc_also_right": sum(1 for t in right if task_pts(s_nv, t) > 0),
                     "with_nvarc_points": pts(nv_all, q), "gain_over_nvarc": round(pts(nv_all, q) - nv_only, 2)}
        res[name]["gain_per_million_tokens"] = round(res[name]["gain_over_nvarc"] / max(1, res[name]["tokens"]) * 1e6, 2)
    res["ceiling_all_three"] = pts(nv_all, {**prog, **{t: s for t, s in direct.items() if not prog.get(t, {}).get("verified")}})
    prog_only = res["program"]["alone_points"]

    # 1. Sequential: NVARC on four cards over everything, then the tail on blank or unsure tasks in the hours left.
    def weak(t):
        outs = [nv_all.get((t, i)) for i in range(len(hd.CH[t]["test"]))]
        blank = any(o is None or len(o["ranked"]) < 2 for o in outs)
        share = min((o["share"] for o in outs if o), default=0.0)
        return (not blank, share >= hd.SHARE_RULE, share, hd.task_cells(hd.CH[t]))
    tail_order = [t for t in sorted(ids, key=weak) if weak(t)[0] is False or weak(t)[1] is False]
    res["tail_candidates"] = len(tail_order)
    # The driver's order (blank first, least sure, then size) against the same weak tasks smallest first, which reaches
    # more tasks with the same tokens but may miss large ones only Qwen solves.
    tail_small = sorted(tail_order, key=lambda k: (hd.task_cells(hd.CH[k]), k))
    for (order_name, order), left_h in [(o, h) for o in (("driver", tail_order), ("smallest", tail_small))
                                        for h in (1.0, 2.0, 3.0)]:
        budget = (left_h - VLLM_LOAD_H) * 3600 * PROG_TOK_S_4 * (PUBLIC_TASKS / HIDDEN_TASKS) * scale
        got, used = program_reached(order, prog, budget)
        res["rows"].append({"shape": f"sequential ({order_name} order)", "qwen": "fp8, 4 cards", "hours_left_hidden": left_h,
                            "budget_tok": int(budget), "program_tasks": len(got),
                            "verified": sum(1 for s in got.values() if s.get("verified")),
                            "points": pts(nv_all, got), "gain": round(pts(nv_all, got) - nv_only, 2)})

    # 2. Split: NVARC on two cards over the smallest fraction f; the program pass on the other two cards.
    a_s, b_s = nvarc_time_model(hd, ids)
    two_card_s = 2 * (HIDDEN_CLOCK_H - MERGE_SLOT_H) * 3600 * (PUBLIC_TASKS / HIDDEN_TASKS) * scale
    t_task = {t: a_s + b_s * hd.task_cells(hd.CH[t]) for t in ids}
    total_s = sum(t_task.values())
    res["nvarc_time_model"] = {"a_s": round(a_s, 1), "b_s_per_cell": round(b_s, 4),
                               "four_card_total_card_h": round(total_s / 3600, 1),
                               "two_card_available_card_h": round(two_card_s / 3600, 1)}
    rates = tp2_rates()
    res["tp2"] = rates
    for f in (0.5, 0.6, 0.7, 0.8):
        k = round(f * len(ids))
        small = set(by_size[:k])
        need_model = sum(t_task[t] for t in small)
        need_flat = total_s * k / len(ids)
        fits = "yes" if need_flat <= two_card_s else ("model only" if need_model <= two_card_s else "no")
        nv = nv_of(small)
        for w, r in rates.items():
            for tok_s in r["tok_s"]:
                budget = (HIDDEN_CLOCK_H - VLLM_LOAD_H - MERGE_SLOT_H) * 3600 * tok_s * (PUBLIC_TASKS / HIDDEN_TASKS) * scale
                for variant, order in (("complement", [t for t in by_size if t not in small] + by_size[:k]),
                                       ("all", by_size)):
                    got, used = program_reached(order, prog, budget)
                    res["rows"].append({"shape": f"split {variant}", "qwen": f"{w}, 2 cards", "nvarc_frac": f,
                                        "nvarc_tasks": k, "nvarc_fits_2_cards": fits,
                                        "nvarc_card_h_model": round(need_model / 3600, 1),
                                        "tok_s": tok_s, "budget_tok": int(budget), "program_tasks": len(got),
                                        "verified": sum(1 for s in got.values() if s.get("verified")),
                                        "nvarc_points": pts(nv, {}), "points": pts(nv, got),
                                        "gain": round(pts(nv, got) - nv_only, 2)})
    out = Path(a.out) / "split_replay.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"tasks {res['tasks']} | NVARC alone {nv_only} | tail candidates {res['tail_candidates']} | "
          f"NVARC + both Qwen phases {res['ceiling_all_three']}")
    print("program pass:", json.dumps(res["program"]))
    print("direct thinking:", json.dumps(res["direct"]))
    print("NVARC time model:", res["nvarc_time_model"])
    print("two-card Qwen:", json.dumps(rates))
    for r in res["rows"]:
        print(json.dumps(r))
    print("wrote", out)


if __name__ == "__main__":
    main()
