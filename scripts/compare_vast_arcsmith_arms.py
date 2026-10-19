#!/usr/bin/env python3
"""Paired per-task comparison of two pulled ARCsmith arms (vast.ai context A/B).

For each arm: exact top-2 outputs, task-macro, tasks that never replaced the solver stub, per-task seconds
(from the runner log), compactions and assistant turns (OpenCode DB), output tokens, vLLM prefix-cache hit
rate and busy generation throughput. Then a per-task table of the tasks where the arms differ.

Usage: compare_vast_arcsmith_arms.py <arm_dir_a> <arm_dir_b> [--solutions path]
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_vast_arcsmith_arm import SOLS, opencode_stats, score, vllm_stats  # noqa: E402


def load_arm(run, sols):
    sub = json.load(open(run / "submission.json"))
    log = (run / "runner.log").read_text(errors="ignore")
    rows = {}
    for m in re.finditer(r"^([0-9a-f]{8}) tests=(\d+) rows=(\d+) seconds=([0-9.]+)(?: error=(.*))?$", log, re.M):
        rows[m.group(1)] = {"sec": float(m.group(4)), "err": m.group(5) or ""}
    oc = opencode_stats(run / "scratch")
    per = {}
    for t in sols:
        hits = [int(sol in (a.get("attempt_1"), a.get("attempt_2")))
                for j, sol in enumerate(sols[t]) for a in [sub.get(t, [{}] * 9)[j] if j < len(sub.get(t, [])) else {}]]
        o = oc.get(t, {})
        per[t] = {"hits": sum(hits), "sec": rows.get(t, {}).get("sec"),
                  "stub": "NotImplementedError" in rows.get(t, {}).get("err", ""),
                  "compactions": o.get("compaction_msgs"), "turns": o.get("assistant_msgs"),
                  "out_tok": (o.get("tokens") or {}).get("output"), "in_tok": (o.get("tokens") or {}).get("input")}
    s = score(sub, sols)
    secs = [v["sec"] for v in per.values() if v["sec"]]
    return {"score": s, "per": per, "vllm": vllm_stats(run / "vllm_server.log"),
            "stub_tasks": sum(v["stub"] for v in per.values()), "tasks_logged": len(rows),
            "median_task_s": round(statistics.median(secs)) if secs else None,
            "compactions": sum(v["compactions"] or 0 for v in per.values()),
            "turns": sum(v["turns"] or 0 for v in per.values()),
            "out_tok": sum(v["out_tok"] or 0 for v in per.values()),
            "in_tok": sum(v["in_tok"] or 0 for v in per.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--solutions", default=str(SOLS))
    args = ap.parse_args()
    sols = json.load(open(args.solutions))
    A, B = load_arm(Path(args.a), sols), load_arm(Path(args.b), sols)
    names = (Path(args.a).name, Path(args.b).name)
    print(f"{'metric':22s} {names[0]:>16s} {names[1]:>16s}")
    for k, f in [("top2 outputs /50", lambda x: x["score"]["top2"]), ("top1 outputs /50", lambda x: x["score"]["top1"]),
                 ("task-macro /30", lambda x: x["score"]["task_macro"]), ("tasks logged", lambda x: x["tasks_logged"]),
                 ("stub (no solver)", lambda x: x["stub_tasks"]), ("median task s", lambda x: x["median_task_s"]),
                 ("compactions", lambda x: x["compactions"]), ("assistant turns", lambda x: x["turns"]),
                 ("output tokens", lambda x: x["out_tok"]), ("input tokens", lambda x: x["in_tok"]),
                 ("prefix hit %", lambda x: x["vllm"].get("prefix_hit_rate_final")),
                 ("gen tok/s busy", lambda x: x["vllm"].get("gen_tps_mean_busy"))]:
        print(f"{k:22s} {str(f(A)):>16s} {str(f(B)):>16s}")
    print("\nper-task differences (hits a/b, seconds a/b, compactions a/b, turns a/b):")
    for t in sorted(sols):
        a, b = A["per"][t], B["per"][t]
        if a["hits"] != b["hits"] or a["stub"] != b["stub"]:
            print(f"  {t} outs={len(sols[t])} hits {a['hits']}/{b['hits']}  s {a['sec']}/{b['sec']}  "
                  f"comp {a['compactions']}/{b['compactions']}  turns {a['turns']}/{b['turns']}  stub {a['stub']}/{b['stub']}")
    both = [t for t in sols if A["per"][t]["hits"] and B["per"][t]["hits"]]
    print(f"\nsolved in both: {len(both)}  only {names[0]}: {sum(1 for t in sols if A['per'][t]['hits'] and not B['per'][t]['hits'])}"
          f"  only {names[1]}: {sum(1 for t in sols if B['per'][t]['hits'] and not A['per'][t]['hits'])}")


if __name__ == "__main__":
    main()
