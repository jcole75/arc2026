#!/usr/bin/env python3
"""Score and profile one pulled ARCsmith arm from the vast.ai context A/B.

Inputs: a run dir (submission.json, records.json, vllm_server.log, scratch/scratch_<task>/.local/share/
opencode/opencode.db) and the holdout30 solutions. Reports exact-output top-1/top-2 (of 50), task-macro
(of 30), per-task hits; compactions per task (assistant messages run by the `compaction` agent, and
session_context_epoch rows); token totals from OpenCode's per-message `tokens` records; vLLM's final
prefix-cache hit rate and mean generation throughput while busy.

Usage: score_vast_arcsmith_arm.py <run_dir> [--solutions path] [--json out]
"""
import argparse
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOLS = ROOT / "dist" / "kaggle-datasets" / "arc2-holdout30-drm-test" / "arc-agi-2_evaluation_holdout30_solutions.json"


def score(sub, sols):
    top1 = top2 = 0
    macro = 0.0
    hits = {}
    for t, rows in sols.items():
        h = []
        for j, sol in enumerate(rows):
            a = sub.get(t, [{}] * len(rows))[j] if j < len(sub.get(t, [])) else {}
            top1 += a.get("attempt_1") == sol
            ok = sol in (a.get("attempt_1"), a.get("attempt_2"))
            top2 += ok
            h.append(int(ok))
        macro += sum(h) / len(rows)
        if any(h):
            hits[t] = h
    return {"top1": top1, "top2": top2, "outputs": sum(len(r) for r in sols.values()),
            "task_macro": round(macro, 2), "hits": hits}


def opencode_stats(scratch):
    per_task = {}
    for db in sorted(scratch.glob("scratch_*/.local/share/opencode/opencode.db")):
        task = db.parents[3].name[len("scratch_"):]
        try:
            c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            msgs = [json.loads(d) for (d,) in c.execute("select data from message")]
            epochs = c.execute("select count(*) from session_context_epoch").fetchone()[0]
        except sqlite3.Error as e:
            per_task[task] = {"error": str(e)}
            continue
        agents = Counter(m.get("agent") for m in msgs if m.get("role") == "assistant")
        tok = defaultdict(int)
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            t = m.get("tokens") or {}
            tok["input"] += t.get("input", 0) or 0
            tok["output"] += t.get("output", 0) or 0
            tok["reasoning"] += t.get("reasoning", 0) or 0
            cache = t.get("cache") or {}
            tok["cache_read"] += cache.get("read", 0) or 0
            tok["cache_write"] += cache.get("write", 0) or 0
        per_task[task] = {"assistant_msgs": sum(agents.values()), "compaction_msgs": agents.get("compaction", 0),
                          "context_epochs": epochs, "agents": dict(agents), "tokens": dict(tok)}
    return per_task


def vllm_stats(log):
    if not log.is_file():
        return {}
    gen, hit = [], None
    for line in log.read_text(errors="ignore").splitlines():
        m = re.search(r"generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs.*Prefix cache hit rate: ([0-9.]+)%", line)
        if m:
            if int(m.group(2)) > 0:
                gen.append(float(m.group(1)))
            hit = float(m.group(3))
    return {"prefix_hit_rate_final": hit, "gen_tps_mean_busy": round(statistics.mean(gen), 1) if gen else None,
            "gen_tps_p90_busy": round(sorted(gen)[int(0.9 * len(gen))], 1) if gen else None, "samples": len(gen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--solutions", default=str(SOLS))
    ap.add_argument("--json")
    args = ap.parse_args()
    run = Path(args.run_dir)
    sols = json.load(open(args.solutions))
    sub = json.load(open(run / "submission.json")) if (run / "submission.json").is_file() else {}
    res = {"arm": run.name, "score": score(sub, sols), "vllm": vllm_stats(run / "vllm_server.log")}
    oc = opencode_stats(run / "scratch")
    done = [v for v in oc.values() if "error" not in v]
    res["opencode"] = {"tasks_with_sessions": len(oc), "compactions_total": sum(v["compaction_msgs"] for v in done),
                       "context_epochs_total": sum(v["context_epochs"] for v in done),
                       "compactions_per_task": round(sum(v["compaction_msgs"] for v in done) / max(1, len(done)), 2),
                       "tokens": {k: sum(v["tokens"].get(k, 0) for v in done) for k in ("input", "output", "reasoning", "cache_read", "cache_write")},
                       "per_task": oc}
    recs = run / "records.json"
    if recs.is_file():
        r = json.load(open(recs))
        rows = r.get("records", r) if isinstance(r, dict) else r
        res["records"] = len(rows)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    out = {k: v for k, v in res.items() if k != "opencode"}
    out["opencode"] = {k: v for k, v in res["opencode"].items() if k != "per_task"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
