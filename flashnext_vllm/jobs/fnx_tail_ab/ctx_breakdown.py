"""Where one eval60 arm's right outputs come from, against another (31-Oct: v2 nosg at a 98,304 vs 122,880 context).

For each run dir (an fnx_acc acc_* folder with client/records.jsonl, client/submission.json, targets.json and
summary.json): slot 1 right, right only in slot 2, first-pass right, chained inputs (chain_step >= 1) with their
thinking budgets, tail tries, first-pass outputs by total tokens, and the outputs right in one run only. --out writes
the table and every record trimmed to its counts (no grids) as JSON.

  python -I ctx_breakdown.py --solutions arc-agi-2_evaluation_solutions.json RUN_A_DIR RUN_B_DIR [--out f.json]
"""
import argparse
import glob
import json
import os


def grid(r):
    return r.get("grid") if r.get("grid") is not None else r.get("raw_grid")


def run_stats(d, sol):
    recs = [json.loads(line) for line in open(os.path.join(d, "client", "records.jsonl"))]
    sub = json.load(open(os.path.join(d, "client", "submission.json")))
    targets = json.load(open(os.path.join(d, "targets.json")))
    sm = json.load(open(os.path.join(d, "summary.json")))
    right = lambda r: grid(r) == sol[r["task"]][r["test_index"]]  # noqa: E731
    slots, per_task = {}, {}
    for t, i in targets:
        e = sub[t][i] if t in sub and i < len(sub[t]) else {}
        r1, r2 = e.get("attempt_1") == sol[t][i], e.get("attempt_2") == sol[t][i]
        slots[f"{t}:{i}"] = [r1, r2]
        per_task.setdefault(t, []).append(r1 or r2)
    first = [r for r in recs if r["attempt"] == 1 and not r.get("tail")]
    chained = [r for r in first if (r.get("chain_step") or 0) >= 1]
    tail = [r for r in recs if r.get("tail")]
    tot = lambda r: (r.get("usage") or {}).get("total_tokens", 0)  # noqa: E731
    bins = {}
    for r in first:
        b = f"{min(tot(r) // 20000 * 20, 100)}k+"
        n, k = bins.get(b, (0, 0))
        bins[b] = (n + 1, k + right(r))
    budget = lambda r: (r.get("adaptive") or {}).get("thinking_budget")  # noqa: E731
    w, st = sm.get("whole_run", {}), sm.get("steady", {})
    table = {
        "max_model_len": sm.get("max_model_len"), "lanes": sm.get("lanes"),
        "score": round(100 * sum(sum(v) / len(v) for v in per_task.values()) / len(per_task), 2),
        "right_after_2": sum(a or b for a, b in slots.values()), "slot1_right": sum(a for a, _ in slots.values()),
        "right_only_slot2": sum(b and not a for a, b in slots.values()),
        "first_pass": [len(first), sum(map(right, first))],
        "chained": [len(chained), sum(map(right, chained))],
        "chained_budgets_k": sorted((budget(r) or 0) // 1000 for r in chained),
        "first_pass_budget_median_k": sorted((budget(r) or 0) // 1000 for r in first)[len(first) // 2] if first else None,
        "tail_tries": [len(tail), sum(map(right, tail))],
        "first_pass_by_total_tokens": {k: list(v) for k, v in sorted(bins.items(), key=lambda kv: int(kv[0][:-2]))},
        "past_98k": [sum(tot(r) > 98304 for r in recs), sum(right(r) for r in recs if tot(r) > 98304)],
        "whole_tok_s": w.get("gen_tok_s"), "steady_tok_s": st.get("gen_tok_s"), "preemptions": w.get("preemptions"),
    }
    keep = ("task", "test_index", "attempt", "tail", "tail_try", "chain_step", "finish", "resumed", "forced")
    trimmed = [{**{k: r.get(k) for k in keep}, "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (r.get("usage") or {}).get("completion_tokens"), "thinking_budget": budget(r),
                "past_soft_cap": (r.get("adaptive") or {}).get("past_soft_cap"), "right": right(r)} for r in recs]
    return table, slots, trimmed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--out")
    ap.add_argument("runs", nargs=2, help="two acc_* dirs (or their parents, holding one acc_* each)")
    args = ap.parse_args()
    sol = json.load(open(args.solutions))
    dirs = [d if os.path.exists(os.path.join(d, "summary.json")) else glob.glob(os.path.join(d, "acc_*"))[0]
            for d in args.runs]
    (ta, sa, ra), (tb, sb, rb) = (run_stats(d, sol) for d in dirs)
    only = lambda x, y: sorted(k for k in x if any(x[k]) and not any(y.get(k, [])))  # noqa: E731
    out = {"runs": [os.path.basename(os.path.dirname(d.rstrip("/\\"))) or d for d in dirs], "table": [ta, tb],
           "right_only_in_a": only(sa, sb), "right_only_in_b": only(sb, sa), "records": [ra, rb]}
    for k in ta:
        print(f"{k:28} {json.dumps(ta[k]):>40}  {json.dumps(tb[k])}")
    print("right only in A:", out["right_only_in_a"])
    print("right only in B:", out["right_only_in_b"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
