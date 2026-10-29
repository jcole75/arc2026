#!/usr/bin/env python3
"""Score tonight's eval60 harness arms (28-Oct) from their downloads, plus the cross-arm unions.

  python jobs/fnx_tail_ab/score_harness.py NAME=DIR [NAME=DIR ...] [--unions ctrl:rot90,ctrl:ctrl2,...]

DIR is a box download (it holds acc_<arm>/client/records.jsonl and submission.json). Per arm:
  pass@2 outputs and the Kaggle-style task score over the eval60 tasks, attempt-1 outputs, first-pass finish counts,
  mean first-pass completion tokens; with --code-verify records also the program counts (found, train-verified,
  verified right, program vs direct when they disagree, CODE_FIX conversions, chained reuse).
Unions A:B: outputs whose first-pass answer is right in A or B (what a second sample of that kind adds), and the
pass@2 union. Solutions stay on this machine.
"""
import collections
import json
import sys
from pathlib import Path

SOL = Path(r"D:/codex-work/arc2026/data/arc-agi-2_evaluation_solutions.json")
E60 = Path(r"D:/codex-work/arc2-vllm-fnx/jobs/fnx_acc_k340/eval60_task_ids.json")


def load(d):
    d = Path(d)
    client = next(d.glob("acc_*/client"), None) or d
    recs = [json.loads(l) for l in (client / "records.jsonl").read_text().splitlines() if l.strip()]
    sub = json.loads((client / "submission.json").read_text())
    return recs, sub


def first_pass(recs):
    """(task, test_index) -> the first-pass attempt-1 record (not tail, not a follow-up)."""
    out = {}
    for r in recs:
        if r.get("attempt") == 1 and not r.get("tail") and not r.get("second_guess") and "skipped" not in r \
                and isinstance(r.get("test_index"), int):
            out.setdefault((r["task"], r["test_index"]), r)
    return out


def score(name, recs, sub, sol, tasks):
    outs = [(t, j) for t in tasks for j in range(len(sol[t]))]
    right = {k: sol[k[0]][k[1]] in [(sub.get(k[0]) or [{}] * 9)[k[1]].get(a) for a in ("attempt_1", "attempt_2")]
             if k[0] in sub and k[1] < len(sub[k[0]]) else False for k in outs}
    a1 = {k: k[0] in sub and k[1] < len(sub[k[0]]) and sub[k[0]][k[1]].get("attempt_1") == sol[k[0]][k[1]] for k in outs}
    task_score = sum(sum(right[(t, j)] for j in range(len(sol[t]))) / len(sol[t]) for t in tasks)
    fp = first_pass(recs)
    fin = collections.Counter(r.get("finish") for r in fp.values())
    toks = [((r.get("usage") or {}).get("completion_tokens") or 0) for r in fp.values()]
    row = {"arm": name, "pass2": sum(right.values()), "outputs": len(outs), "attempt1": sum(a1.values()),
           "task_score": round(100 * task_score / len(tasks), 2), "first_pass": len(fp), "finish": dict(fin),
           "mean_tokens": round(sum(toks) / max(1, len(toks))),
           "first_right": sum(1 for k, r in fp.items() if k in right and r.get("grid") == sol[k[0]][k[1]])}
    cv = [r for r in recs if isinstance(r.get("code"), dict)]
    if cv:
        def truth(r):
            return sol[r["task"]][r["test_index"]]
        main = [r for r in cv if not r.get("second_guess")]
        found = [r for r in main if r["code"].get("found")]
        ver = [r for r in main if r["code"].get("verified")]
        disagree = [r for r in ver if r.get("code_swapped")]
        fixes = [r for r in recs if r.get("code_fix")]
        row["code"] = {
            "answers_checked": len(main), "program_found": len(found), "train_verified": len(ver),
            "verified_right": sum(r["code"].get("grid") == truth(r) for r in ver),
            "verified_from_prior": sum(r["code"].get("source") == "prior" for r in ver),
            "disagree": len(disagree),
            "disagree_program_right": sum(r["code"].get("grid") == truth(r) for r in disagree),
            "disagree_direct_right": sum(r.get("direct_grid") == truth(r) for r in disagree),
            "unverified_direct_right": sum(r.get("grid") == truth(r) for r in found if not r["code"].get("verified")),
            "code_fix_turns": len(fixes),
            "code_fix_right": sum(r.get("grid") == truth(r) for r in fixes),
            "code_fix_verified": sum(bool((r.get("code") or {}).get("verified")) for r in fixes)}
    return row, right, {k: (fp.get(k) or {}).get("grid") == sol[k[0]][k[1]] for k in outs}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    unions = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--unions=")), "")
    sol = json.loads(SOL.read_text())
    tasks = json.loads(E60.read_text())["task_ids"]
    rows, p2, f1 = [], {}, {}
    for a in args:
        name, d = a.split("=", 1)
        recs, sub = load(d)
        row, p2[name], f1[name] = score(name, recs, sub, sol, tasks)
        rows.append(row)
        print(json.dumps(row))
    for pair in filter(None, unions.split(",")):
        x, y = pair.split(":")
        if x in f1 and y in f1:
            print(json.dumps({"union": pair, "first_pass_either": sum(f1[x][k] or f1[y][k] for k in f1[x]),
                              "first_pass": [sum(f1[x].values()), sum(f1[y].values())],
                              "pass2_either": sum(p2[x][k] or p2[y][k] for k in p2[x])}))


if __name__ == "__main__":
    main()
