#!/usr/bin/env python3
"""Does DeepConf confidence separate correct from wrong 27B attempts? (records from direct_arm.py --top-logprobs)

Reports AUC of each trace-level confidence (mean, tail, bottom10, lowest_group) and of -tokens for predicting a
correct attempt, the effect of ordering the two attempts by confidence (pass@1), and an online-abort simulation:
abort an attempt once the mean confidence of its last `w` blocks (1,024 tokens each) falls below a threshold,
reporting tokens saved and correct attempts lost.

usage: deepconf_analyze.py --run DIR --solutions S.json
"""
import argparse, json
from pathlib import Path


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--solutions", required=True)
    a = ap.parse_args()
    sol = json.load(open(a.solutions)); run = Path(a.run)
    sub = json.load(open(run / "submission.json"))
    recs = [json.loads(l) for l in open(run / "records.jsonl")]
    rows = []
    for r in recs:
        c = r.get("conf") or {}
        if not c.get("tokens"):
            continue
        g = sub.get(r["task"], [{}] * 9)[r["test_index"]].get(f"attempt_{r['attempt']}")
        truth = sol[r["task"]][r["test_index"]]
        rows.append({**r, "correct": bool(r.get("parsed")) and g == truth, "grid": g})
    print(f"attempts with confidence: {len(rows)}, correct: {sum(x['correct'] for x in rows)}")
    for key in ("mean", "tail", "bottom10", "lowest_group"):
        pos = [x["conf"][key] for x in rows if x["correct"]]; neg = [x["conf"][key] for x in rows if not x["correct"]]
        print(f"AUC {key:13s} {auc(pos, neg):.3f}")
    print(f"AUC {'-tokens':13s} {auc([-x['conf']['tokens'] for x in rows if x['correct']], [-x['conf']['tokens'] for x in rows if not x['correct']]):.3f}")
    # pass@1 by attempt order vs by confidence
    by = {}
    for x in rows:
        by.setdefault((x["task"], x["test_index"]), []).append(x)
    for key in ("tail", "bottom10", "mean"):
        first = conf = 0
        for v in by.values():
            v1 = sorted(v, key=lambda x: x["attempt"]); first += v1[0]["correct"]
            conf += max(v, key=lambda x: x["conf"][key])["correct"]
        print(f"pass@1 attempt order {first} vs highest {key} {conf} over {len(by)} outputs")
    # online abort on running window confidence
    total = sum(x["conf"]["tokens"] for x in rows)
    for w in (4, 8):
        for q in (0.05, 0.10, 0.20):
            vals = sorted(min(sum(b[i:i + w]) / w for i in range(0, max(1, len(b) - w + 1)))
                          for b in (x["conf"]["blocks"] for x in rows) if len(b) >= w)
            thr = vals[int(q * len(vals))] if vals else 0
            saved = lost = 0
            for x in rows:
                b = x["conf"]["blocks"]
                for i in range(w, len(b) + 1):
                    if sum(b[i - w:i]) / w < thr:
                        saved += x["conf"]["tokens"] - i * 1024; lost += x["correct"]; break
            print(f"abort w={w} q={q:.2f} thr={thr:.3f}: saves {saved / total:.1%} of tokens, loses {lost} correct attempts")


if __name__ == "__main__":
    main()
