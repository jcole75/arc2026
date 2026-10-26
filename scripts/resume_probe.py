#!/usr/bin/env python3
"""Resume-yield probe: take a direct_arm run's capped first-pass traces and continue each from its cap point on a
served model (the --tail-resume mechanism: chat prompt + the saved reasoning as a raw completion prompt), with ROOM more
tokens and a new seed. Reports how many capped outputs become correct, the per-try yield and tokens spent. Used 10-26 to
ask whether dots3 (86 % correct when it commits, 75 % capped at 64k) scales with budget better than FN (first resume
0.16–0.18 correct per try).
Usage: resume_probe.py --traces DIR --records records.jsonl --solutions sol.json --base http://127.0.0.1:PORT --model M
                       --out DIR [--room 32768] [--context 98304] [--lanes 10] [--seed 20262001] [--effort xhigh]"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import json
import os
import re
import time
import urllib.request

FORCE = "\n\nI have to stop here and commit. Final answer:\n</think>\n\n"


def post(base, path, body, timeout=86400):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_grid(text):
    m = re.findall(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", text)
    for cand in reversed(m):
        try:
            g = json.loads(cand)
            if g and all(isinstance(row, list) and row and all(isinstance(x, int) for x in row) for row in g):
                return g
        except Exception:  # noqa: BLE001
            continue
    return None


def one(a, tr, sol):
    t, j = tr["task"], tr["test_index"]
    kw = {"model": a.model}
    prompt = post(a.base, "/tokenize", {**kw, "messages": tr["messages"], "add_generation_prompt": True,
                                         "chat_template_kwargs": {"reasoning_effort": a.effort}}, 120)["tokens"]
    text = tr["reasoning"] or ""
    if "<think>" not in post(a.base, "/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
        text = "<think>\n" + text
    reasoning = post(a.base, "/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
    extra = min(a.room, a.context - len(prompt) - len(reasoning) - 64 - a.force_tokens)
    rec = {"task": t, "test_index": j, "first_pass_tokens": len(reasoning), "room": extra, "seed": a.seed}
    if extra < 1024:
        rec.update(finish="no_room")
        return rec
    t0 = time.time()
    body = {**kw, "prompt": prompt + reasoning, "max_tokens": extra, "skip_special_tokens": False, "seed": a.seed}
    c = post(a.base, "/v1/completions", body)
    out = c["choices"][0].get("text") or ""
    usage = c.get("usage") or {}
    finish = c["choices"][0].get("finish_reason")
    if a.force_tokens and "</think>" not in out and finish == "length":
        more = post(a.base, "/tokenize", {**kw, "prompt": out + FORCE, "add_special_tokens": False}, 120)["tokens"]
        f = post(a.base, "/v1/completions", dict(body, prompt=prompt + reasoning + more, max_tokens=a.force_tokens))
        out += FORCE + (f["choices"][0].get("text") or "")
        fu = f.get("usage") or {}
        usage = {k: (usage.get(k) or 0) + (fu.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        rec["forced"] = True
        finish = f["choices"][0].get("finish_reason")
    content = out.split("</think>", 1)[1] if "</think>" in out else ""
    grid = parse_grid(content.split("<|im_end|>", 1)[0])
    rec.update(finish=finish, answered_after_think="</think>" in out, grid=grid,
               correct=grid is not None and grid == sol[t][j], completion_tokens=usage.get("completion_tokens"),
               seconds=round(time.time() - t0, 1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--room", type=int, default=32768)
    ap.add_argument("--context", type=int, default=98304)
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20262001)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--force-tokens", type=int, default=2048)
    ap.add_argument("--deadline-seconds", type=int, default=0, help="launch nothing new after this")
    ap.add_argument("--limit", type=int, default=0, help="resume only a seeded random subset of this size")
    ap.add_argument("--subset-seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sol = json.load(open(a.solutions))
    capped = set()
    for line in open(a.records):
        r = json.loads(line)
        if r.get("finish") == "length" and r.get("grid") is None and not isinstance(r["test_index"], list):
            capped.add((r["task"], r["test_index"]))
    traces = []
    for f in sorted(glob.glob(os.path.join(a.traces, "*_a1.json.gz"))):
        tr = json.load(gzip.open(f))
        if (tr["task"], tr["test_index"]) in capped and tr.get("reasoning"):
            traces.append(tr)
    if a.limit and len(traces) > a.limit:
        import random
        traces = random.Random(a.subset_seed).sample(traces, a.limit)
    traces.sort(key=lambda tr: len(tr["reasoning"]))  # shortest reasoning first: most room, finish soonest
    print(json.dumps({"capped_outputs": len(capped), "traces": len(traces)}), flush=True)
    t0 = time.time()
    results = []
    with cf.ThreadPoolExecutor(a.lanes) as ex, open(os.path.join(a.out, "records.jsonl"), "a") as fh:
        futs = {}
        for tr in traces:
            if a.deadline_seconds and time.time() - t0 > a.deadline_seconds:
                break
            futs[ex.submit(one, a, tr, sol)] = tr
        for fut in cf.as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                tr = futs[fut]
                rec = {"task": tr["task"], "test_index": tr["test_index"], "error": repr(e)[:300]}
            results.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("task", "test_index", "finish", "correct", "completion_tokens", "seconds", "error")}), flush=True)
    done = [r for r in results if "finish" in r and r.get("finish") != "no_room"]
    correct = sum(1 for r in done if r.get("correct"))
    capped_again = sum(1 for r in done if r.get("finish") == "length" and not r.get("correct"))
    toks = sum(r.get("completion_tokens") or 0 for r in done)
    summary = {"resumed": len(done), "correct": correct, "incorrect": sum(1 for r in done if r.get("grid") is not None and not r.get("correct")),
               "no_grid": sum(1 for r in done if r.get("grid") is None and r.get("finish") != "length"),
               "capped_again": capped_again, "forced": sum(1 for r in done if r.get("forced")),
               "yield_per_try": round(correct / len(done), 3) if done else None, "completion_tokens": toks,
               "seconds": round(time.time() - t0)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
